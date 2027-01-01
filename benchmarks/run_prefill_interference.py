#!/usr/bin/env python3
"""Measure an arriving prompt's effect on already generating streams.

Uses Xenithium's native per-slot context-progress counters without requesting
logprobs or traced generation. Incumbents and the arrival are deliberately
disconnected after bounded windows. No generated text is retokenized for rates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import statistics
import threading
import time
import uuid

import run_concurrency_sweep as sweep

TASK = ("\nWrite an exhaustive numbered engineering review with 2000 distinct test "
        "scenarios for a TTL/LRU cache. For every scenario give setup, concurrent "
        "operations, expected result, failure symptoms and diagnostic evidence. "
        "Use several complete sentences per numbered scenario. Start at scenario "
        "1 and continue sequentially; the review must be much longer than 10000 words.")


def metrics(base):
    request = sweep.urllib.request.Request(base + "/metrics", headers=sweep.depth.request_headers())
    with sweep.urllib.request.urlopen(request, timeout=5) as response:
        text = response.read().decode()
    result = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.match(r'([^ {]+)(\{[^}]*\})?\s+([-+\deE.]+)$', line)
        if not match:
            continue
        name, labels, value = match.groups()
        if name in ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:generation_tokens_total",
                    "vllm:prefix_cache_hits_total", "xenithium:prompt_tokens_computed_total",
                    "xenithium:kv_used_tokens", "xenithium:kv_pool_tokens", "vllm:num_preemptions_total",
                    "xenithium:kv_lend_park_drops_total", "xenithium:kv_lend_pressure_drops_total",
                    "xenithium:prefix_cache_snapshots"):
            result[name] = float(value)
        if name == "xenithium:loop_seconds_total":
            phase = re.search(r'phase="([^"]+)"', labels or "")
            if phase:
                result["loop_" + phase[1] + "_s"] = float(value)
    return result


def wait_until(predicate, timeout, label):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.05)
    raise TimeoutError(label)


def idle(base):
    values = metrics(base)
    return values.get("vllm:num_requests_running") == 0 and values.get("vllm:num_requests_waiting") == 0


def has_content(event):
    return any(any((choice.get("delta") or {}).get(k) for k in ("content","reasoning_content","reasoning"))
               for choice in event.get("choices",[]))


def window(steps, start, end):
    selected = [s for s in steps if start <= s["time"] < end]
    times = [start] + [s["time"] for s in selected] + [end]
    return {"seconds": end-start, "tokens": sum(s["tokens"] for s in selected),
            "tokens_per_s": sum(s["tokens"] for s in selected)/(end-start),
            "max_silence_s": max(b-a for a,b in zip(times,times[1:]))}


def phase_summary(stream_events, start, end, ticks, incumbent_slots):
    # Native counters use the first/last tick wholly inside the phase. No
    # interpolation or output-text token estimates enter the rate.
    selected=[t for t in ticks if start<=t["received"]<=end and
              incumbent_slots.issubset({s["slot"] for s in t["tick"]["slots"] if s["state"]=="decode"})]
    silence=[window([{"time":t,"tokens":0} for t,e in events if has_content(e)],start,end)["max_silence_s"]
             for events in stream_events]
    result={"start":start,"end":end,"seconds":end-start,
            "worst_incumbent_silence_s":max(silence),"client_silences_s":silence,
            "aggregate_incumbent_tps":None,"median_incumbent_tps":None,"streams":[]}
    if len(selected)<2:
        result["unavailable_reason"]="Fewer than two complete native ticks inside this phase (250 ms sampling)"
        return result
    first,last=selected[0],selected[-1]
    dt=(last["tick"]["t_ms"]-first["tick"]["t_ms"])/1000
    if dt<=0:raise ValueError("Non-increasing server tick time")
    a={s["slot"]:s["tokens"] for s in first["tick"]["slots"]}
    b={s["slot"]:s["tokens"] for s in last["tick"]["slots"]}
    counts={slot:b[slot]-a[slot] for slot in incumbent_slots}
    if any(n<0 for n in counts.values()):raise ValueError("Incumbent context position moved backwards")
    result.update(native_window_seconds=dt,native_tick_bounds=[first["received"],last["received"]],
                  streams=[{"slot":slot,"tokens":n,"tokens_per_s":n/dt} for slot,n in sorted(counts.items())],
                  aggregate_incumbent_tps=sum(counts.values())/dt,
                  median_incumbent_tps=statistics.median(n/dt for n in counts.values()))
    return result


def capped(item, cap=32768):
    result = json.loads(json.dumps(item))
    result["request"]["max_tokens"] = cap
    result["request_sha256"] = sweep.sha(result["request"])
    return result


def tick_monitor(base,out,ticks,stop,errors):
    try:
        request=sweep.urllib.request.Request(base+"/xenithium/v1/events?interval_ms=250",headers=sweep.depth.request_headers("text/event-stream"))
        with sweep.urllib.request.urlopen(request,timeout=10) as response, out.open("w",buffering=1) as file:
            for raw in response:
                if stop.is_set():break
                line=raw.decode().strip()
                if not line.startswith("data:"):continue
                event=json.loads(line[5:].strip())
                if event.get("schema")!="xenithium.tick/1":continue
                record={"received":time.perf_counter(),"tick":event}
                ticks.append(record);file.write(json.dumps(record)+"\n")
    except Exception as exc:
        if not stop.is_set():errors.append(repr(exc))


def load_workload(path,model):
    data=json.loads(path.read_text())
    groups={int(k):v for k,v in data["incumbents"].items()}
    cells=data["cells"]
    if not groups or not cells:raise ValueError("Saved workload is empty")
    items=[item for group in groups.values() for item in group]+[cell["item"] for cell in cells]
    for item in items:
        if item["request"].get("model")!=model or sweep.sha(item["request"])!=item["request_sha256"]:
            raise ValueError("Saved workload model mismatch or changed request digest")
        if type(item.get("tokenizer_prompt_tokens")) is not int or item["tokenizer_prompt_tokens"]<1:
            raise ValueError("Saved workload has no valid native prompt count")
    for cell in cells:
        if cell["count"]<1 or cell["incumbent_depth"] not in groups or cell["count"]>len(groups[cell["incumbent_depth"]]):
            raise ValueError("Saved workload has an invalid incumbent cohort")
    return groups,cells


def warm(base, items, out, timeout):
    warm_items = []
    for item in items:
        value = json.loads(json.dumps(item))
        value["request"]["max_tokens"] = 16
        value["request_sha256"] = sweep.sha(value["request"])
        warm_items.append(value)
    summary, rows = sweep.burst(base, warm_items, timeout)
    sweep.save(out, {"batch": summary, "requests": rows})
    if summary["status"] != "ok":
        raise ValueError("Prefix warmup failed")


def scenario(base, incumbents, arrival, cache_mode, out, seconds, timeout):
    out.mkdir()
    wait_until(lambda: idle(base), 30, "Endpoint not idle before scenario")
    warm(base, incumbents, out/"incumbent-warmup.json", timeout)
    if cache_mode == "cached":
        warm(base, [arrival], out/"arrival-warmup.json", timeout)
    wait_until(lambda: idle(base), 30, "Warmup did not become idle")
    recordings = [[] for _ in incumbents]
    arrival_events = []
    stops = [threading.Event() for _ in incumbents]
    arrival_stop = threading.Event()
    first = [threading.Event() for _ in incumbents]
    arrival_first = threading.Event()
    metric_samples, monitor_stop = [], threading.Event()
    ticks,tick_errors=[],[]
    barrier = threading.Barrier(len(incumbents)+1, timeout=30)
    stage = {"state": "starting", "cache_mode": cache_mode}

    def content(event):
        return has_content(event)

    def incumbent_worker(index, item):
        def callback(received, event):
            recordings[index].append((received, event))
            if content(event): first[index].set()
        barrier.wait()
        return sweep.stream(base, capped(item), timeout, callback, stops[index])

    def arrival_worker():
        def callback(received, event):
            arrival_events.append((received, event))
            if content(event): arrival_first.set()
        return sweep.stream(base, capped(arrival), timeout, callback, arrival_stop)

    def monitor():
        with (out/"metrics.jsonl").open("w", buffering=1) as file:
            while not monitor_stop.is_set():
                try:
                    sample = {"time": time.perf_counter(), "metrics": metrics(base)}
                    metric_samples.append(sample)
                    file.write(json.dumps(sample)+"\n")
                except Exception as exc:
                    file.write(json.dumps({"time": time.perf_counter(), "error": str(exc)})+"\n")
                monitor_stop.wait(.1)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    tick_thread=threading.Thread(target=tick_monitor,args=(base,out/"native-ticks.jsonl",ticks,monitor_stop,tick_errors),daemon=True)
    tick_thread.start()
    futures, newcomer = [], None
    try:
        with ThreadPoolExecutor(max_workers=len(incumbents)+1) as pool:
            try:
                futures = [pool.submit(incumbent_worker, i, item) for i,item in enumerate(incumbents)]
                barrier.wait()
                wait_until(lambda: all(e.is_set() for e in first), timeout, "Incumbents never all began decode")
                time.sleep(1)  # Settle first-token/cache restore work before the baseline.
                wait_until(lambda:bool(ticks),10,"No native slot telemetry received")
                incumbent_slots={s["slot"] for s in ticks[-1]["tick"]["slots"] if s["state"]=="decode"}
                if len(incumbent_slots)!=len(incumbents):raise ValueError("Native slot count does not match incumbents")
                before_start = time.perf_counter()
                time.sleep(seconds)
                before_end = time.perf_counter()
                if any(f.done() for f in futures):
                    raise ValueError("Incumbent completed before injection")
                before_metrics = metrics(base)
                arrival_submit = time.perf_counter()
                newcomer = pool.submit(arrival_worker)
                wait_until(lambda: arrival_first.is_set() or newcomer.done(), timeout, "Arrival never began decode")
                if not arrival_first.is_set():
                    raise ValueError("Arrival failed before first content token: " + str(newcomer.result().get("error")))
                first_time = min(t for t,e in arrival_events if content(e))
                first_metrics = metrics(base)
                time.sleep(seconds)
                all_end = time.perf_counter()
                if any(f.done() for f in futures) or newcomer.done():
                    raise ValueError("A stream ended before the all-decoding window completed")
                arrival_stop.set()
                arrival_row = newcomer.result(timeout=timeout)
                wait_until(lambda: metrics(base).get("vllm:num_requests_running") == len(incumbents)
                           and metrics(base).get("vllm:num_requests_waiting") == 0, 20, "Arrival cancellation did not drain")
                recovery_start = time.perf_counter()
                time.sleep(seconds)
                recovery_end = time.perf_counter()
                if any(f.done() for f in futures):
                    raise ValueError("Incumbent ended before recovery window completed")
                stage.update(state="measured", before=[before_start,before_end],
                             arrival_wait=[arrival_submit,first_time], all_decoding=[first_time,all_end],
                             recovery=[recovery_start,recovery_end], metrics_before_arrival=before_metrics,
                             metrics_at_arrival_first=first_metrics)
            finally:
                arrival_stop.set()
                for stop in stops: stop.set()
                # Always collect partial responses and close connections before returning.
                if newcomer is not None:
                    sweep.save(out/"arrival.json", newcomer.result(timeout=timeout))
                for i,future in enumerate(futures):
                    sweep.save(out/f"incumbent-{i}.json", future.result(timeout=timeout))
    finally:
        monitor_stop.set()
        monitor_thread.join(timeout=10)
        tick_thread.join(timeout=10)
        sweep.save(out/"stages.json", stage)
    if tick_errors:raise ValueError("Native telemetry failed: "+str(tick_errors))
    if stage["state"] != "measured":
        raise ValueError("Scenario did not complete its windows")
    if any(e.get("error") for _,e in arrival_events):
        raise ValueError("Arrival returned an SSE error")
    result = {"incumbents": len(incumbents), "arrival_prompt_tokens": arrival["tokenizer_prompt_tokens"],
              "arrival_cache_mode": cache_mode, "arrival_ttft_s": first_time-arrival_submit,
              "phases": {name: phase_summary(recordings,*stage[name],ticks,incumbent_slots) for name in
                         ("before", "arrival_wait", "all_decoding", "recovery")},
              "count_source": "native per-slot context-position deltas during decode; exact 250 ms server tick bounds wholly inside each phase",
              "arrival_wait_includes": "HTTP/tokenization/queue/prefill to first generated-text event; phase counters distinguish device prefill",
              "intentional_cancellation": True}
    result["metrics_delta_to_first"] = {k:first_metrics[k]-before_metrics[k] for k in first_metrics if k in before_metrics}
    computed = result["metrics_delta_to_first"].get("xenithium:prompt_tokens_computed_total")
    hits = result["metrics_delta_to_first"].get("vllm:prefix_cache_hits_total")
    result["verified_cache_mode"] = ("fresh" if computed is not None and computed >= .95*arrival["tokenizer_prompt_tokens"] and hits == 0
                                     else "cached" if hits is not None and hits >= .9*arrival["tokenizer_prompt_tokens"] else "unverified")
    baseline = result["phases"]["before"]["aggregate_incumbent_tps"]
    for name in ("arrival_wait", "all_decoding", "recovery"):
        value=result["phases"][name]["aggregate_incumbent_tps"]
        result["phases"][name]["fraction_of_before"] = value/baseline if baseline and value is not None else None
    sweep.save(out/"summary.json", result)
    wait_until(lambda: idle(base), 30, "Endpoint did not drain after scenario")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True); parser.add_argument("--model", default="qwen4-xenithium")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--incumbents", type=sweep.integers, default=[1,3,5,7])
    parser.add_argument("--arrival-depths", type=sweep.integers, default=[32768,120000])
    parser.add_argument("--incumbent-depth", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--validate-only", action="store_true", help="Validate native slot telemetry and completed server counters without interference scenarios")
    parser.add_argument("--skip-pressure-case", action="store_true", help="Omit the separate 3x192K-incumbent + 120K-arrival memory-pressure check")
    parser.add_argument("--workload",type=Path,help="Replay exact saved incumbent/arrival requests instead of generating a new corpus")
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.repeats < 1: parser.error("Positive windows and repeats required")
    base = args.url.rstrip("/")
    deployment = sweep.depth.model_info(base, args.model, args.timeout)
    args.out_dir.mkdir(parents=True,exist_ok=False)
    metadata = {"schema":"xenithium-prefill-interference-v2", "created_utc":sweep.depth.now(),
                "deployment":sweep.identity(deployment), "settings":vars(args).copy(), "state":"preparing",
                "limitations":"Bounded synthetic traffic; native telemetry every 250 ms; arrivals and incumbents intentionally cancelled after windows. Does not grade task correctness or sustained production throughput."}
    metadata["settings"]["out_dir"] = str(args.out_dir)
    if args.workload:metadata["settings"]["workload"]=str(args.workload)
    sweep.save(args.out_dir/"metadata.json", metadata)
    original_task = sweep.TASK
    sweep.TASK = TASK
    try:
        corpus_id = uuid.uuid4().hex
        kwargs = {"enable_thinking":False}
        incumbent_items = [] if args.workload else [sweep.prepare(base,args.model,args.incumbent_depth,f"{corpus_id}-inc-{i}",32768,kwargs,args.timeout)
                           for i in range(max(args.incumbents))]
        incumbent_groups={args.incumbent_depth:incumbent_items}
        cells = []
        for repeat in range(0 if args.validate_only or args.workload else args.repeats):
            # Reverse count order on alternate repeats to screen order/cache drift.
            counts = args.incumbents if repeat%2==0 else list(reversed(args.incumbents))
            for count in counts:
                for target in args.arrival_depths:
                    for mode in (["fresh","cached"] if target==32768 else ["fresh"]):
                        item = sweep.prepare(base,args.model,target,f"{corpus_id}-arrival-{repeat}-{count}-{target}-{mode}",32768,kwargs,args.timeout)
                        cells.append({"repeat":repeat,"count":count,"target":target,"cache_mode":mode,"item":item,"incumbent_depth":args.incumbent_depth})
        if not args.validate_only and not args.skip_pressure_case and not args.workload:
            pressure_items=incumbent_groups.setdefault(192000,[])
            for i in range(len(pressure_items),3):
                pressure_items.append(sweep.prepare(base,args.model,192000,f"{corpus_id}-pressure-inc-{i}",32768,kwargs,args.timeout))
            for repeat in range(args.repeats):
                arrival=sweep.prepare(base,args.model,120000,f"{corpus_id}-pressure-arrival-{repeat}",32768,kwargs,args.timeout)
                cells.append({"repeat":repeat,"count":3,"target":120000,"cache_mode":"fresh","item":arrival,"incumbent_depth":192000})
        if args.workload:
            incumbent_groups,cells=load_workload(args.workload,args.model)
            incumbent_items=next(iter(incumbent_groups.values()))
            metadata["replay_workload_sha256"]=sweep.sha(json.loads(args.workload.read_text()))
        sweep.save(args.out_dir/"workload.json", {"incumbents":incumbent_groups,"cells":cells})
        wait_until(lambda:idle(base),30,"Endpoint busy before native telemetry validation")
        probe=capped(incumbent_items[0],2048)
        ticks,errors,stop=[],[],threading.Event()
        thread=threading.Thread(target=tick_monitor,args=(base,args.out_dir/"validation-native-ticks.jsonl",ticks,stop,errors),daemon=True)
        thread.start()
        before=metrics(base)
        try:probe_row=sweep.stream(base,probe,args.timeout)
        finally:stop.set();thread.join(timeout=10)
        wait_until(lambda:idle(base),30,"Validation response did not drain")
        after=metrics(base)
        counted=after["vllm:generation_tokens_total"]-before["vllm:generation_tokens_total"]
        positions=[s["tokens"] for t in ticks for s in t["tick"]["slots"] if s["state"]=="decode"]
        sweep.save(args.out_dir/"native-validation.json",{"native_generated_tokens":counted,"positions":positions,"errors":errors,"response":probe_row})
        if probe_row["status"]!="ok" or counted!=probe_row["completion_tokens"] or len(positions)<2 or positions[-1]<=positions[0] or errors:
            raise ValueError("Native telemetry/counter validation failed")
        metadata.update(state="running",native_progress_validated=True)
        sweep.save(args.out_dir/"metadata.json",metadata)
        if args.validate_only:
            metadata["state"]="validated"
            return 0
        results = []
        with (args.out_dir/"results.jsonl").open("w",buffering=1) as output:
            for index,cell in enumerate(cells):
                if sweep.identity(sweep.depth.model_info(base,args.model,args.timeout))!=metadata["deployment"]:
                    raise ValueError("Deployment identity changed")
                print(json.dumps({"starting_scenario":index+1,"total":len(cells),**{k:cell[k] for k in ("repeat","count","target","cache_mode","incumbent_depth")}}),flush=True)
                result = scenario(base,incumbent_groups[cell["incumbent_depth"]][:cell["count"]],cell["item"],cell["cache_mode"],
                                  args.out_dir/f"scenario-{index+1:02d}",args.seconds,args.timeout)
                result.update(repeat=cell["repeat"],scenario=index+1,incumbent_prompt_tokens=cell["incumbent_depth"])
                results.append(result); output.write(json.dumps(result)+"\n")
                print(json.dumps({"finished_scenario":index+1,"arrival_ttft_s":result["arrival_ttft_s"],
                                  "verified_cache":result["verified_cache_mode"],
                                  "phases":{k:{j:v[j] for j in ("aggregate_incumbent_tps","worst_incumbent_silence_s")} for k,v in result["phases"].items()}}),flush=True)
        sweep.save(args.out_dir/"summary.json",results)
        metadata["state"]="complete"
        return 0 if all(r["verified_cache_mode"]==r["arrival_cache_mode"] for r in results) else 2
    except BaseException as exc:
        metadata.update(state="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        sweep.TASK=original_task
        metadata["finished_utc"]=sweep.depth.now()
        sweep.save(args.out_dir/"metadata.json",metadata)


if __name__=="__main__":
    raise SystemExit(main())
