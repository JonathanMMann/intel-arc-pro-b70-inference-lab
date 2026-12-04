#!/usr/bin/env python3
"""Experimental Qwen4 XPU launch: check, download, serve or dry-run.

Preflight runs before any download or service change. No old dense-model patches
are applied. Experimental source overlays are isolated from the stock image.
"""
import argparse
import datetime
import hashlib
import ipaddress
import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(args):
    return subprocess.run([str(a) for a in args], check=True)


def main():
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--profile-file", type=Path, default=ROOT / "profile.json")
    selected, _ = selector.parse_known_args()
    PROFILE = json.loads(selected.profile_file.read_text())
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector], allow_abbrev=False)
    parser.add_argument("action", choices=["check", "download", "serve", "dry-run"])
    parser.add_argument("--image", default=os.environ.get("QWEN4_IMAGE", PROFILE["image"]))
    parser.add_argument("--model-dir", type=Path, default=ROOT / PROFILE.get("model_dirname", "model"))
    parser.add_argument("--artifact-repo", default=PROFILE["model_repo"])
    parser.add_argument("--revision", default=PROFILE["model_revision"])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--container", default="qwen4-xpu-experiment")
    parser.add_argument("--replace", action="store_true", help="replace only the named container after preflight")
    parser.add_argument("--bind", action="append", help="host IP to publish; defaults to localhost")
    parser.add_argument("--runtime-source", type=Path, default=(ROOT / PROFILE["runtime_source"]) if PROFILE.get("runtime_source") else None)
    parser.add_argument("--stock-runtime", action="store_true")
    parser.add_argument("--max-len", type=int, default=PROFILE["max_model_len"])
    parser.add_argument("--max-seqs", type=int, default=PROFILE["max_num_seqs"])
    parser.add_argument("--batch-tokens", type=int, default=PROFILE["max_num_batched_tokens"])
    parser.add_argument("--gpu-util", type=float, default=PROFILE["gpu_memory_utilization"])
    parser.add_argument("--mtp", type=int, choices=range(5), default=PROFILE["mtp_n"])
    parser.add_argument("--eager", action=argparse.BooleanOptionalAction, default=PROFILE["enforce_eager"])
    parser.add_argument("--prefix-caching", action=argparse.BooleanOptionalAction, default=PROFILE["prefix_caching"])
    parser.add_argument("--gdn-backend", choices=["auto", "sycl", "triton"], default="auto")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "fp8", "fp8_e4m3"], default=PROFILE.get("kv_cache_dtype", "auto"))
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.stock_runtime:
        args.runtime_source = None
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.container == "lsv" and not args.replace:
        parser.error("replacing the daily driver requires --replace")
    if min(args.max_len, args.max_seqs, args.batch_tokens, args.startup_timeout) < 1:
        parser.error("context, sequence, batch and timeout limits must be positive")
    if not 0 < args.gpu_util < 1:
        parser.error("gpu-util must be between zero and one")
    model = args.model_dir.resolve()
    try:
        binds = list(dict.fromkeys(str(ipaddress.ip_address(b)) for b in (args.bind or ["127.0.0.1"])))
    except ValueError:
        parser.error("bind must be an IP address")
    if "0.0.0.0" in binds:
        binds = ["0.0.0.0"]
    elif "127.0.0.1" not in binds:
        binds.append("127.0.0.1")
    port_args = []
    for address in binds:
        host = f"[{address}]" if ":" in address else address
        port_args.extend(["-p", f"{host}:{args.port}:8000"])
    source_args = []
    if args.runtime_source:
        source = args.runtime_source.resolve()
        if not (source / "vllm/models/qwen4_exp/__init__.py").is_file():
            parser.error("runtime-source must contain the Qwen4 vLLM source tree")
        source_args = ["-e", "PYTHONPATH=/workspace/vllm", "-v", f"{source}:/workspace/vllm:ro"]
    command = [
        "docker", "run", "-d", "--name", args.container,
        "--device=/dev/dri", "--shm-size=8g",
        *port_args,
        "-v", f"{model}:/model:ro",
        "-e", "ZE_AFFINITY_MASK=0", "-e", "ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE",
        "-e", "VLLM_TARGET_DEVICE=xpu",
        "-e", "VLLM_USE_RUST_FRONTEND=0",
        "-e", "VLLM_XPU_ENABLE_XPU_GRAPH=1",
        "-e", "PYTORCH_ALLOC_CONF=expandable_segments:True",
        "-v", f"{ROOT / 'cache'}:/root/.cache",
        "-v", f"{ROOT / 'cache/triton'}:/root/.triton",
        *source_args,
        "--entrypoint", "vllm", args.image, "serve", "/model",
        "--served-model-name", PROFILE["served_model"],
        "--host", "0.0.0.0", "--port", "8000", "--dtype", "bfloat16",
        "--trust-remote-code",
        "--max-model-len", str(args.max_len),
        "--max-num-seqs", str(args.max_seqs),
        "--max-num-batched-tokens", str(args.batch_tokens),
        "--gpu-memory-utilization", str(args.gpu_util),
        "--kv-cache-dtype", args.kv_cache_dtype,
        "--language-model-only",
        "--enable-prefix-caching" if args.prefix_caching else "--no-enable-prefix-caching",
        "--engram-config.disk_offload", "true",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--default-chat-template-kwargs", '{"enable_thinking":false}',
        "--additional-config", json.dumps({"gdn_prefill_backend": args.gdn_backend}),
    ]
    if args.eager:
        command.append("--enforce-eager")
    if args.mtp:
        command.extend(["--speculative-config", json.dumps({
            "method": "mtp", "num_speculative_tokens": args.mtp,
            "index_share_for_mtp_iteration": True,
        })])
    if args.profile:
        command.extend(["--profiler-config", json.dumps({
            "profiler": "torch", "torch_profiler_dir": "/root/.cache/profiles",
            "torch_profiler_with_stack": False,
            "torch_profiler_record_shapes": True,
        })])
    if args.action == "dry-run":
        print("Experimental local XPU profile; stock image alone does not support this model.")
        print(shlex.join(command))
        return
    run(["docker", "run", "--rm", "--device=/dev/dri", "-e", "ZE_AFFINITY_MASK=0",
         *source_args,
         "-v", f"{ROOT / 'check-runtime.py'}:/check-runtime.py:ro",
         "--entrypoint", "python", args.image, "-u", "/check-runtime.py", PROFILE["architecture"]])
    if args.action == "check":
        return
    if args.action == "download":
        run(["hf", "download", args.artifact_repo, "--revision", args.revision,
             "--local-dir", model])
        return
    if not (model / "config.json").is_file():
        raise SystemExit("Model missing. Run launch.py download after XPU preflight passes.")
    config = json.loads((model / "config.json").read_text())
    if PROFILE["architecture"] not in config.get("architectures", []):
        raise SystemExit("Model architecture differs from the candidate profile")
    index_file = model / "model.safetensors.index.json"
    if not index_file.is_file():
        raise SystemExit("Sharded checkpoint index is missing")
    shard_names = set(json.loads(index_file.read_text())["weight_map"].values())
    for name in shard_names:
        shard = (model / name).resolve()
        if not shard.is_relative_to(model) or not shard.is_file() or shard.stat().st_size < 8:
            raise SystemExit(f"Checkpoint shard missing or invalid: {name}")
    download_metadata = model / ".cache/huggingface/download/config.json.metadata"
    if download_metadata.is_file():
        actual_revision = download_metadata.read_text().splitlines()[0]
        if actual_revision != args.revision:
            raise SystemExit(f"Checkpoint revision mismatch: expected {args.revision}, found {actual_revision}")
    # Avoid oversubscribing the B70; replace only the explicitly named container.
    active = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
    if "lsv" in active and args.container != "lsv":
        raise SystemExit("lsv is running. Free the B70 before launching this experiment.")
    existing = subprocess.check_output(["docker", "ps", "-a", "--format", "{{.Names}}"], text=True).splitlines()
    if args.container in existing:
        if not args.replace:
            raise SystemExit(f"Container {args.container} already exists; use --replace to replace it")
        run(["docker", "rm", "-f", args.container])
    run(command)
    recorded = {
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "candidate_profile": PROFILE,
        "model_artifact": {
            "repo": args.artifact_repo, "revision": args.revision,
            "directory": str(model),
            "config_sha256": hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
            "quantization_config": config.get("quantization_config"),
        },
        "effective_settings": vars(args) | {"model_dir": str(model), "runtime_source": str(args.runtime_source), "profile_file": str(args.profile_file)},
        "docker_argv": command,
        "image_id": subprocess.check_output(
            ["docker", "image", "inspect", args.image, "--format", "{{.Id}}"], text=True
        ).strip(),
        "source_overlay": str(args.runtime_source.resolve()) if args.runtime_source else None,
    }
    if args.runtime_source:
        recorded["source_files_sha256"] = {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((source / "vllm").rglob("*.py"))
        }
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    (runs / "latest-launch.json").write_text(json.dumps(recorded, indent=2) + "\n")
    url = f"http://127.0.0.1:{args.port}/v1/models"
    deadline = time.monotonic() + args.startup_timeout
    print(f"Waiting for Qwen4 at {url}", flush=True)
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                ids = [m["id"] for m in json.load(response)["data"]]
            if ids == [PROFILE["served_model"]]:
                print(f"Ready: {url}", flush=True)
                return
        except (OSError, urllib.error.URLError):
            pass
        running = subprocess.check_output(
            ["docker", "inspect", args.container, "--format", "{{.State.Running}}"], text=True
        ).strip()
        if running != "true":
            subprocess.run(["docker", "logs", "--tail", "60", args.container])
            raise SystemExit("Qwen4 failed during startup; see container logs")
        time.sleep(2)
    raise SystemExit("Timed out waiting for Qwen4; inspect container logs before benchmarking")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
