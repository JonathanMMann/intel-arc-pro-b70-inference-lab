# B70 / Qwen4 AutoRound / Xenithium: concurrency run 2027-01-01

Run ID: `b70-qwen4-autoround-20270101t1244z`. These are my measurements on one
Intel Arc Pro B70, using the [pinned AutoRound configuration](../../../configs/qwen4-autoround-xenithium-b70/README.md).
Prefill share is 0.33 and the original stall budget is 100 ms. This publication
contains the main run only.

The synchronized sweep completed 464 streams: 348 measured and 116 excluded
warmups, across C1/C2/C3/C4/C5/C6/C8 at 8K and 32K prompt tokens, fresh and
cached. Each reply has exactly 512 native output tokens. All 28 cells passed
usage/cache checks; all 232 fresh/cached request pairs produced identical
output text. That is output parity, not an accuracy grade.

The arrival experiment completed 26 scenarios: 24 standard cases, keeping
1/3/5/7 cached 32K conversations generating before one fresh 32K, cached 32K or
fresh 120K arrival, twice each. Two additional scenarios hold three 192K
contexts before a fresh 120K arrival. Initial native counter validation matched
2048 generated tokens; subsequent rates use per-slot context-position deltas.

Cached aggregate output continued to increase overall through eight clients.
At 32K, median per-stream decode fell progressively from about 272 tok/s solo
to 172 at C3, 145 at C4 and 96 at C8. There was no abrupt aggregate collapse at
C3/C4 in this workload. Different cohort prompts use distinct saved markers;
this is workload scaling rather than identical-token kernel scaling.

With three 32K streams already generating, fresh arrivals took about 11.7 s
at 32K and 46.5 s at 120K to start answering. Existing streams delivered about
70–74% of their preceding throughput during that wait. Observed worst pauses
were about 127–142 ms. Cached arrivals took about 0.05 s with approximately
35 ms worst gaps. The context-pressure pair exercised expert/KV memory lending
without an observed request preemption or hard throughput collapse.

The authoritative plotted values are the canonical records in
[data/benchmarks.json](../../../data/benchmarks.json). Charts, full tables and
the web view are regenerated together:

- [Charts and tables](../../../docs/generated/concurrency.md)
- [Web view](../../../web/index.html)
- [Sweep summary](sweep/summary.json), [synchronized bursts](sweep/batches.jsonl), [timed streams](sweep/requests.jsonl), [exact workload](sweep/workload.json)
- [Arrival results](interference/results.jsonl), [raw phase summaries](interference/summary.json), [grouped results](interference/aggregate.json), [exact workload](interference/workload.json)
- [Native counter validation](interference/native-validation.json), with per-scenario native ticks, timed client events, server counters and phase timestamps in the scenario directories
- [Export/source hashes and transformations](export-manifest.json), [additional payloads referenced by hash](extra-requests.json)

Duplicate request bodies were removed from timed stream records. Their
`request_sha256` references exact payloads in the two saved workloads or
`extra-requests.json`. Numeric values and timestamps are unchanged. The export
manifest records original and public-file hashes. Absolute output paths, full
PCI inventories and raw Docker environment/mount details are excluded. JSON
formatting is compacted for publication.

Arrival and incumbent streams are intentionally cancelled after bounded
observation windows, with `cancelled_by_design` status and no invented final
usage. Before/all-decoding/recovery windows are four seconds; the wait phase
spans submission to first generated text, including preparation and queue time.
Native ticks are sampled at 250 ms with no interpolation. Waits shorter than
two ticks have unavailable native token rates. Worst gaps are client-visible
maxima, not p95 values or hard scheduler guarantees. Content and speculative
acceptance change during answers, so phase ratios are descriptive observations.

This run does not grade task success or sustained production stability. NemoChonk
was restored afterward; the [restoration receipt](restored.json) records matching
container/configuration identities. No serving process is started by the
publication or chart-generation tools.
