# Qwen4 IQ4_XS: reference standard-1 reproduction

Reference: [https://llamaperf.com/report/dc7ce708-07eb-42d1-85cc-3d50e1952602](https://llamaperf.com/report/dc7ce708-07eb-42d1-85cc-3d50e1952602). This is an external user report, not independently reproduced evidence.

The reference reports179.9tok/s median (168–186.8),0.465s TTFT,1253.3prompt tok/s: RTX3080 10GB,32GB RAM,i7-12700F,Windows11,Strata0.1.77,7CPU workers,IQ4_XS,MTP. It describes off-GPU experts as served from RAM. Original uploader/hash and full command/logs are absent.

Local runs use the requested Unsloth UD-IQ4_XS revision, official engine0.1.93, INT8 KV,one slot,MTP3,vision off,14GiB container cap,7GiB requested expert copy. The64K versus196608 context ceiling is not a difference in actual prompt depth.

| Local profile | Decode median (range), tok/s | TTFT median, s | Prompt median, tok/s |
|---|---:|---:|---:|
| direct-workers3 | 44.13 (42.07–44.46) | 7.029 | 83.09 |
| cached-workers3 | 36.80 (27.67–37.93) | 7.473 | 77.88 |
| direct-workers7 | 44.45 (43.22–50.21) | 6.280 | 92.99 |

Standard-1 is unchanged: pinned1.1.0,450words,256output tokens,one warmup,five measured. Actual input counts and all trial timings are retained. No public submission was made.

The approximately100tok/s goal remains unmet. Cached reads and seven CPU workers are candidate comparisons; the final selected profile is recorded separately in the local handoff. Full-suite/ProxBench continuation remains paused.

## Memory and remaining uncertainty

The direct-read run keeps about6.29GiB of experts in RAM versus11.74GiB outside the GPU cache; roughly5.45GiB remains in the file tier. The engine reports approximately4GB of actual storage reads per measured request. Keeping all of that complement in RAM would need approximately5.45GiB more resident memory, before additional context/buffer costs. This estimate is not a verified reproduction requirement. It cannot simply be allocated from current free headroom while preserving4GiB available RAM for existing work.

RAM residency and storage waits are a supported lead; this experiment does not isolate a numeric PCIex1 penalty. No quantization, GPU link, driver, B70 configuration or client configuration was changed.

## Limitations

- Standard-1 defaults matched:450 words,256 output tokens,1warmup,5measured,temperature0; no depth sweep or submission.
- Unique per-request nonce changes actual token counts slightly; all actual counts are retained.
- Qwen4 default high reasoning; MTP maximum3,confidence0.5,lookup12 locally. Reference gives no complete speculation settings.
- Our configured window is65536 versus196608 reported; actual prompts are approximately584tokens in both.
- Our verified Unsloth UD-IQ4_XS revision cannot be matched to the reference unspecified uploader/hash.
- Our Linux/engine0.1.93 differs from Windows/engine0.1.77 in the reference; CPU and available RAM also differ.
- B70 actively serving on shared host; no host-cache flush or unrelated service restart. No zero-interference claim.
- Read-mode candidate also changes actual RAM-copy size through the engine memory planner; this is a profile comparison, not an isolated IO syscall experiment.
- Direct-workers3 process had earlier functional/diagnostic requests; other arms were fresh processes. Each standard run still has its own warmup.
- Raw client server.engine says llama.cpp due to autodetection; separate frozen runtime receipts verify the actual official Strata engine.
- Resources sampled every5seconds over benchmark interval, including warmup; peaks can be missed. No continuous PCIe observer during these runs.

Full raw reference HTML is retained privately; this artifact links and summarizes the source. Local resource logs, engine placement/request summaries and source hashes are included. Private credentials, connection fragments and full configurations are not published.
