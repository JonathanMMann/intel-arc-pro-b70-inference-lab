# RTX 3080 optimization session — 2026-12-27

The original inference settings are retained:18GiB container cap,10GiB expert RAM,7CPU workers,MTP4,64K INT8 context,fixed GPU cache,zero miss-weight streaming,and direct PLE/expert reads. The final five-run standard-1 repeat measured103.66tok/s median with3.831s fresh-prompt TTFT. The contiguous expert pack passed byte-for-byte and functional checks but did not demonstrate a consistent overall gain in the full suite, so it remains an optional experiment. The external179.9tok/s/465ms reference is not reproduced.

| Experiment | Runs | Decode median (range), tok/s | TTFT median, s | Instrumented |
|---|---:|---:|---:|---|
| baseline-clean | 5 | 97.25 (95.39–102.30) | 3.834 | False |
| cache-learned | 2 | 112.64 (111.49–113.79) | 3.685 | False |
| chunk512 | 2 | 101.41 (101.21–101.61) | 4.707 | False |
| contiguous-cap20 | 2 | 104.06 (101.34–106.77) | 3.479 | False |
| contiguous-share64 | 2 | 108.63 (108.44–108.82) | 3.378 | False |
| decode-lowtrace | 2 | 98.30 (96.13–100.46) | 3.927 | True |
| device-hits | 2 | 97.91 (96.72–99.09) | 3.923 | False |
| learned-standard5 | 5 | 104.57 (103.29–110.70) | 3.640 | False |
| link-aware | 2 | 95.23 (94.76–95.70) | 11.524 | False |
| mapped-share | 2 | 102.42 (99.92–104.92) | 3.616 | False |
| ple-mmap | 2 | 101.64 (97.67–105.61) | 4.573 | False |
| prefill-trace | 2 | 100.19 (96.82–103.56) | 3.902 | True |
| probed-manual | 2 | 100.76 (98.56–102.96) | 3.437 | False |
| restored-standard5 | 5 | 103.66 (95.54–110.69) | 3.831 | False |
| share-forced | 2 | 104.46 (102.94–105.98) | 3.577 | False |
| share64 | 2 | 106.07 (98.73–113.42) | 3.589 | False |
| workers11 | 2 | 105.57 (98.28–112.87) | 3.383 | False |

The contiguous expert pack was prepared with the official released iq_pack.py --experts-bin tool. All 10,240 experts (17,448,304,640 bytes) were compared with the source GGUF. Expert bytes, dense weights and metadata remain unchanged. The original pack remains available.

Native prefill timing localized roughly65–70% of the GPU timeline to waiting for weight copies; host staging overlaps that time and must not be added to it. The lighter decode trace records about2.0–2.2 tokens per20–22ms window, with about2ms drafting and the rest mostly verification CPU work and synchronization.

The external179.9tok/s/465ms report remains an unverified comparison with a different CPU, OS and engine version. This session does not reproduce it.

- Each arm records its actual official app and engine. Base model and UD-IQ4_XS remain unchanged; no adapter or model substitution.
- Two-run screening groups are custom workloads, not five-run standard-1 results. Every measured sample is retained.
- Nonces force fresh prompts. Generated prose and draft acceptance vary with numerical rounding and input nonce.
- B70 and gateway stayed running; optional desktop apps were closed. Shared CPU, RAM and SSD load was not isolated.
- Resource peaks are sampled at five-second intervals and can miss shorter peaks.
- Instrumented traces are diagnostic evidence and are excluded from clean throughput records.
- No physical x1-versus-x16 comparison was performed; no universal PCIe penalty percentage is inferred.
- The desktop panel was restored before the final original-profile control; other optional apps remained closed.
