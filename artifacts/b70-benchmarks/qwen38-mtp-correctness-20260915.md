# Qwen3.8 MTP correctness follow-up — 2026-09-15

This scrubbed extract records a limitation discovered after the published favorite throughput cell. It does not invalidate the measured throughput; it limits what the configuration can be claimed to guarantee.

The owner lab used a fixed approximately 2K real TypeScript prompt, direct `/v1/completions`, `temperature=0`, `top_p=1`, `top_k=-1`, seed 7, no penalties or stops, and a forced 128-token output. On the pinned `f01e24…` vLLM XPU stack:

- MTP1, MTP2, MTP3, and MTP4 each produced two distinct completion hashes across repeated identical requests.
- MTP4 still branched with XPU graph disabled and prefix caching disabled.
- MTP-off produced one hash across the local control repetitions, at substantially lower throughput.
- A separate 50-task quality evaluation found no degradation attributable to MTP4 on that small suite, but that does not establish deterministic greedy execution.

Therefore the MTP4 profile is a measured performance/stability rollback configuration, not a correctness-certified coding-agent configuration. The 84.56 tok/s article result and later 86.1 tok/s v5 result remain measurements; neither is a guarantee of deterministic output on arbitrary prompts.
