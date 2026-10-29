# Qwen3.8 checkpoint controls — 2026-09-15

This is a scrubbed evidence extract from the owner lab's `BENCHMARKS.md` and determinism audit. It intentionally omits machine-local model paths and does not convert failed controls or capacity attempts into throughput measurements.

Common runtime for these controls: Intel Arc Pro B70, pinned `f01e24…` vLLM XPU image, direct greedy completions, FP8 KV where a server reached readiness.

## Haberstroh AutoRound INT4

- checkpoint: `HaberstrohSystems/Qwen3.8-27B-int4-g128-sym-autoround`
- revision: `53ea9f5a021f8b614c7fe8741c0efc795a907063`
- format: AutoRound 0.14.2 W4A16 symmetric group-128 through vLLM INC
- target-only result: 20 identical requests produced two decoded-text hashes, split 10/10
- MTP1: not run because the target-only determinism gate failed
- performance claim: none

## CySpiegel AutoRound INT4

- checkpoint: `CySpiegel/Qwen3.8-27B-Int4-AutoRound`
- revision: `595bfa29cb858cb3121b36844fcd70347685ec80`
- format: Intel AutoRound 0.15 W4A16 symmetric group-128 through vLLM INC
- original target-only result: 20 identical requests produced two decoded-text hashes, split 19/1
- corrected follow-up harness reproduced branching with cache on/off, graph on/off, and across fresh servers
- MTP1: not run because the target-only determinism gate failed
- performance claim: none

## Official Qwen FP8 capacity control

- checkpoint: `Qwen/Qwen3.8-27B-FP8`
- revision: `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
- format: official E4M3 fine-grained FP8, dynamic activations, 128×128 weight blocks
- loaded footprint: 28.43 GiB
- result: the stock pinned image could allocate no safe KV cache at 8K or 4K under the tested 0.88 allocation and graph configuration
- completion requests: zero
- performance or correctness claim: none; this is only a capacity limitation for this exact B70/runtime/configuration
