# Contributing Bonsai kernels

Start with [`research/bonsai2-vllm-xpu/README.md`](../research/bonsai2-vllm-xpu/README.md) and the complete [`negative-results.md`](../research/bonsai2-vllm-xpu/negative-results.md). The accepted invariant is packed PQ2_0 storage: permanent expansion, repacking, or a model-scale cache is out of scope.

A kernel contribution must provide:

- the hypothesis and exact accepted commit used as the control;
- deterministic native-oracle results on B70;
- the full 16-token Paris oracle from real vLLM;
- matched microbenchmark results with shape, dtype, warmup, and synchronization described;
- a bounded real-vLLM A/B under the guarded launcher;
- profiling showing which full-runtime cost changed; and
- an entry in the negative-results ledger if the candidate is rejected.

Do not weaken tolerances or bypass the real-runtime gate to promote a candidate. If hardware is unavailable, mark the result blocked and retain the source evidence needed for another B70 owner to rerun it.
