# Qwen4 IQ4_XS: expert-transfer policy

| Policy | Decode median (range), tok/s | TTFT median, s | Minimum available RAM, GiB |
|---|---:|---:|---:|
| fixedcache-clean-control | 65.20 (63.43–75.67) | 3.819 | 4.82 |
| fixedcache-pcie0 | 107.08 (97.23–110.78) | 3.778 | 4.76 |

Both clean arms use the same fixed GPU cache, seven CPU workers,10GiB expert RAM,MTP4,INT8 KV and64K context. The control uses the automatically chosen0.1 miss-streaming share. The optimized arm uses pcie-frac0: dense layers,cached experts and MTP remain on the3080; uncached experts are computed on the CPU.

The approximately100tok/s generation target is reached on standard-1. Every measured run and actual token count is retained. This does not establish100tok/s across other prompts or completion of the full suite/ProxBench.

The original instrumented warm trace spent approximately14ms per45–47ms decode window joining expert-cache swaps, while MTP drafting cost about2.3ms. Fixed caching removes those swaps; explicit zero miss streaming removes additional expert-weight reads over PCIe. The resulting policy is suitable for this measured narrow-link configuration. No model,quantization,adapter,driver,kernel or B70 configuration was changed.

## Measurement correction

The first two combined-setting runs passed profiling variables with value0. The native engine checks presence, so profiling was still active. Their receipts are corrected and raw results retained as diagnostics only. The clean runs above use fresh presets with both variables absent, verified in the actual engine environment and by absence of GPU-profile/decode-timing output. A regression check now prevents the0-value mistake.

## Conditions and limits

- One shared host; B70 and gateway active; candidate first, control second; fresh engines and one warmup each.
- No host-cache flush. Nonces and greedy numerical rounding can change the generated text and draft acceptance.
- This isolates the miss-streaming policy, not a numeric x1-versus-x16 hardware penalty.
- Optional desktop apps and Blender were closed by user authorization; guard retains4GiB available RAM.
- Resource peaks sampled every5seconds, including client warmup; peaks may be missed.
- Configured context65536; actual input approximately584tokens and output256tokens.
- The original179.9tok/s external report is not reproduced; its uploader/hash/complete settings are unspecified.
