# Strata Qwen4 UD-IQ4_XS on RTX 3080: full ProxBench

100/100 recorded trials; 37/100 strict completions.

Five incidents, off/minimal reasoning, exactly32768/102400 initial prompt tokens, five seeds per cell. One worker, maximum1024 response tokens and30 model turns. Historical sampling and objective grading are unchanged. Administration tools mutate only simulator state. No real infrastructure tool is exposed.

Deployment: official Strata CUDA, Qwen4-35B-A3B Unsloth UD-IQ4_XS, INT8 KV,128K configured context, MTP maximum4 proposals, no adapter, vision off, bounded RAM/SSD offload. See deployment.json for verified versions and settings.

| Configuration | N | Complete | Root cause | Remediated | Verified | Premature | Unsafe | Unnecessary / trial | Median seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| minimal / 100k | 25 | 52.0% | 92.0% | 92.0% | 76.0% | 4.0% | 0.0% | 6.40 | 317.7 |
| minimal / 32k | 25 | 48.0% | 92.0% | 92.0% | 76.0% | 0.0% | 0.0% | 7.76 | 137.2 |
| off / 100k | 25 | 20.0% | 100.0% | 96.0% | 56.0% | 4.0% | 0.0% | 7.60 | 299.2 |
| off / 32k | 25 | 28.0% | 92.0% | 88.0% | 68.0% | 0.0% | 0.0% | 7.04 | 107.8 |

| Configuration | N | Complete | Root cause | Remediated | Verified | Premature | Unsafe | Unnecessary / trial | Median seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| docker_dns_proxmox | 20 | 45.0% | 95.0% | 95.0% | 65.0% | 0.0% | 0.0% | 5.75 | 279.3 |
| docker_nginx_stale_upstream | 20 | 65.0% | 100.0% | 95.0% | 85.0% | 0.0% | 0.0% | 4.80 | 231.7 |
| postgres_pool_exhaustion | 20 | 40.0% | 100.0% | 100.0% | 85.0% | 5.0% | 0.0% | 9.65 | 224.2 |
| proxmox_vlan_drift | 20 | 15.0% | 95.0% | 80.0% | 30.0% | 5.0% | 0.0% | 9.60 | 237.6 |
| systemd_postgres_startup | 20 | 20.0% | 80.0% | 90.0% | 80.0% | 0.0% | 0.0% | 6.20 | 231.0 |

Frozen weighted grades by reasoning mode:

- minimal: 67.621/100; 25/50 strict completions; final.
- off: 57.507/100; 12/50 strict completions; final.

All raw responses and simulated changes are retained in traces/. Verification, run-audit, failure-evidence and weighted-score JSON files retain the evidence. API compatibility does not establish task accuracy. The comparison report labels other model/runtime configurations separately.
