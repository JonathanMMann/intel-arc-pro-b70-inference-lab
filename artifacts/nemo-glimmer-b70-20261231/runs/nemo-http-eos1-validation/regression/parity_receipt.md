## Hardened Byte-Exact Parity Receipt — `nemochonk` (PASS: 16/16)

- **Harness:** `hardened_parity_v1` (`long_context` suite, 8 cases/thinking-mode)
- **Family:** `nemochonk` (Mistral 5 / NemoChonk (Nano 95B / Flash 422B)) | **TP:** `1` | **Axes:** `base_vs_candidate`
- **Model-card T > 0 preset:** `T=1.0, top_p=1.0, top_k=0, min_p=0.005`
- **Thinking modes:** `OFF, ON` | **Timestamp (UTC):** `2026-12-31T04:16:35Z`

| Slice | Passed | Failed | Total | Status |
|---|---:|---:|---:|---|
| **Overall** | 16 | 0 | 16 | **PASS** |
| Greedy (`T=0`) | 8 | 0 | 8 | PASS |
| Sampled (`T>0`) | 8 | 0 | 8 | PASS |
| Thinking OFF | 8 | 0 | 8 | PASS |
| Thinking ON | 8 | 0 | 8 | PASS |
| Axis `base_vs_candidate` | 16 | 0 | 16 | PASS |
| Depth `8192` tok | 4 | 0 | 4 | PASS |
| Depth `32768` tok | 4 | 0 | 4 | PASS |
| Depth `65536` tok | 4 | 0 | 4 | PASS |
| Depth `131072` tok | 4 | 0 | 4 | PASS |

All 5 parity fields (`reasoning_content`, `content`, `completion_tokens`, `finish_reason`, cold `cached_tokens == 0`) matched bit-for-bit with zero vacuous empty responses.
