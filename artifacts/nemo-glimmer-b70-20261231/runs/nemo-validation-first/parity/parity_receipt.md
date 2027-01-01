## Hardened Byte-Exact Parity Receipt — `nemochonk` (FAIL: 8/16)

- **Harness:** `hardened_parity_v1` (`long_context` suite, 8 cases/thinking-mode)
- **Family:** `nemochonk` (Mistral 5 / NemoChonk (Nano 95B / Flash 422B)) | **TP:** `1` | **Axes:** `spec_vs_serial`
- **Model-card T > 0 preset:** `T=1.0, top_p=1.0, top_k=0, min_p=0.005`
- **Thinking modes:** `OFF, ON` | **Timestamp (UTC):** `2026-12-31T03:42:07Z`

| Slice | Passed | Failed | Total | Status |
|---|---:|---:|---:|---|
| **Overall** | 8 | 8 | 16 | **FAIL** |
| Greedy (`T=0`) | 8 | 0 | 8 | PASS |
| Sampled (`T>0`) | 0 | 8 | 8 | FAIL |
| Thinking OFF | 4 | 4 | 8 | FAIL |
| Thinking ON | 4 | 4 | 8 | FAIL |
| Axis `spec_vs_serial` | 8 | 8 | 16 | FAIL |
| Depth `8192` tok | 2 | 2 | 4 | FAIL |
| Depth `32768` tok | 2 | 2 | 4 | FAIL |
| Depth `65536` tok | 2 | 2 | 4 | FAIL |
| Depth `131072` tok | 2 | 2 | 4 | FAIL |

### Failing Cases (Strict 5-Field Diagnostics)

| Axis | Case | Mode / Seed | Think | Tokens (ref/cand) | Finish (ref/cand) | Cached (ref/cand) | Reasons & First-Char Diff |
|---|---|---|---|---|---|---|---|
| `spec_vs_serial` | `lc_8k_sampled_s42_off7` | `sampled` / `42` | `OFF` | `171/119` | `stop/stop` | `0/0` | content_diff@char_3; completion_tokens_mismatch(ref=171,cand=119); content@3: ref=`1. 'PK_s_8k_8192' is re` vs cand=`1. The exact value reco` |
| `spec_vs_serial` | `lc_32k_sampled_s43_off15` | `sampled` / `43` | `OFF` | `114/192` | `stop/length` | `0/0` | content_diff@char_3; completion_tokens_mismatch(ref=114,cand=192); finish_reason_mismatch(ref='stop',cand='length'); content@3: ref=`1. 'bcd1c539'\n2. - Pref` vs cand=`1. The exact value reco` |
| `spec_vs_serial` | `lc_64k_sampled_s137_off0` | `sampled` / `137` | `OFF` | `192/171` | `length/stop` | `0/0` | content_diff@char_3; completion_tokens_mismatch(ref=192,cand=171); finish_reason_mismatch(ref='length',cand='stop'); content@3: ref=`1. **Exact value for 'P` vs cand=`1. The exact value reco` |
| `spec_vs_serial` | `lc_128k_sampled_s2026_off1` | `sampled` / `2026` | `OFF` | `134/176` | `stop/stop` | `0/0` | content_diff@char_3; completion_tokens_mismatch(ref=134,cand=176); content@3: ref=`1. The exact value reco` vs cand=`1. **Exact value for 'P` |
| `spec_vs_serial` | `lc_8k_sampled_s42_off7` | `sampled` / `42` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_31; reasoning@31: ref=`ond to user. Should parse request carefu` vs cand=`ond to user. Should analyze request care` |
| `spec_vs_serial` | `lc_32k_sampled_s43_off15` | `sampled` / `43` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_37; reasoning@37: ref=` user. Should parse instructions. User h` vs cand=` user. Should parse request. Huge log. U` |
| `spec_vs_serial` | `lc_64k_sampled_s137_off0` | `sampled` / `137` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_18; reasoning@18: ref=`I need respond to user based huge arch` vs cand=`I need respond to the user. Should par` |
| `spec_vs_serial` | `lc_128k_sampled_s2026_off1` | `sampled` / `2026` | `ON` | `192/192` | `length/length` | `0/0` | reasoning_content_diff@char_7; reasoning@7: ref=`I need analyze user request` vs cand=`I need respond to the user.` |
