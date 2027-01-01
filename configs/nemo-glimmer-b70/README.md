# NemoChonk Nano EXL3 and Muse Glimmer on B70

Tested setup and launch recipes for one 32 GB Arc Pro B70. Both models completed the owner's normal speed suite and Proxbench High50. A separate second tuning pass is documented in the measurement report.

The setup builds pinned public source: xe-serve for Nemo and the documented patched B-Line recipe for Glimmer. Weights, caches, source checkouts, binaries, API keys and private run data live in a sibling workspace outside this repository. The default is `../b70-nemo-glimmer`; set `B70_LLM_WORKSPACE` or pass `--workspace` to use another folder.

From this repository's root:

```sh
python3 configs/nemo-glimmer-b70/run.py setup nemo
python3 configs/nemo-glimmer-b70/run.py start nemo
python3 configs/nemo-glimmer-b70/run.py status nemo
```

Use `setup glimmer` and `start glimmer` for the second model. `start` stops the other candidate before loading the selected model. Only one runs on the B70 at a time. It also stops the idle daily `qwen4-xenithium` container while retaining its configuration. `restore-daily` stops the candidate and restarts that container.

Nemo's direct local API uses port 8001 and model `nemochonk-exl3`; Glimmer uses port 8002 and model `muse-glimmer-1.5-30b`. Both default profiles require a key stored in the private workspace, at `cache/b70-nemo-exl3/api-key` or `cache/b70-glimmer/api-key`, mode 600, and mounted as a file. `status` reports model identity without printing the key.

When the existing LiteLLM configuration is present at the workspace's sibling `bonsai/bonsai-rtx3080/litellm-gateway.yaml`, launches also bind the active server to that configuration's `primary` backend endpoint. On the owner's machine this is `127.0.0.1:8000/v1`. The server uses the existing route's backend credential, stored in its private key file, and accepts the route's request model (`qwen4-xenithium`, a legacy alias). The backend's model listing and responses retain its actual Nemo or Glimmer identity. Clients continue to request `model: "primary"` from their existing LiteLLM endpoint. Switching to Glimmer or restoring daily Qwen reuses port 8000; LiteLLM's configuration and container are left unchanged.

This integration requires PyYAML when a gateway configuration is detected. Use `--primary-config PATH` or `B70_PRIMARY_CONFIG` for another existing configuration. It must contain exactly one `primary` OpenAI route to an HTTP endpoint on `127.0.0.1`, with an available backend credential. Invalid configurations fail before the launcher stops a model. Use `--isolated` for a separate test deployment that publishes only the profile's direct port; it does not serve `primary`. Without a detected gateway configuration, standalone launches retain the direct endpoint behavior. No credential is included in launch arguments or receipts.

The default everyday Nemo profile is `profiles/nemo-daily-vision-2x256k-cache4.json`: images enabled, two concurrent slots, and a262,144-token context window per slot, including input, image tokens and generated output. `XE_NC_KV_POOL_TOKENS=524288` explicitly reserves enough shared KV memory for both full windows; omitting it would select the backend's smaller default pool. The embedded Pixtral tower runs on the B70 with vision weights held in host RAM. `XE_NC_VISION_EXL3=0` expands the stored vision weights to BF16 in RAM for compatibility with the retained release kernel pack. It does not change the checkpoint or the text model's quantization. This profile retains MTP3 and uncompressed expert residency; copy-draft15 is a single-slot optimization and is not active here. The4096MiB host checkpoint limit is per slot in this mode, up to8GiB total. Startup checks require live vision support, two slots and the requested context limit before reporting ready.

The measured single-slot text profile remains unchanged at `profiles/nemo-optimized-cache4.json`. It uses512K context, MTP3, a32K proposal list, copy-draft15, uncompressed expert residency and a4GiB host checkpoint budget. Its independent mixed512 HIGH confirmation measured129.59 median /127.97 pooled tok/s. It completed High50 at48/50 strict and97.19/100 weighted, with no API errors or unsafe changes. These measurements do not establish speed or Proxbench scores for the new two-slot vision profile. Immediate follow-up reuse works; the single-slot lineage cache does not retain eight unrelated histories. The first accepted MTP2 profile and131K cold reference remain available. See the [measurement report](../../artifacts/nemo-glimmer-b70-20261231/README.md) for protocols, tuning attempts and limitations. To explicitly start the measured text profile, pass `--profile configs/nemo-glimmer-b70/profiles/nemo-optimized-cache4.json` to `run.py start nemo`.

Additional native-mode matrices measured LOW at48/50 and97.19/100, mean24.68s per
trial, versus HIGH's35.44s. NONE/OFF measured16/50 and49.03/100. These use the same
cases,seeds,sampling and8192 cap. LOW was a better latency/quality balance on this
suite; clients can request `reasoning_effort: "low"`. The startup default remains
unchanged, and these results are separate from fresh decode/prefill claims.

The Glimmer default uses the source-built native-counting extension, original64K draft head, DBlaze-P8, INT8 KV, 512K context, one slot and native low reasoning. It always reasons; low is not an off mode. Its coding qualification was150.80 pooled tok/s and148.15 median; the mixed holdout was113.88 median. The cold reference is `profiles/glimmer-nt-baseline.json`. Its first High50 score was22/50 strict. Glimmer's second-pass experiments are recorded separately in the measurement report.

Nemo setup builds the pinned reference image and a separately named HTTP compatibility image. The included Apache-2.0 patch adds boolean `ignore_eos` handling for the owner's fixed-length benchmark controls. It leaves ordinary EOS stopping and sampling unchanged. Exact patch and changed-file hashes are checked before building.

Setup also builds the reviewed F9 source port under a separate checkout, with CPU, ASan and dual-SKU compilation gates. Deployment explicitly keeps the accepted release kernel pack: the newly compiled pack changed target outputs and was rejected. See the [port notice](patches/NEMO-PORT-NOTICE.md). The requested wide maximum65536 is scratch-arena limited; the largest observed profiling sweep was18432 rows. Native-counting Glimmer and optimized Nemo profiles verify their local executable/library or proposal-list hashes before stopping another model.

Requirements: Linux xe driver, Docker with GPU device access, git, Python 3.11+ and the Hugging Face `hf` CLI. Glimmer's setup uses Python venv and downloads its checksum-pinned GGUF/drafter/vision files, then repacks the official INT4 codes without another quantization. The packing dependencies and every runtime-loaded derived-pack file are checksum pinned. Model downloads and builds can be resumed. Host GPU packages, clocks and power limits are left unchanged.

Stop managed GPU servers before rebuilding. Use `run.py stop nemo` and `run.py stop glimmer`; the source-port build refuses to compile while a managed inference or parity server is active. Normal `start` verifies the selected local build and then switches models.

Source and checkpoint pins are in `pins.json`. The Glimmer source recipe is `otaliptus/glimmer-1.5-b70@b7b277cd4e1c14b7ece198c6bb799db77116b066`, based on B-Line `013c4c798388e708ea31a69fe035ced1b661410c`, with checked patched tree `90f66f95ddd75d48d552ec3de7f69d7e94d5dbe7`. IAIS prebuilts are not part of this setup.

The additional native-counting patch produces tree `a1cb809f209f4bd515b7e476cfc655e78bc51a22`. It adds authenticated native `/tokenize` aliases without changing generation kernels; eight long serial comparisons and ten controlled ordinary replays matched. See the [extension notice](patches/NATIVE-TOKENIZE-NOTICE.md). The startup profiles bind to loopback, require a file-mounted key, run without root or Linux capabilities, and mount source and weights read-only. Inspectable source and these runtime controls are not a security certification.
