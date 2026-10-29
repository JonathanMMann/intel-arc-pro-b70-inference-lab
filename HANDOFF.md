# Publication handoff

The baseline history is preserved and the public tree has been reconciled against owner articles, raw artifacts, the accepted Bonsai checkout, and its Git history. Canonical records, generated tables, the runnable Bonsai package layout, hardened Qwen launchers, file-level provenance, and offline publication checks are present.

Publication is not yet authorized by the gates: the final accepted Bonsai real-vLLM Paris oracle and guarded runtime requests have not been rerun in this review because the production `lsv` service currently owns the B70. That service must not be stopped implicitly. Historical accepted-checkout evidence remains labeled historical rather than freshly verified.

The RTX 3080 is identified as a physical 10 GiB card. A fresh separate control request observed a negotiated Gen3 x1 link, but no historical under-load PCIe capture exists for the retained September benchmark. RTX records therefore remain reference/control-only and `comparison_eligible: false`.

The publication candidate passed a clean-clone/new-owner offline review. After the B70 runtime gate, update the retained result, regenerate/check tables, amend the final commit, repeat the clean-clone check, and only then create and push the public GitHub repository.

The configured local Git author is present, but the publication transport is not authenticated: GitHub SSH returned `Permission denied (publickey)`, the configured credential helper returned no GitHub credential, `gh` is not installed, and no authenticated browser surface is available. Publishing requires the owner to establish a GitHub session or credential; no secret should be committed or pasted into repository files.

The requirement-by-requirement state is maintained in [`docs/publication-audit.md`](docs/publication-audit.md).
