# Benchmark publication privacy review — January 1, 2027

Scope: the proposed repository tree, including the previously published files
and the pending NemoChonk, Muse Glimmer and RTX 3080 Strata exports, configuration
recipes, documentation and generated tables. Private runtime directories are
outside the public repository. This review does not rewrite existing Git history.

The content review covered recognizable service tokens and private keys,
authorization strings, credential-bearing URLs, personal email addresses,
home-directory paths, network endpoints, GPU UUIDs and candidate environment
dumps. Both nonempty local runtime API keys were compared against the publication
files without logging their values; neither was present. The existing GPU UUID
fields already use placeholders. No live credential or private key was found.

Two private dashboard endpoint fields were removed from one operational snapshot.
Two residual generated example home paths in an older public depth output were
replaced with a placeholder. A further metadata review withheld 367 operational
logs/telemetry exports, removed 4,812 container/process/network metadata fields,
and replaced 353 incident network literals with stable placeholders. Log files
now contain withholding notices and original-file hashes. The exact public-file
changes and before/after hashes are in
[the redaction record](publication-privacy-redactions-20270101.json).
Original private measurements and runtime keys were not modified. Numeric timing,
token usage and scoring values are unchanged; export/checksum manifests were
updated for the public copies.

Private-looking addresses in Proxbench incident results belong to simulated
incident fixtures, not the owner's network. Public copies now use consistent
address placeholders; original scored fixtures remain private. Scores are not
recomputed from the redacted text.
Invalid credentials in the CPU-only transport tests are explicit fixtures.
Existing public GitHub/blog attribution, license authorship and benchmark system
labels remain. This repository's future author/committer identity now uses the
public GitHub handle and GitHub noreply address.

The publication validator now repeats the credential/path/contact/endpoint/UUID
checks without printing sensitive matches. It checks tracked and nonignored
files; ignored caches cannot cause false publication failures, while forcibly
tracked files remain covered. Negative controls test credential detection and
the ignored-versus-tracked boundary. Benchmark, reporting, transport and
configuration tests run offline; this review does not start inference servers.
