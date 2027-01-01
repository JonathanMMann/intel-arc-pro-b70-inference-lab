# Contributing benchmark results

1. Fork the repository and run the existing OpenAI suite or an explicitly documented equivalent harness.
2. Keep raw output unchanged. Add a scrubbed copy under `artifacts/` and record its SHA-256 when possible.
3. Add one record per interpretable result to [`data/benchmarks.json`](../data/benchmarks.json). Use `null` for unknown metadata; do not infer PCIe link state, model revisions, or runtime versions.
4. Classify the result honestly: my measurements use `owner_measurement`; contributions from others normally use `external_community`. Reference controls and estimates have separate classes.
5. Install `tools/requirements.txt`, then run `python3 tools/generate_tables.py` and `python3 tools/validate_repo.py`.
6. In the pull request, state whether the run was cold/warm, prefix-cached, JIT-affected, single-stream/concurrent, and whether the exact command can be published.

Do not commit model weights, container layers, compiled extensions, credentials, private endpoints, home-directory paths, or full environment dumps.

`tools/validate_repo.py` includes publication privacy checks for versioned and
nonignored candidate files. It flags recognizable credentials, personal contact
addresses, home paths, private service URLs and hardware UUIDs without printing
matched values. Synthetic incident IPs, documented example addresses, loopback
endpoints and explicit offline credential fixtures remain distinguishable from
runtime secrets. Public artifacts must use stable placeholders for private-range
incident addresses and withhold operational logs/container inspections. Ignored
private workspaces and Python caches are not publication
candidates; tracked files are checked even when an ignore rule matches them.
Use GitHub's noreply address for commit attribution when keeping a personal email
out of new Git history.

For a complete default Qwen4 concurrency session, use
`tools/import_concurrency_results.py --help`. It exports reviewed timing evidence,
records source/public hashes, adds canonical `series` records for the pinned
GPU/configuration/run, and regenerates the charts and tables automatically.
It never contacts or restarts a server. The default v1
publisher requires 464 completed sweep requests and 26 arrival scenarios;
incomplete or unverified results are rejected.

`tools/generate_tables.py` regenerates the main tables, concurrency tables and
five SVG charts from canonical series records. The web view automatically
discovers these runs and links those charts; do not hand-edit SVG values.
`tools/validate_repo.py` checks canonical values against raw phase evidence and
checks that charts/tables are current. Charts are generated locally and committed
to Git. The optional cloud validation runs on pushes and pull requests only when
the event explicitly identifies a public repository. It uses a standard Ubuntu
runner, a ten-minute timeout and read-only repository permissions, with no cache
or artifact uploads. Standard runners in public repositories are free under
[GitHub's current billing rules](https://docs.github.com/en/billing/concepts/product-billing/github-actions).
Private-repository jobs are skipped. All checks also remain available locally.

Run `python3 tools/audit_git_history.py` on a complete clone before publishing
history changes. It checks the selected ancestry, including deleted file versions
and author/committer metadata. A clean tip alone does not establish clean history.
See the [repository-wide history review](history-privacy-cleanup.md).
