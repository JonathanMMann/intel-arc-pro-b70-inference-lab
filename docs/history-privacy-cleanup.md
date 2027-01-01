# Repository-wide history privacy review

The published repository's complete ancestry was reviewed locally: 15 commits,
2,770 distinct file blobs and approximately 390 MB of uncompressed content.
The audit included deleted/older file versions, commit messages and author/
committer fields. No recognizable credential token, private key or copy of either
current runtime API key was found.

The cleanup replaces 22 author/committer fields from 11 older commits with the
owner's GitHub noreply address, removes two residual generated home-path examples
from an older file version, and replaces five container identifiers with stable
aliases across seven occurrences. Two operational fields are removed from an
older benchmark's public metadata. Public authorship and license attribution,
model/runtime pins, benchmark timings, token counts and scores are retained.
Public-file checksum/export manifests are updated for the scrubbed bytes.

The latest current-tree checks and full rewritten ancestry are validated
separately. `tools/audit_git_history.py` audits a complete clone, reports counts
without exposing matched values, and fails for shallow history. CI fetches the
complete history and runs this audit on the existing public-only standard Ubuntu
runner; there are no new runner types, artifact uploads or cache uploads.

History rewriting changes commit IDs. Historical source identifiers recorded in
measurement provenance still describe the original measured sources and may no
longer resolve after server-side cleanup. Original histories and the private
commit map are kept outside the publication tree. Never merge an old branch
into the cleaned history; rebase or reapply its unpublished changes instead.

No published forks or pull requests were present at review time. Two separate
local worktrees contain unpublished changes and are not modified by this
cleanup. They must be reconciled before their work is published. A rewrite does
not erase other people's clones or GitHub cached commit views. For eligible
sensitive data, remaining cached views require GitHub Support's removal process:
[GitHub history cleanup guidance](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).
