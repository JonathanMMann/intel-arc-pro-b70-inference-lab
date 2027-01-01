#!/usr/bin/env python3
"""Audit a complete Git ancestry without logging sensitive matched values."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re
import subprocess

from publication_privacy import findings, PRIVATE_NAMES

OPERATIONS = re.compile(r'"(?:container_id|container_ids|container_name|hostname|machine_id|machine_uuid|other_active_services|NetworkSettings|HostConfig|Mounts)"\s*:')
CONTAINER_ID = re.compile(r'"id"\s*:\s*"[0-9a-f]{64}"')


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def audit(repo, revision="HEAD"):
    if git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        raise ValueError("History audit requires a complete clone; fetch the full history first")
    commits = git(repo, "rev-list", revision).decode().splitlines()
    objects, errors = {}, []
    for commit in commits:
        raw = git(repo, "cat-file", "commit", commit)
        header, message = raw.split(b"\n\n", 1)
        for kind in (b"author", b"committer"):
            field = re.search(b"^" + kind + rb" (.*) <([^>]*)> [-0-9]+ [+-][0-9]{4}$", header, re.M)
            if field is None:
                raise ValueError("Unexpected commit identity header")
            email = field.group(2).decode().lower()
            if not (email.endswith("@users.noreply.github.com") or email == "noreply@github.com"):
                errors.append({"commit": commit, "rule": "non-noreply " + kind.decode(), "count": 1})
        for rule, line in findings(message.decode(errors="replace"), "commit-message"):
            errors.append({"commit": commit, "rule": "commit message: " + rule, "line": line, "count": 1})
        for entry in git(repo, "ls-tree", "-r", "-z", commit).split(b"\0"):
            if not entry:
                continue
            info, path = entry.split(b"\t", 1)
            mode, kind, oid = info.decode().split()
            if kind == "blob":
                objects.setdefault(oid, set()).add(path.decode())
    process = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    size_total = 0
    try:
        for oid, paths in objects.items():
            process.stdin.write((oid + "\n").encode())
            process.stdin.flush()
            header = process.stdout.readline().split()
            size = int(header[2])
            raw = process.stdout.read(size)
            if process.stdout.read(1) != b"\n":
                raise ValueError("Unexpected Git object framing")
            size_total += size
            relative = next((p for p in sorted(paths) if p.startswith("artifacts/")), sorted(paths)[0])
            counts = collections.Counter()
            if any(Path(p).name in PRIVATE_NAMES or Path(p).suffix in {".pem", ".key", ".p12", ".pfx"} for p in paths):
                counts["credential file"] += 1
            try:
                text = raw.decode()
            except UnicodeDecodeError:
                counts["unreviewed binary history blob"] += 1
            else:
                counts.update(rule for rule, _ in findings(text, relative))
                if relative.startswith("artifacts/"):
                    counts["operational metadata field"] += len(OPERATIONS.findall(text))
                    counts["container identity"] += len(CONTAINER_ID.findall(text))
            for rule, count in counts.items():
                if count:
                    errors.append({"blob": oid, "paths": sorted(paths), "rule": rule, "count": count})
    finally:
        process.stdin.close()
        process.stdout.close()
        process.wait()
    return {"commits": len(commits), "unique_blobs": len(objects), "bytes_scanned": size_total,
            "findings_by_rule": dict(collections.Counter({rule: sum(e["count"] for e in errors if e["rule"] == rule)
                                                          for rule in {e["rule"] for e in errors}})), "findings": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--revision", default="HEAD", help="Ancestry to audit; defaults to the checked-out branch")
    parser.add_argument("--report", type=Path, help="Optional owner-readable report; matched values are never included")
    args = parser.parse_args()
    report = audit(args.repo.resolve(), args.revision)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        args.report.chmod(0o600)
    print(json.dumps({key: value for key, value in report.items() if key != "findings"}, indent=2))
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
