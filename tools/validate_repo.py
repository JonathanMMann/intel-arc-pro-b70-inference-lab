#!/usr/bin/env python3
"""Minimal offline safety validation for the reconstructed repository."""
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
errors = []
for path in root.rglob("*.sh"):
    if subprocess.run(["bash", "-n", str(path)]).returncode:
        errors.append(f"shell syntax: {path.relative_to(root)}")
for path in root.rglob("*"):
    if not path.is_file() or ".git" in path.parts:
        continue
    if path.suffix in {".so", ".o", ".pyc", ".dll"}:
        errors.append(f"generated binary: {path.relative_to(root)}")
        continue
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        continue
    if re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY", text):
        errors.append(f"possible credential: {path.relative_to(root)}")
    if re.search(r"/(?:home|Users)/[^/\s]+/", text):
        errors.append(f"private path: {path.relative_to(root)}")
if errors:
    print("Validation failed:\n" + "\n".join(f"- {x}" for x in errors))
    sys.exit(1)
print("Validation passed: shell syntax, binary, credential, and private-path checks are clean.")
