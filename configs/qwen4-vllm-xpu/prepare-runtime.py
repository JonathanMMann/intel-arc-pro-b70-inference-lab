#!/usr/bin/env python3
"""Recreate the isolated Qwen4 source from a pinned archive and local patch."""
import argparse
import hashlib
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = "c427d05c39366c0dad282b195642c8a307a242e9"
ARCHIVE_SHA256 = "6c91ffb2f8cea990fc4745086918b2e9bec84d8642c8e6f6b7834adc2ee29ac6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runtime-source")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be absent or empty; existing source is never overwritten")
    archive_path = ROOT / "research/qwen4-day0-source.tar.gz"
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        urllib.request.urlretrieve(
            f"https://api.github.com/repos/vllm-project/vllm/tarball/{COMMIT}",
            archive_path,
        )
    with archive_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise SystemExit("Source archive checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            parts = member.name.split("/", 1)
            if len(parts) == 2 and parts[1]:
                member.name = parts[1]
                archive.extract(member, args.output, filter="data")
    with (ROOT / "xpu-port.patch").open("rb") as patch:
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-d", str(args.output)], stdin=patch, check=True)
    (args.output / "QWEN4_SOURCE_COMMIT").write_text(COMMIT + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
