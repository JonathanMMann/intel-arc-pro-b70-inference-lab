#!/usr/bin/env python3
"""Prepare the pinned experimental Xenithium runtime and official Qwen4 weights."""
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = "ef30542bbd7c4f1a3e9e35d90d9673c3b69f4c6d"
MODEL = "849378c8db0d4537b7c6731738147378729d8920"
DRAFTER = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
BASE = "ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd"


def run(args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["source", "download", "build", "bake"])
    p.add_argument("--work-dir", type=Path, required=True, help="Working directory on fast local storage")
    a = p.parse_args()
    work = a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = work / "source"
    if a.action == "source":
        if not source.exists():
            run(["git", "clone", "https://github.com/nxtlvlyt/qwen4-b70-xenithium.git", source])
            run(["git", "-C", source, "checkout", "--detach", ENGINE])
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != ENGINE:
            p.error("existing source has a different revision")
        patch = ROOT / "tokenize.patch"
        applied = subprocess.run(["git", "-C", str(source), "apply", "--reverse", "--check", str(patch)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if not applied:
            run(["git", "-C", source, "apply", "--check", patch])
            run(["git", "-C", source, "apply", patch])
        for name in ["Dockerfile.b70", ".dockerignore", "bake.sh"]:
            if (ROOT / name).resolve() != (work / name).resolve():
                shutil.copyfile(ROOT / name, work / name)
    elif a.action == "download":
        for repo, revision, directory in [("Qwen/Qwen4-35B-A3B", MODEL, "official"),
                                          ("RadixArk/Qwen4-35B-A3B-Dflash2", DRAFTER, "dflash2")]:
            run(["hf", "download", repo, "--revision", revision, "--local-dir", work / "models" / directory,
                 "--max-workers", "2"])
    elif a.action == "build":
        if not (source / "CMakeLists.txt").is_file():
            p.error("prepare source first")
        run(["docker", "build", "--target", "deps", "--build-arg", f"BASE={BASE}",
             "-f", source / "docker/Dockerfile", "-t", "xenithium-qwen4:deps", source])
        run(["docker", "build", "-f", work / "Dockerfile.b70", "-t", "xenithium-qwen4:b70", work])
    else:
        run(["docker", "run", "--rm", "--memory=8g", "--cpus=8", "-v", f"{work / 'models'}:/models",
             "-v", f"{ROOT / 'bake.sh'}:/bake.sh:ro", "xenithium-qwen4:b70", "/bake.sh"])


if __name__ == "__main__":
    main()
