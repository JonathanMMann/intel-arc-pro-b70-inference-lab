#!/usr/bin/env python3
"""Launch the local single-card Xenithium experiment with NVMe-backed PLE."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=ROOT, help="Directory containing models/ and local run receipts")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--image", default="xenithium-qwen4:b70")
    p.add_argument("--container", default="qwen4-xenithium")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--context", type=int, default=262144)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--sample-threads", type=int, default=8)
    p.add_argument("--reserve", type=float, default=1.6)
    p.add_argument("--prefix-cache-gib", type=float, default=1)
    p.add_argument("--drafter", type=int, choices=[0, 1], default=1)
    p.add_argument("--lookup", type=int, default=4)
    p.add_argument("--kv-lend-pressure", choices=["kv", "lru", "idle"], default="lru")
    p.add_argument("--adaptive-depth", type=int, choices=[0, 1], default=0)
    p.add_argument("--ple-resident", action="store_true", help="Copy the embedding table into RAM; default reads from NVMe")
    a = p.parse_args()
    work = a.work_dir.resolve()
    cmd = ["docker", "run", "-d", "--name", a.container, "--device=/dev/dri",
           "--ulimit", "memlock=-1:-1", "--shm-size=1g",
           "-p", f"127.0.0.1:{a.port}:8000", "-v", f"{work / 'models'}:/models:ro",
           "-v", f"{ROOT / 'serve.sh'}:/serve.sh:ro",
           "-e", "ZE_AFFINITY_MASK=0", "-e", "ZE_FLAT_DEVICE_HIERARCHY=FLAT"]
    for key, value in {"CONTEXT": a.context, "SLOTS": a.slots, "PREFILL_CHUNK": a.prefill_chunk,
                       "SAMPLE_THREADS": a.sample_threads, "RESERVE": a.reserve,
                       "PREFIX_CACHE_GIB": a.prefix_cache_gib, "DRAFTER": a.drafter,
                       "LOOKUP": a.lookup, "PLE_RESIDENT": int(a.ple_resident),
                       "KV_LEND_PRESSURE": a.kv_lend_pressure}.items():
        cmd += ["-e", f"{key}={value}"]
    cmd += ["-e", f"ADAPTIVE_DEPTH={a.adaptive_depth}"]
    cmd += [a.image, "/serve.sh"]
    if a.dry_run:
        print(shlex.join(cmd))
        return
    if not (work / "models/baked/config.json").is_file():
        p.error("baked model is missing")
    active = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
    if any(name in active for name in ["lsv", "qwen4-xpu-experiment"]):
        p.error("another inference server is active; free the B70 first")
    existing = subprocess.check_output(["docker", "ps", "-a", "--format", "{{.Names}}"], text=True).splitlines()
    if a.container in existing:
        if not a.replace:
            p.error("experiment container already exists; use --replace")
        subprocess.run(["docker", "rm", "-f", a.container], check=True)
    subprocess.run(cmd, check=True)
    (work / "runs").mkdir(exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    (work / "runs/launch.json").write_text(json.dumps({"settings": settings, "docker_argv": cmd}, indent=2) + "\n")


if __name__ == "__main__":
    main()
