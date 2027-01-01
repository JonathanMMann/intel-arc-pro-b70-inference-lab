#!/usr/bin/env python3
"""Start/stop isolated B70 candidates and preserve the existing daily server."""
import argparse
from datetime import datetime, timezone
import json
import hashlib
import os
import secrets
import sys
sys.dont_write_bytecode = True
from primary_endpoint import read_primary, launch_settings, install_key
from pathlib import Path
import subprocess
import time
import urllib.request

CONFIG = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('B70_LLM_WORKSPACE', str(CONFIG.parents[1].parent/'b70-nemo-glimmer'))).expanduser().resolve()
NET = "b70-loopback-inference"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def now():
    return datetime.now(timezone.utc).isoformat()


def docker(*args, check=True):
    result = subprocess.run(["docker", *map(str, args)], capture_output=True, text=True)
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result


def inspect(name):
    result = docker("inspect", name, check=False)
    return json.loads(result.stdout)[0] if result.returncode == 0 else None


def api(port, path, key=None):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Authorization": "Bearer " + key} if key else {})
    with OPENER.open(request, timeout=10) as response:
        raw = response.read().decode()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def receipt(container):
    return {"id": container["Id"], "image": container["Image"],
            "started_at": container["State"]["StartedAt"],
            "running": container["State"]["Running"],
            "restart_policy": container["HostConfig"]["RestartPolicy"],
            "args": container["Args"], "path": container["Path"]}


def parity_containers():
    result = docker('ps','--filter','name=b70-parity-','--format','{{.Names}}')
    return [name for name in result.stdout.splitlines() if name.startswith('b70-parity-')]


def verify_runtime_files(profile):
    """Check the selected local build before interrupting an existing server."""
    for item in profile.get('runtime_files', []):
        path = (ROOT/item['path']).resolve()
        path.relative_to(ROOT)
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest != item['sha256']:
            raise RuntimeError('Runtime file differs from the tested build: '+item['path'])


def verify_serving_profile(profile):
    requirements = profile.get('serving_requirements', {})
    expected = requirements.get('capabilities', {})
    arguments = profile['args']
    for capability, flag in [('max_seq', '--max-seq'), ('max_concurrent', '--max-concurrent')]:
        if capability in expected:
            if flag not in arguments or int(arguments[arguments.index(flag)+1]) != expected[capability]:
                raise ValueError('Serving profile does not set the requested '+capability)
    if expected.get('vision') and ('--vision' not in arguments or '--no-vision' in arguments):
        raise ValueError('Serving profile must explicitly enable vision')
    pool = requirements.get('shared_kv_pool_tokens')
    if pool is not None:
        configured = int(profile.get('environment', {}).get('XE_NC_KV_POOL_TOKENS', 0))
        if configured != pool or pool != expected['max_seq'] * expected['max_concurrent']:
            raise ValueError('Shared KV pool must cover both complete context slots')


def verify_serving_capabilities(profile, capabilities):
    for field, expected in profile.get('serving_requirements', {}).get('capabilities', {}).items():
        if capabilities.get(field) != expected:
            raise RuntimeError('Server did not enable the requested '+field)


def stop_daily():
    old = inspect("qwen4-xenithium")
    if not old or not old["State"]["Running"]:
        return
    metrics = api(8000, "/metrics")
    for line in metrics.splitlines():
        if line.startswith(("vllm:num_requests_running", "vllm:num_requests_waiting")):
            if float(line.rsplit(" ", 1)[1]) != 0:
                raise RuntimeError("Daily server has active work; refusing to interrupt it")
    before = ROOT / "runs/daily-server-before.json"
    if not before.exists():
        before.write_text(json.dumps({"recorded_at": now(), **receipt(old)}, indent=2) + "\n")
    docker("stop", "--time", "30", "qwen4-xenithium")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status", "restore-daily", "logs", "verify"])
    parser.add_argument("--profile", type=Path, default=CONFIG / "profiles/nemo-daily-vision-2x256k-cache4.json")
    parser.add_argument("--stop-daily", action="store_true")
    parser.add_argument("--primary-config", type=Path, help="Read the existing LiteLLM primary route; never modify it")
    parser.add_argument("--isolated", action="store_true", help="Use only the profile endpoint for isolated testing")
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    (ROOT/'runs').mkdir(parents=True,exist_ok=True)
    name, port = profile["container"], profile["port"]
    primary = read_primary(ROOT, args.primary_config, args.isolated) if args.action in ("start", "verify") else None
    ports, server_args = launch_settings(profile, primary)
    if args.action in ("start", "verify"):
        verify_serving_profile(profile)
    key_path = ROOT / "cache" / name / "api-key"
    key = key_path.read_text().strip() if profile.get("auth") and key_path.exists() else None
    if args.action == 'verify':
        verify_runtime_files(profile)
        print(json.dumps({'profile':profile['name'],'verified_runtime_files':len(profile.get('runtime_files',[]))}))
        return
    if args.action == "restore-daily":
        for candidate in parity_containers():
            docker('stop','--time','30',candidate)
        for candidate in ("b70-nemo-exl3", "b70-glimmer"):
            if inspect(candidate):
                docker("stop", "--time", "30", candidate, check=False)
        docker("start", "qwen4-xenithium")
        print("Daily Qwen4 server restarted; its saved configuration was not replaced")
        return
    if args.action == "stop":
        if inspect(name):
            docker("stop", "--time", "30", name)
        return
    if args.action == "logs":
        result = docker("logs", "--tail", "80", name)
        print(result.stdout + result.stderr)
        return
    if args.action == "status":
        state = inspect(name)
        print(json.dumps({"container": receipt(state) if state else None,
                          "models": api(port, "/v1/models", key) if state and state["State"]["Running"] else None}, indent=2))
        return
    verify_runtime_files(profile)
    if parity_containers():
        raise RuntimeError('A task parity container is active; finish or stop it before loading another model')
    if args.stop_daily:
        stop_daily()
    elif inspect("qwen4-xenithium") and inspect("qwen4-xenithium")["State"]["Running"]:
        raise RuntimeError("Daily server is still using the B70; use --stop-daily for the authorized test")
    for other in ("b70-nemo-exl3", "b70-glimmer"):
        if other != name and (state := inspect(other)) and state["State"]["Running"]:
            raise RuntimeError(f"Another candidate is running: {other}; stop it first")
    existing = inspect(name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "runs" / ("launch-" + stamp)
    out.mkdir(parents=True)
    (out / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    if existing:
        (out / "previous.json").write_text(json.dumps(receipt(existing), indent=2) + "\n")
        docker("stop", "--time", "30", name, check=False)
        docker("rm", name)
    if docker("network", "inspect", NET, check=False).returncode:
        docker("network", "create", "--label", "b70-nemo-glimmer=true", NET)
    cache = ROOT / "cache" / name
    cache.mkdir(exist_ok=True, parents=True)
    for item in profile.get('initial_files',[]):
        source = (ROOT/item['source']).resolve()
        source.relative_to(ROOT)
        target = (cache/item['cache_target']).resolve()
        target.relative_to(cache.resolve())
        if not target.exists():
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest()!=item['sha256']:
                raise RuntimeError('Initial state seed differs from its recorded SHA256')
            target.parent.mkdir(parents=True,exist_ok=True)
            fd = os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'wb') as handle:
                handle.write(data)
    if primary:
        install_key(key_path, primary.key)
        key = primary.key
    if profile.get("auth") and not key:
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        key = secrets.token_hex(32)
        with os.fdopen(fd, "w") as handle:
            handle.write(key + "\n")
    render_gid = Path("/dev/dri/renderD128").stat().st_gid
    command = ["run", "-d", "--name", name, "--restart=no", "--device=/dev/dri",
               "--user", f"{os.getuid()}:{os.getgid()}", "--group-add", str(render_gid),
               "--ulimit", "memlock=-1:-1", "--shm-size=1g", "--cap-drop=ALL",
               "--security-opt=no-new-privileges", "--network", NET,
               "--read-only",
               "--tmpfs", "/tmp:rw,nosuid,size=2g", "-e", "HOME=/tmp", "-e", "XDG_CACHE_HOME=/cache",
               "-v", f"{ROOT / 'models'}:/models:ro", "-v", f"{cache}:/cache:rw"]
    for published_port in ports:
        command += ["-p", f"127.0.0.1:{published_port}:8000"]
    for env_key, value in profile.get("environment", {}).items():
        command += ["-e", f"{env_key}={value}"]
    if profile.get("auth"):
        command += ["-v", f"{key_path}:/run/inference.key:ro"]
        key = key_path.read_text().strip()
    if profile.get("workdir"):
        command += ["-w", profile["workdir"]]
    for mount in profile.get("mounts", []):
        command += ["-v", f"{ROOT / mount['source']}:{mount['target']}:{mount.get('mode', 'ro')}"]
    if profile.get("entrypoint"):
        command += ["--entrypoint", profile["entrypoint"]]
    command += [profile["image"], *server_args]
    (out / "docker-argv.json").write_text(json.dumps(["docker", *command], indent=2) + "\n")
    docker(*command)
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        state = inspect(name)
        if not state or not state["State"]["Running"]:
            logs = docker("logs", name, check=False)
            (out / "startup.log").write_text(logs.stdout + logs.stderr)
            raise RuntimeError("Candidate exited; see " + str(out / "startup.log"))
        try:
            models = api(port, "/v1/models", key if profile.get("auth") else None)
            if any(x.get("id") == profile["model"] for x in models.get("data", [])):
                break
        except (OSError, ValueError):
            pass
        time.sleep(2)
    else:
        raise TimeoutError("Candidate did not become ready in 900 seconds")
    capabilities = None
    if profile.get("serving_requirements", {}).get("capabilities"):
        capabilities = api(port, "/v1/capabilities", key)
        verify_serving_capabilities(profile, capabilities)
    if primary:
        primary_models = api(primary.port, "/v1/models", primary.key)
        if not any(x.get("id") == profile["model"] for x in primary_models.get("data", [])):
            raise RuntimeError("Primary endpoint does not expose the selected model")
    logs = docker("logs", name, check=False)
    (out / "startup.log").write_text(logs.stdout + logs.stderr)
    (out / "models.json").write_text(json.dumps(models, indent=2) + "\n")
    result = {"ready": True, "profile": profile["name"], "receipt": str(out),
              "container": receipt(inspect(name)), "port": port, "models": models,
              "published_ports": ports, "primary_endpoint": primary.metadata() if primary else None,
              "capabilities": capabilities}
    (ROOT / (name + "-active.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
