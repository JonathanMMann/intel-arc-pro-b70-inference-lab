"""Privacy checks for files that can be committed; never print matched values."""
from __future__ import annotations

import bisect
import ipaddress
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit


PATTERNS = {
    "credential token": re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{20,}|[A]KIA[0-9A-Z]{16}|[A]SIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,})\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    "home-directory path": re.compile(r"/(?:home|Users)/[^/\s\"'\\<>]+"),
    "Windows profile path": re.compile(r"[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/][^\s\"<>]+"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}\b"),
    "JWT": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    "hardware UUID": re.compile(r"\b(?:GPU|MIG)-[0-9a-fA-F-]{32,}"),
    "bearer credential": re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_.=-]{12,}"),
}
URLS = re.compile(r"https?://[^\s\"'<>\\]+")
IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
PRIVATE_NETWORKS = [ipaddress.ip_network(value) for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
OPERATIONAL_FIELDS = re.compile(r'"(?:container_id|container_ids|container_name|hostname|machine_id|machine_uuid|other_active_services|NetworkSettings|HostConfig|Mounts)"\s*:')
CONTAINER_ID = re.compile(r'"id"\s*:\s*"[0-9a-f]{64}"')
PRIVATE_NAMES = {".env", "api-key", "id_rsa", "id_ed25519", "credentials.json", "secrets.json"}


def publication_paths(root):
    """Include tracked ignored files, exclude untracked private/ignored workspaces."""
    result = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                            cwd=root, check=True, capture_output=True)
    return sorted({Path(root) / name.decode() for name in result.stdout.split(b"\0") if name})


def findings(text, relative):
    results = []
    breaks = [m.start() for m in re.finditer("\n", text)]
    def add(rule, offset):
        results.append((rule, bisect.bisect_left(breaks, offset) + 1))
    for rule, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            value = match.group(0)
            if rule == "email address":
                domain = value.rsplit("@", 1)[1].lower()
                if value.lower() == "noreply@github.com" or domain.endswith(".noreply.github.com") or domain in {"users.noreply.github.com", "example.com", "example.org", "example.net"} or domain.endswith((".test", ".invalid")):
                    continue
            if rule == "bearer credential" and (relative.startswith("benchmarks/tests/") or Path(relative).name.startswith("test_")):
                if value.split(None, 1)[1].startswith(("offline-", "fixture-", "local-test-")):
                    continue
            add(rule, match.start())
    for match in URLS.finditer(text):
        try:
            url = urlsplit(match.group(0))
            host = url.hostname
        except ValueError:
            continue
        if url.username is not None or url.password is not None:
            fixture = (Path(relative).name.startswith("test_") and host == "127.0.0.1"
                       and url.username == "user" and url.password == "pass")
            if not fixture:
                add("credential in URL", match.start())
        try:
            address = ipaddress.ip_address(host or "")
        except ValueError:
            if host and host.endswith((".lan", ".internal", ".home", ".ts.net")):
                add("private service URL", match.start())
            continue
        documentation = any(address in network for network in (
            ipaddress.ip_network("192.0.2.0/24"), ipaddress.ip_network("198.51.100.0/24"),
            ipaddress.ip_network("203.0.113.0/24"), ipaddress.ip_network("2001:db8::/32"))
            if address.version == network.version)
        if address.is_private and not (address.is_loopback or address.is_unspecified or documentation):
            add("private service URL", match.start())
    if relative.startswith("artifacts/"):
        for pattern, rule in ((OPERATIONAL_FIELDS, "operational metadata in public artifact"),
                              (CONTAINER_ID, "container identity in public artifact")):
            for match in pattern.finditer(text):
                add(rule, match.start())
        for match in IPV4.finditer(text):
            try:
                address = ipaddress.ip_address(match.group(0))
            except ValueError:
                continue
            if any(address in network for network in PRIVATE_NETWORKS):
                add("private network literal in public artifact", match.start())
    return results


def scan(root):
    results = []
    root = Path(root).resolve()
    for path in publication_paths(root):
        relative = path.relative_to(root).as_posix()
        if path.name in PRIVATE_NAMES or path.suffix.lower() in {".pem", ".p12", ".pfx", ".key"}:
            results.append((relative, "credential file", 1))
        if path.is_symlink():
            try:
                path.resolve().relative_to(root)
            except ValueError:
                results.append((relative, "symlink outside publication tree", 1))
            continue
        if not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue  # The repository's binary-file check handles this separately.
        results.extend((relative, rule, line) for rule, line in findings(text, relative))
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    errors = scan(root)
    for path, rule, line in errors:
        print(f"{path}:{line}: {rule}")
    if not errors:
        print("Publication privacy checks passed; matched values are never logged.")
    raise SystemExit(bool(errors))
