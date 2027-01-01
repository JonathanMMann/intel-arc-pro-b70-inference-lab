#!/usr/bin/env python3
"""Reproduce pinned sources/models/runtime without changing host GPU packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

sys.dont_write_bytecode = True

CONFIG = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('B70_LLM_WORKSPACE', str(CONFIG.parents[1].parent/'b70-nemo-glimmer'))).expanduser().resolve()
PINS = json.loads((CONFIG / "pins.json").read_text())


def run(argv, **kwargs):
    subprocess.run([str(x) for x in argv], check=True, **kwargs)


def metadata(item):
    url = f"https://huggingface.co/api/models/{item['repo']}/revision/{item['revision']}?blobs=true"
    with urllib.request.urlopen(url, timeout=120) as response:
        data = json.load(response)
    if data["sha"] != item["revision"]:
        raise RuntimeError("Hub resolved a different revision")
    return data


def download(name, verify):
    item = PINS["models"][name]
    directory = ROOT / "models" / item["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    data = metadata(item)
    files = [{"path": x["rfilename"], "size": x.get("size"),
              "sha256": (x.get("lfs") or {}).get("sha256")}
             for x in data["siblings"]]
    receipt = {"repo": item["repo"], "revision": data["sha"], "files": files}
    manifests = ROOT / "manifests"
    manifests.mkdir(exist_ok=True)
    (manifests / f"{name}-expected.json").write_text(json.dumps(receipt, indent=2) + "\n")
    env = dict(os.environ, HF_HOME=str(ROOT / "cache/huggingface"), HF_HUB_DISABLE_TELEMETRY="1")
    run([shutil.which("hf") or "hf", "download", item["repo"], "--revision", item["revision"],
         "--local-dir", directory], env=env)
    checked = []
    for item_file in files:
        path = directory / item_file["path"]
        if not path.is_file():
            raise RuntimeError(f"Missing checkpoint file: {item_file['path']}")
        if item_file["size"] is not None and path.stat().st_size != item_file["size"]:
            raise RuntimeError(f"Size mismatch: {item_file['path']}")
        row = {"path": item_file["path"], "size": path.stat().st_size}
        if verify and item_file["sha256"]:
            h = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    h.update(block)
            row["sha256"] = h.hexdigest()
            if row["sha256"] != item_file["sha256"]:
                raise RuntimeError(f"SHA256 mismatch: {item_file['path']}")
        checked.append(row)
    (manifests / f"{name}-verified.json").write_text(json.dumps({
        "repo": item["repo"], "revision": data["sha"], "lfs_sha256_verified": verify,
        "files": checked}, indent=2) + "\n")


def build_xe(source, image, revision):
    run([ROOT / "source/xe-serve/scripts/xe-exec", "--timeout", "3600", "--max-lines", "80", "--", "docker", "build",
         "--build-arg", "XE_SERVE_VERSION=" + PINS["xe_version"],
         "--build-arg", "SOURCE_REVISION=" + revision,
         "--build-arg", "BUILD_KERNELS=pack", "--build-arg", "KERNEL_PACK_VERSION=" + PINS["kernel_version"],
         "--build-arg", "KERNELS_SHA256=" + PINS["kernel_sha256"], "-t", image, source])


def xe():
    source = ROOT / "source/xe-serve"
    if not source.exists():
        run(["git", "clone", "--depth", "1", "--branch", PINS["xe_version"], PINS["xe_source"], source])
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != PINS["xe_revision"]:
        raise RuntimeError("Existing source differs from the pinned revision; it was not changed")
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Source has edits; record them and build a separately named image")
    build_xe(source, PINS['xe_image'], PINS['xe_revision'])


def xe_eos():
    item = PINS['xe_http_eos']
    patch = CONFIG/item['patch']
    if hashlib.sha256(patch.read_bytes()).hexdigest() != item['patch_sha256']:
        raise RuntimeError('HTTP compatibility patch hash differs from the recorded patch')
    reference = ROOT/'source/xe-serve'
    pinned_checkout(reference,PINS['xe_source'],PINS['xe_revision'])
    if subprocess.check_output(['git','-C',reference,'status','--porcelain'],text=True).strip():
        raise RuntimeError('Reference checkout has edits; refusing an unrecorded build helper')
    source = ROOT/'source/xe-serve-http-eos'
    pinned_checkout(source,PINS['xe_source'],PINS['xe_revision'])
    status = subprocess.check_output(['git','-C',source,'status','--porcelain'],text=True)
    if not status:
        run(['git','-C',source,'apply',patch])
    changed = set(subprocess.check_output(['git','-C',source,'diff','HEAD','--name-only'],text=True).splitlines())
    changed.update(subprocess.check_output(['git','-C',source,'ls-files','--others','--exclude-standard'],text=True).splitlines())
    if changed != set(item['files']):
        raise RuntimeError('Patched source has additional or missing edits; it was not overwritten')
    for name,digest in item['files'].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Patched source file differs: '+name)
    build_xe(source,item['image'],PINS['xe_revision']+'+http-ignore-eos1')


def pinned_checkout(path, url, revision):
    if not path.exists():
        path.mkdir(parents=True)
        run(["git", "init", path])
        run(["git", "-C", path, "remote", "add", "origin", url])
        run(["git", "-C", path, "fetch", "--depth", "1", "origin", revision])
        run(["git", "-C", path, "checkout", "--detach", "FETCH_HEAD"])
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise RuntimeError("Existing checkout differs from pinned revision: " + str(path))


def glimmer_bline():
    outer = ROOT / "source/glimmer-b70"
    runtime = ROOT / "source/glimmer-runtime"
    pinned_checkout(outer, "https://github.com/otaliptus/glimmer-1.5-b70.git", "b7b277cd4e1c14b7ece198c6bb799db77116b066")
    pinned_checkout(runtime, "https://github.com/nxtlvlyt/b-line.git", "013c4c798388e708ea31a69fe035ced1b661410c")
    if subprocess.check_output(["git", "-C", str(outer), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Glimmer recipe has local edits; refusing an unrecorded recipe")
    env = dict(os.environ, IMAGE="b70-nemo-glimmer/glimmer-toolchain:pinned", JOBS="4",
               HF_HOME=str(ROOT / "cache/huggingface"), PIP_CACHE_DIR=str(ROOT / "cache/pip"),
               PIP_CONSTRAINT=str(CONFIG/'glimmer-pack-constraints.txt'),HF_HUB_DISABLE_TELEMETRY="1")
    run([ROOT / "source/xe-serve/scripts/xe-exec", "--timeout", "7200", "--max-lines", "60", "--",
         outer / "scripts/build-runtime-b70.sh", runtime], env=env)
    run([outer / "scripts/get-models.sh", ROOT / "models/glimmer-bline"], env=env)
    from pack_hashes import verify
    manifest = CONFIG/'glimmer-derived-pack-sha256.json'
    if not manifest.is_file():
        raise RuntimeError('The tested derived-pack hash manifest is required; an unchecked existing pack is not accepted')
    print(json.dumps({'derived_pack_verified_files':verify(ROOT/'models/glimmer-bline/qat-pack',manifest)}))


def source_tree(source):
    with tempfile.TemporaryDirectory() as temporary:
        env = dict(os.environ,GIT_INDEX_FILE=str(Path(temporary)/'index'))
        run(['git','-C',source,'read-tree','HEAD'],env=env)
        run(['git','-C',source,'add','-A'],env=env)
        return subprocess.check_output(['git','-C',source,'write-tree'],env=env,text=True).strip()


def glimmer_tokenize():
    item = PINS['glimmer_native_tokenize']
    patch = CONFIG/item['patch']
    if hashlib.sha256(patch.read_bytes()).hexdigest()!=item['patch_sha256']:
        raise RuntimeError('Native counting patch does not match the recorded hash')
    outer = ROOT/'source/glimmer-b70'
    source = ROOT/'source/glimmer-runtime-tokenize'
    pinned_checkout(outer,'https://github.com/otaliptus/glimmer-1.5-b70.git',item['recipe_revision'])
    if subprocess.check_output(['git','-C',outer,'status','--porcelain'],text=True).strip():
        raise RuntimeError('Public recipe has unrecorded changes')
    pinned_checkout(source,'https://github.com/nxtlvlyt/b-line.git',item['base'])
    tree = source_tree(source)
    base_tree = subprocess.check_output(['git','-C',source,'rev-parse','HEAD^{tree}'],text=True).strip()
    if tree == base_tree:
        for filename in sorted((outer/'patches').glob('00*.patch')):
            run(['git','-C',source,'apply','--whitespace=nowarn',filename])
        tree = source_tree(source)
    if tree == item['author_tree']:
        run(['git','-C',source,'apply',patch])
    if source_tree(source)!=item['candidate_tree']:
        raise RuntimeError('Native counting source differs; existing edits were not overwritten')
    image = 'b70-nemo-glimmer/glimmer-toolchain:pinned'
    run([ROOT/'source/xe-serve/scripts/xe-exec','--cpu-only','--timeout','3600','--max-lines','60','--',
         'docker','run','--rm','--network','none','--user',f'{os.getuid()}:{os.getgid()}',
         '--cap-drop=ALL','--security-opt=no-new-privileges','-e','HOME=/tmp',
         '-v',str(source)+':/src:rw','-w','/src','--entrypoint','bash',image,'-c',
         'set -e; source scripts/oneapi-env.sh; cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx; exec cmake --build build --target bline-server -j 4'])


def nemo_expert_seed():
    item=PINS['nemo_expert_seed']
    source=ROOT/'source/nemo-b70'
    pinned_checkout(source,item['source'],item['revision'])
    if subprocess.check_output(['git','-C',source,'status','--porcelain'],text=True).strip():
        raise RuntimeError('Expert-seed source has unrecorded edits')
    if hashlib.sha256((source/item['file']).read_bytes()).hexdigest()!=item['sha256']:
        raise RuntimeError('Nemo expert-frequency seed differs from its recorded checksum')
    if hashlib.sha256((source/item['draft_file']).read_bytes()).hexdigest()!=item['draft_sha256']:
        raise RuntimeError('Nemo proposal-token list differs from its recorded checksum')


def nemo_f9_reference():
    """Build the isolated binary; profiles explicitly retain the accepted pack."""
    item=json.loads((CONFIG/'manifests/nemo-f9-tuned-source.json').read_text())
    patch=CONFIG/item['patch']
    if hashlib.sha256(patch.read_bytes()).hexdigest()!=item['patch_sha256']:
        raise RuntimeError('Accepted-release port patch hash differs')
    nemo_expert_seed()
    source=ROOT/'source/xe-serve-nemo-f9-tuned'
    pinned_checkout(source,PINS['xe_source'],item['base'])
    tree=source_tree(source)
    base_tree=subprocess.check_output(['git','-C',source,'rev-parse','HEAD^{tree}'],text=True).strip()
    if tree==base_tree:run(['git','-C',source,'apply','--whitespace=nowarn',patch])
    if source_tree(source)!=item['candidate_tree']:
        raise RuntimeError('Port source differs; existing edits were preserved')
    (ROOT/'runs').mkdir(parents=True,exist_ok=True)
    run([ROOT/'source/xe-serve/scripts/xe-exec','--gpu-lock','0','--timeout','14400','--max-lines','80','--',
        'python3',CONFIG/'build_nemo_f9.py'])


def nemo_draft_pack():
    download('nemo-dflash', True)
    destination = ROOT / 'models/nemo-dflash-int4'
    if destination.exists():
        packed = destination/'model.safetensors'
        if packed.is_file():
            with packed.open('rb') as handle:
                digest = hashlib.file_digest(handle,'sha256').hexdigest()
            if digest == '7ab8c50a0a6d02ba3ced51b60d2db971b6b6542d206845e69c96277f04ae16f3':
                print('Existing INT4 drafter matches the upstream supported SHA256')
                return
        raise RuntimeError('Existing packed drafter differs; it was not overwritten')
    envdir = ROOT / 'cache/packing-venv'
    if not (envdir/'bin/python').exists():
        run(['python3', '-m', 'venv', envdir])
    run([envdir/'bin/pip','install','--disable-pip-version-check','numpy==2.6.0'])
    run([ROOT/'source/xe-serve/scripts/xe-exec','--cpu-only','--timeout','600','--max-lines','30','--',
        envdir/'bin/python',ROOT/'source/xe-serve/tools/pack_nemochonk_dflash2.py',
        ROOT/'models/nemo-dflash-bf16',destination,'--int4'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=["xe", "xe-eos", "nemo", "nemo-expert-seed", "nemo-f9-reference", "nemo-dflash", "nemo-dflash-int4", "glimmer", "glimmer-assistant", "glimmer-bf16-assistant", "glimmer-bline", "glimmer-tokenize", "all"])
    parser.add_argument("--verify", action="store_true", help="Hash every Hub LFS file against its pinned expected SHA256")
    args = parser.parse_args()
    (ROOT/'source').mkdir(parents=True,exist_ok=True)
    for name in (["xe", "xe-eos", "nemo", "nemo-f9-reference", "glimmer-bline", "glimmer-tokenize"] if args.component == "all" else [args.component]):
        if name == "xe":
            xe()
        elif name == 'xe-eos':
            xe_eos()
        elif name == "glimmer-bline":
            glimmer_bline()
        elif name == 'glimmer-tokenize':
            glimmer_tokenize()
        elif name == 'nemo-expert-seed':
            nemo_expert_seed()
        elif name == 'nemo-f9-reference':
            nemo_f9_reference()
        elif name == 'nemo-dflash-int4':
            nemo_draft_pack()
        else:
            download(name, args.verify)


if __name__ == "__main__":
    main()
