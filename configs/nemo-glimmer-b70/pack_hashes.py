#!/usr/bin/env python3
"""Record or verify every runtime-loaded derived Glimmer pack file."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(pack,manifest):
    expected=json.loads(manifest.read_text())
    actual={p.relative_to(pack).as_posix() for p in pack.rglob('*') if p.is_file() and p.suffix in {'.bin','.safetensors','.json','.jinja'}}
    if actual!={f['path'] for f in expected['files']}:
        raise RuntimeError('Derived pack has missing or additional runtime files')
    for row in expected['files']:
        path=(pack/row['path']).resolve();path.relative_to(pack.resolve())
        with path.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
        if path.stat().st_size!=row['bytes'] or digest!=row['sha256']:
            raise RuntimeError('Derived pack differs: '+row['path'])
    return len(expected['files'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['record','verify'])
    p.add_argument('--pack',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    args=p.parse_args()
    if args.action=='verify':
        print(json.dumps({'verified_files':verify(args.pack,args.manifest)}));return
    if args.manifest.exists():raise SystemExit('Manifest exists; preserving the recorded reference')
    rows=[]
    for path in sorted(args.pack.rglob('*')):
        if not path.is_file() or path.suffix not in {'.bin','.safetensors','.json','.jinja'}:continue
        with path.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
        rows.append({'path':path.relative_to(args.pack).as_posix(),'bytes':path.stat().st_size,'sha256':digest})
    result={'schema':'glimmer-derived-pack-sha256-v1','official_int4_revision':'a40eef960bfbb0afd41ced4ba1fc168f46d968bf',
        'recipe_revision':'b7b277cd4e1c14b7ece198c6bb799db77116b066','files':rows,
        'note':'Hashes of the locally tested derived pack. Source checkpoint and GGUF checksums and repacking validation are recorded separately. No model data is embedded in this manifest.'}
    args.manifest.parent.mkdir(parents=True,exist_ok=True)
    args.manifest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'files':len(rows),'bytes':sum(r['bytes'] for r in rows)}))


if __name__=='__main__':
    main()
