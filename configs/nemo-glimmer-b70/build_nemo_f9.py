#!/usr/bin/env python3
"""Build the pinned F9 source port; deployment explicitly retains the release kernel pack."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.dont_write_bytecode = True
from setup import ROOT, CONFIG, source_tree

SOURCE = ROOT/'source/xe-serve-nemo-f9-tuned'
STEMS = 'nemochonk_ops,nemochonk_ops_decode128,nemochonk_exl3_ops,nemochonk_vision,qwen4_exl3,qwen4_exl3_decode128,exl3_dense_prefill_l2,xe2_ops,xe2_ops_decode128,qwen4_ops,qwen4_ops_decode128'
IMAGE = 'b70-nemo-glimmer/nemo-f9-build:pinned'
EXPECTED_TREE = '329353803c78326ff50b5f2125b3dffc424ed17c'
CPU_SUITES = 'test_spec_sampling_dist_cpu,test_sampler_nucleus_topk_cpu,test_spec_eos_contract_cpu,test_nemochonk_adaptive_mtp_eos_cpu,test_glm5_spec_cpu,test_nemochonk_cpu,test_nemochonk_slot_rows_cpu,test_http_eos_policy_cpu,test_http_boundary_cpu,test_env_num_cpu,test_nemochonk_draft_list_cpu'
ASAN_SUITES = 'test_http_eos_policy_cpu,test_http_boundary_cpu,test_nemochonk_draft_list_cpu'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/nemo-f9-build')
    args=p.parse_args()
    manifest=json.loads((CONFIG/'manifests/nemo-f9-tuned-source.json').read_text())
    expected_binary=manifest['tested_runtime_binary_sha256']
    if manifest['candidate_tree']!=EXPECTED_TREE or hashlib.sha256((CONFIG/manifest['patch']).read_bytes()).hexdigest()!=manifest['patch_sha256']:
        raise RuntimeError('Recorded source patch differs')
    if source_tree(SOURCE)!=EXPECTED_TREE:
        raise SystemExit('Prepared source differs from the recorded tree')
    prior=args.out/'receipt.json'
    if prior.exists():
        receipt=json.loads(prior.read_text())
        for name,digest in receipt['files'].items():
            if hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()!=digest:
                raise SystemExit('Existing build differs: '+name+'; use --out NEW_DIRECTORY for a preserved rebuild')
        if receipt['files']['build/xe-serve']!=expected_binary:
            raise SystemExit('Existing binary differs from the tested deployment; preserve it and validate a separate candidate')
        print('Existing dual-SKU-gated build matches every recorded artifact SHA256',flush=True)
        return
    active = subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
    if any(n in {'b70-nemo-exl3','b70-glimmer','qwen4-xenithium'} or n.startswith('b70-parity-') for n in active):
        raise SystemExit('Stop managed GPU servers before this build; timing must remain isolated')
    out = args.out
    out.mkdir(exist_ok=False)
    stages=[]

    def run(name,command,timeout=3600):
        print('START '+name,flush=True)
        start=time.monotonic()
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run(list(map(str,command)),stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        row={'stage':name,'returncode':result.returncode,'elapsed_s':time.monotonic()-start}
        stages.append(row);(out/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        if result.returncode:raise RuntimeError(name+' failed; retain the compiler log')

    run('toolchain',['docker','build','-f',ROOT/'source/nemo-b70/docker/Dockerfile.build','-t',IMAGE,ROOT/'source/nemo-b70/docker'])
    common=['docker','run','--rm','--network','none','--user',f'{os.getuid()}:{os.getgid()}',
        '--cap-drop=ALL','--security-opt=no-new-privileges','-e','HOME=/tmp','-v',str(SOURCE)+':/src:rw']
    run('server',common+['-w','/src','--entrypoint','bash',IMAGE,'-c',
        'set -e; g++ --version; cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release; exec cmake --build build --target xe-serve -j 4'])
    run('dual-sku-kernels',common+['-w','/src/kernels','-e','KERNEL_DEVS=bmg_g21,bmg_g31','-e','ONLY_STEMS='+STEMS,
        '-e','BUILD_ALL_JOBS=4','--entrypoint','bash',IMAGE,'./build_all.sh'],7200)
    run('cpu-gates',common+['-w','/src','--entrypoint','python3',IMAGE,'tests/cpu_suites.py','--only',CPU_SUITES,'--jobs','4'])
    run('http-asan',common+['-w','/src','--entrypoint','python3',IMAGE,'tests/cpu_suites.py','--only',ASAN_SUITES,'--jobs','2','--sanitizer','asan'])
    files=[SOURCE/'build/xe-serve']
    for stem in STEMS.split(','):
        for suffix in ['_bmg_g21.bin','_bmg_g31.bin','.spv']:
            path=SOURCE/'kernels'/(stem+suffix)
            if not path.is_file():raise RuntimeError('Required compiled module missing: '+path.name)
            files.append(path)
    receipt={'source_tree':source_tree(SOURCE),'image':IMAGE,
        'image_id':subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip(),
        'compiler_targets':['bmg_g21','bmg_g31'],'spill_and_fp64_gate':'build_all.sh passed all selected dispatched modules; compiler logs retained',
        'files':{str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'note':'Compile evidence on both SKUs; real-model runtime validation on the B70 is a separate gate. No B60 hardware performance claim.'}
    if receipt['source_tree']!=EXPECTED_TREE:raise RuntimeError('Source changed during build')
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if receipt['files']['build/xe-serve']!=expected_binary:
        raise RuntimeError('Built binary differs from the tested deployment; all logs/hashes retained, but deployment is not approved by this receipt')
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':
    main()
