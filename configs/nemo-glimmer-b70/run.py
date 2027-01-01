#!/usr/bin/env python3
"""Build or run one B70 candidate, keeping runtime data outside the public repo."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

CONFIG=Path(__file__).resolve().parent
REPOSITORY=CONFIG.parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['setup','start','stop','status','restore-daily'])
    p.add_argument('model',choices=['nemo','glimmer','all'],nargs='?',default='nemo')
    p.add_argument('--workspace',type=Path,default=Path(os.environ.get('B70_LLM_WORKSPACE',str(REPOSITORY.parent/'b70-nemo-glimmer'))))
    p.add_argument('--profile',type=Path)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--primary-config',type=Path,help='Read the existing LiteLLM primary route without changing it')
    p.add_argument('--isolated',action='store_true',help='Use only the profile endpoint for isolated testing')
    args=p.parse_args()
    workspace=args.workspace.expanduser().resolve()
    if workspace==REPOSITORY or REPOSITORY in workspace.parents:
        p.error('Choose a workspace outside the public repository for weights and private run data')
    env=dict(os.environ,B70_LLM_WORKSPACE=str(workspace),PYTHONDONTWRITEBYTECODE='1')
    if args.action=='setup':
        components=['xe']+(['xe-eos','nemo','nemo-f9-reference'] if args.model=='nemo' else ['glimmer-bline','glimmer-tokenize'] if args.model=='glimmer' else ['xe-eos','nemo','nemo-f9-reference','glimmer-bline','glimmer-tokenize'])
        commands=[[sys.executable,str(CONFIG/'setup.py'),component,'--verify'] for component in components]
    else:
        if args.model=='all' and args.action!='restore-daily':
            p.error('Choose one model for the single B70')
        profile=args.profile or CONFIG/'profiles'/('nemo-daily-vision-2x256k-cache4.json' if args.model=='nemo' else 'glimmer-nt-original-512k-cache4-low.json')
        commands=[[sys.executable,str(CONFIG/'manage.py'),args.action,'--profile',str(profile)]]
        if args.action=='start':
            commands[0].append('--stop-daily')
            other=CONFIG/'profiles'/('glimmer-nt-original-512k-cache4-low.json' if args.model=='nemo' else 'nemo-daily-vision-2x256k-cache4.json')
            commands.insert(0,[sys.executable,str(CONFIG/'manage.py'),'stop','--profile',str(other)])
            commands.insert(0,[sys.executable,str(CONFIG/'manage.py'),'verify','--profile',str(profile)])
    if args.primary_config and args.isolated:
        p.error('--primary-config and --isolated cannot be combined')
    for command in commands:
        if Path(command[1]).name == 'manage.py':
            if args.primary_config:
                command += ['--primary-config',str(args.primary_config)]
            if args.isolated:
                command.append('--isolated')
    if args.dry_run:
        import json
        print(json.dumps({'workspace':str(workspace),'commands':commands},indent=2))
        return
    for command in commands:
        subprocess.run(command,env=env,check=True)


if __name__=='__main__':
    main()
