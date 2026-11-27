"""Windows-only PCGRL 20.48M campaign: smoke validation, start, status, stop.

Never starts training merely by import. Must explicitly call 'validate' then 'start'.
The original main_training campaign is not modified.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
CAMPAIGN=ROOT/'campaigns'/'binary_20m_continuation'
BASELINE=10_240_000
TARGET=20_480_000

# Do not import any Torch modules before command checks.


def precheck():
    if os.name!='nt':raise RuntimeError('This tool only supports Windows')
    ready=json.loads((ROOT/'EXTENSION_READY.json').read_text(encoding='utf-8'))
    if ready['budget']!=TARGET or ready['run_count']!=9:raise RuntimeError('Readiness metadata invalid')
    sys.path.insert(0,str(ROOT))
    from pcgrl_config import fingerprint
    from pcgrl_runtime_io import sha
    if fingerprint()!=ready['fingerprint'] or sha(ROOT/'launcher.py')!=ready['launcher_sha256']:
        raise RuntimeError('Extension source/library fingerprint changed: refuse learner')
    runs=json.loads((CAMPAIGN/'campaign.json').read_text(encoding='utf-8'))['runs']
    if len(runs)!=9 or len(set(runs))!=9:raise RuntimeError('Campaign run list invalid')
    for run in runs:
        p=Path(run)
        if p.parent.resolve()!=CAMPAIGN.resolve():raise RuntimeError('Path outside extension campaign: '+run)
    return ready,runs


def validate():
    ready,runs=precheck()
    if (ROOT/'EXTENSION_SMOKE_PASS.json').exists():
        raise RuntimeError('Smoke already passed. Refuse overwrite; use status/start')
    from pcgrl_runtime_io import write_json,unique,read_json,sha
    from pcgrl_config import create_run
    from pcgrl_checkpoint import latest_checkpoint
    from launcher import launch
    parent=ROOT/'validation'/('budget_extension_'+unique())
    (parent/'control').mkdir(parents=True,exist_ok=False)
    outcomes=[]
    for rep in ('narrow','turtle','wide'):
        name=rep+'_seed_42'
        source=CAMPAIGN/name
        target=create_run(parent/name,rep,42,parent,validation=True)
        imported=next((source/'checkpoints').glob('*/EXTENSION_ADOPTION.json')).parent
        dst=target/'checkpoints'/imported.name
        dst.mkdir(exist_ok=False)
        for filename in ('model.zip','runtime.pkl','COMMITTED.json','EXTENSION_ADOPTION.json'):
            shutil.copy2(imported/filename,dst/filename)
            if sha(imported/filename)!=sha(dst/filename):raise RuntimeError('Smoke checkpoint SHA mismatch')
        print('SMOKE_START',name,flush=True)
        code,session=launch(target,resume=dst,validation_limit=1,review_smoke=True,strict_resources=False)
        log=(session/'console.log').read_text(encoding='utf-8',errors='replace')
        if code!=20 or not (session/'result.json').exists():
            print('SMOKE_ERROR_LOG:',log[-6000:],flush=True)
            raise RuntimeError('Smoke failed: '+name+' '+str(session))
        result=read_json(session/'result.json')
        if (result['reason']!='validation_limit' or result['timesteps']!=BASELINE+6400
             or result['rounds']!=1601 or result['optimizer_steps']!=25616):
            raise RuntimeError('Smoke counters mismatch: '+name)
        if 'BASELINE_TO_20M_BOUNDARY_PASS' not in log or 'timesteps=10246400' not in log:
            raise RuntimeError('Smoke continuation boundary/optimizer log missing: '+name)
        isolation=read_json(session/'review_isolation.json')
        if not isolation['state_unchanged'] or not isolation['complete']:
            raise RuntimeError('Smoke development review state contamination: '+name)
        committed=read_json(Path(result['checkpoint'])/'COMMITTED.json')
        from pcgrl_config import config,logical_hash,fingerprint
        if committed['fingerprint']!=fingerprint() or committed['config_hash']!=logical_hash(config(rep,42)):
            raise RuntimeError('Smoke post-update checkpoint has incorrect config/fingerprint')
        if committed['signatures']['timesteps']!=BASELINE+6400:
            raise RuntimeError('Smoke checkpoint step mismatch')
        outcomes.append({'representation':rep,'session':str(session),'checkpoint':str(result['checkpoint']),
                         'timesteps':result['timesteps'],'optimizer_steps':result['optimizer_steps']})
        print('SMOKE_PASS',name,flush=True)
    write_json(ROOT/'EXTENSION_SMOKE_PASS.json',{'schema':1,'fingerprint':ready['fingerprint'],
        'tests':outcomes,'purpose':'3 one-update continuation tests; main campaign not started'})
    print('THREE_REPRESENTATION_SMOKE_PASS',flush=True)
    print('MAIN_TRAINING_NOT_STARTED',flush=True)


def start():
    ready,runs=precheck()
    smoke=ROOT/'EXTENSION_SMOKE_PASS.json'
    if not smoke.is_file():raise RuntimeError('Run validate successfully before starting main training')
    result=json.loads(smoke.read_text(encoding='utf-8'))
    if result['fingerprint']!=ready['fingerprint'] or len(result['tests'])!=3:
        raise RuntimeError('Three-rep validation proof invalid')
    print('EXTENSION_20M_MAIN_START',flush=True)
    print('TARGET_STEPS_PER_RUN',TARGET,flush=True)
    from launcher import main
    sys.argv=[str(ROOT/'launcher.py'),'resume','--campaign',str(CAMPAIGN)]
    return main()


def status():
    ready,runs=precheck()
    from launcher import main
    sys.argv=[str(ROOT/'launcher.py'),'status','--campaign',str(CAMPAIGN)]
    return main()


def stop():
    ready,runs=precheck()
    from launcher import main
    sys.argv=[str(ROOT/'launcher.py'),'stop','--campaign',str(CAMPAIGN)]
    return main()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['validate','start','status','stop'])
    args=ap.parse_args()
    if Path(sys.executable).resolve()!= (WORK/'.venv/Scripts/python.exe').resolve():
        raise RuntimeError('Run via original DO_AN/.venv/Scripts/python.exe')
    return {'validate':validate,'start':start,'status':status,'stop':stop}[args.action]() or 0

if __name__=='__main__':sys.exit(main())
