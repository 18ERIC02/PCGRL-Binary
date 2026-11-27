"""Sequential production supervisor. No training on create/status/stop commands."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from pcgrl_runtime_io import ROOT,WORK,GIB,system,now,unique,write_json,read_json,contained,request_stop,stop_tokens,terminate_owned_tree,sha
from pcgrl_config import REPS,SEEDS,create_run,prepare_development,validate_run,fingerprint

def new_session(run,meta,resume=None):
    session=Path(run)/'sessions'/unique();session.mkdir(exist_ok=False)
    write_json(session/'session.json',{'created_utc':now(),'resume':str(resume) if resume else None,
        'acknowledged_stop_tokens':stop_tokens([Path(run)/'control',Path(meta['campaign'])/'control'])},exclusive=True)
    return session

def launch(run,resume=None,validation_limit=None,review_smoke=False,strict_resources=True):
    run,meta=validate_run(run)
    if meta['validation'] and validation_limit is None:raise RuntimeError('Validation artifacts cannot be launched as main runs')
    if not meta['validation']:
        ready=read_json(ROOT/'READY_SOURCE_FINGERPRINT.json')
        if ready['fingerprint']!=fingerprint() or ready['launcher_sha256']!=sha(ROOT/'launcher.py'):
            raise RuntimeError('Readiness source/library fingerprint changed; revalidate before main training')
    if strict_resources:
        s=system()
        if s['physical_available']<4*GIB or s['commit_limit']-s['commit_total']<8*GIB:
            raise RuntimeError('Preflight requires >=4 GiB available RAM and >=8 GiB commit headroom; close background apps')
        if shutil.disk_usage(ROOT).free<10*GIB:raise RuntimeError('Preflight disk free <10 GiB')
    if resume:
        # Imported only here; actual learner revalidates full fingerprint and checksums.
        resume=contained(resume,run/'checkpoints')
        if not (resume/'COMMITTED.json').exists():raise RuntimeError('Incomplete/uncommitted checkpoint')
    elif any((run/'sessions').iterdir()):raise RuntimeError('Existing run: use resume; fresh start never overwrites old state')
    session=new_session(run,meta,resume)
    cmd=[str(WORK/'.venv/Scripts/python.exe'),'-B','-u',str(ROOT/'train_run.py'),'--run',str(run),'--session',str(session)]
    if resume:cmd+=['--resume',str(resume)]
    if validation_limit is not None:cmd+=['--validation-limit',str(validation_limit)]
    if review_smoke:cmd+=['--review-smoke']
    with (session/'console.log').open('x',encoding='utf-8') as output:
        process=subprocess.Popen(cmd,cwd=WORK,stdout=output,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        write_json(session/'process.json',{'pid':process.pid,'cmd':cmd,'created_utc':now()},exclusive=True)
        stop_sent=False;emergency=None
        while process.poll() is None:
            try:time.sleep(2)
            except KeyboardInterrupt:
                if not stop_sent:request_stop(run/'control','Supervisor Ctrl+C: finish current full update');stop_sent=True
            s=system()
            if s['physical_available']<.5*GIB or s['commit_limit']-s['commit_total']<1.5*GIB:
                emergency='External resource guard: RAM <0.5 GiB or commit headroom <1.5 GiB'
                if process.poll() is None:terminate_owned_tree(process.pid)
                break
        process.wait()
    write_json(session/'supervisor.json',{'exit_code':process.returncode,'emergency':emergency,'ended_utc':now()},exclusive=True)
    print(str(session),flush=True)
    return process.returncode,session

def latest_light(run):
    entries=[]
    for p in (Path(run)/'checkpoints').glob('*/COMMITTED.json'):
        m=read_json(p);entries.append((m['signatures']['timesteps'],m['created_utc'],p.parent))
    if not entries:raise RuntimeError('No committed checkpoint; do not overwrite a failed fresh run')
    return max(entries)[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('create');p.add_argument('--name',required=True)
    for name in ('start','resume'):
        p=sub.add_parser(name);p.add_argument('--campaign');p.add_argument('--run');p.add_argument('--checkpoint')
    p=sub.add_parser('stop');p.add_argument('--campaign');p.add_argument('--run')
    p=sub.add_parser('status');p.add_argument('--campaign',required=True)
    args=parser.parse_args()
    if args.command=='create':
        if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):raise ValueError('Name: letters/digits/_/- only')
        prepare_development();campaign=ROOT/'campaigns'/args.name;campaign.mkdir(parents=True,exist_ok=False);(campaign/'control').mkdir()
        runs=[]
        for rep in REPS:
            for seed in SEEDS:runs.append(str(create_run(campaign/f'{rep}_seed_{seed}',rep,seed,campaign)))
        write_json(campaign/'campaign.json',{'created_utc':now(),'runs':runs,'total_budget':92160000,'authorized_action':'Prepared only; start is explicit'},exclusive=True)
        print(campaign);return 0
    target=getattr(args,'run',None) or getattr(args,'campaign',None)
    if not target:raise ValueError('Specify --campaign or --run')
    if getattr(args,'run',None) and getattr(args,'campaign',None):raise ValueError('Choose one target')
    if args.command=='stop':
        path=contained(target,ROOT);print(request_stop(path/'control'));return 0
    if getattr(args,'run',None):runs=[validate_run(args.run)[0]]
    else:runs=[Path(p) for p in read_json(contained(args.campaign,ROOT)/'campaign.json')['runs']]
    if args.command=='status':
        for run in runs:
            sessions=sorted((run/'sessions').iterdir())
            try:state=read_json(sessions[-1]/'status.json') if sessions else {'state':'NOT_STARTED'}
            except (FileNotFoundError,ValueError):state={'state':'STARTING_OR_STATUS_WRITE_IN_PROGRESS'}
            print(run.name,state.get('state'),state.get('timesteps'))
        return 0
    if args.checkpoint and (args.command!='resume' or len(runs)!=1):raise ValueError('--checkpoint requires resume --run')
    campaign_controls=list({str(read_json(run/'run.json')['campaign'])+'/control' for run in runs})
    command_stop_ack=set(stop_tokens(campaign_controls))
    for run in runs:
        if set(stop_tokens(campaign_controls))-command_stop_ack:
            print('Campaign stopped before launching next model',flush=True);return 20
        sessions=sorted((run/'sessions').iterdir())
        if sessions and args.command=='resume':
            checkpoint=Path(args.checkpoint) if args.checkpoint and len(runs)==1 else latest_light(run)
            if read_json(checkpoint/'COMMITTED.json')['reason']=='complete':continue
        else:checkpoint=None
        code,_=launch(run,checkpoint)
        if code!=0:return code
    return 0

if __name__=='__main__':sys.exit(main())
