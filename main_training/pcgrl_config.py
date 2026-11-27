"""Immutable experiment defaults and source provenance; no algorithm changes."""
import hashlib
import json
import re
import shutil
from pathlib import Path
from pcgrl_runtime_io import ROOT,WORK,sha,read_json,write_json,contained,now

SEEDS=(42,1042,2042)
REPS=('narrow','turtle','wide')
BUDGET=10240000
ROLLOUT=6400
CHECKPOINT_INTERVAL=256000
REVIEW_STEP=1024000

def base_protocol():return read_json(WORK/'reproduction_binary/protocol_lock/locked_protocol.json')
def ppo_kwargs():
    source=base_protocol()['ppo']
    return {k:source[k] for k in ('n_steps','batch_size','n_epochs','learning_rate','gamma','gae_lambda','ent_coef',
        'vf_coef','max_grad_norm','clip_range','clip_range_vf','normalize_advantage','target_kl','use_sde')}
def config(rep,seed):
    if rep not in REPS or seed not in SEEDS:raise ValueError('Unsupported representation or seed')
    return {'schema':1,'representation':rep,'seed':seed,'runtime':'DummyVecEnv','n_envs':50,'device':'cuda',
        'policy':'PCGRLCNNPolicy','variant':'snapshot','budget':BUDGET,'checkpoint_interval':CHECKPOINT_INTERVAL,
        'review_steps':[REVIEW_STEP,BUDGET],'ppo':ppo_kwargs(),
        'base_protocol_sha256':sha(WORK/'reproduction_binary/protocol_lock/locked_protocol.json'),
        'runtime_budget_delta':'Explicit selected Dummy50/CUDA and 10.24M budget; reference protocol remains unchanged'}
def logical_hash(cfg):return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
def fingerprint():
    paths=[WORK/'reproduction_binary/environment.py',WORK/'reproduction_binary/policies.py',
        WORK/'reproduction_binary/protocol_lock/locked_protocol.json']
    paths+=sorted((WORK/'reproduction_binary/ported').glob('*.py'))
    paths+=[ROOT/name for name in ('pcgrl_runtime_io.py','pcgrl_config.py','pcgrl_checkpoint.py','pcgrl_development.py','pcgrl_engine.py','train_run.py')]
    import importlib.metadata,platform
    return {'files':{str(p.relative_to(WORK)):sha(p) for p in paths},
        'python':platform.python_version(),
        'versions':{x:importlib.metadata.version(x) for x in ('torch','numpy','gymnasium','stable-baselines3')}}
def validate_run(path):
    path=contained(path,ROOT)
    cfg=read_json(path/'run.json')
    assert cfg['config']==config(cfg['config']['representation'],cfg['config']['seed'])
    return path,cfg
def create_run(path,rep,seed,campaign,validation=False):
    path=contained(path,ROOT);path.mkdir(parents=True,exist_ok=False)
    for d in ('checkpoints','sessions','control','development_reviews'):(path/d).mkdir()
    write_json(path/'run.json',{'created_utc':now(),'campaign':str(Path(campaign).resolve()),'validation':validation,
        'config':config(rep,seed)},exclusive=True)
    return path
def scheduled_checkpoint(step):return step>0 and step%CHECKPOINT_INTERVAL==0
def scheduled_review(step):return step in (REVIEW_STEP,BUDGET)

def prepare_development():
    source=WORK/'reproduction_binary/inputs/initial_maps.npz';dest=ROOT/'inputs/development_maps.npz'
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():assert sha(dest)==sha(source)
    else:shutil.copyfile(source,dest)
    import numpy as np
    maps=np.load(dest)['maps'];assert maps.shape==(40,14,14)
    manifest={'source':str(source),'sha256':sha(dest),'map_ids':list(range(10)),
        'review_step':REVIEW_STEP,'change_percentage':.2,'final_maps_used':False,
        'schedule':[{'representation':r,'seed':s,'step':REVIEW_STEP,'map_ids':list(range(10))} for r in REPS for s in SEEDS]}
    p=ROOT/'inputs/development_manifest.json'
    if p.exists():assert read_json(p)==manifest
    else:write_json(p,manifest,exclusive=True)
    return dest
