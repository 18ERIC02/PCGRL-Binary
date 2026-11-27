"""Post-update, immutable checkpoints. Trusted local pickle, never third-party input."""
import copy
import hashlib
import json
import pickle
import random
from collections import deque
from pathlib import Path
import numpy as np
import torch
from pcgrl_runtime_io import sha,write_json,read_json,unique,now,contained
from pcgrl_config import fingerprint,logical_hash

def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])
    torch.cuda.set_rng_state_all(s['cuda'])

def digest(value):
    """Value-based digest (not pickle memo/address dependent)."""
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            visit(v.detach().cpu().numpy());return
        if isinstance(v,np.ndarray):
            h.update(b'array');h.update(v.dtype.str.encode());visit(v.shape);h.update(v.tobytes());return
        if isinstance(v,np.generic):visit(v.item());return
        if isinstance(v,np.random.Generator):visit(v.bit_generator.state);return
        if isinstance(v,np.random.RandomState):visit(v.get_state());return
        if isinstance(v,dict):
            h.update(b'dict')
            for k in sorted(v,key=lambda x:(type(x).__name__,str(x))):visit(k);visit(v[k])
            return
        if isinstance(v,(list,tuple,deque)):
            h.update(type(v).__name__.encode());visit(len(v))
            for x in v:visit(x)
            return
        if isinstance(v,(str,int,float,bool,bytes,type(None))):h.update(repr(v).encode());return
        if isinstance(v,np.dtype):visit(v.str);return
        if isinstance(v,type):visit(v.__module__+'.'+v.__qualname__);return
        if hasattr(v,'__dict__'):
            visit(type(v).__module__+'.'+type(v).__qualname__);visit(vars(v));return
        raise TypeError(f'Unsupported digest type {type(v)}')
    visit(value);return h.hexdigest()

def optimizer_steps(model):
    values=[int(s['step'].item()) for s in model.policy.optimizer.state.values() if 'step' in s]
    if values and min(values)!=max(values):raise RuntimeError('Optimizer counters disagree')
    return values[0] if values else 0

RUNTIME_KEYS=('_last_obs','_last_episode_starts','_episode_num','ep_info_buffer','ep_success_buffer',
              '_current_progress_remaining','_total_timesteps')

def runtime_state(model,trainer):
    return {'vec':copy.deepcopy(model.env.__dict__),
            'model_runtime':{k:copy.deepcopy(getattr(model,k)) for k in RUNTIME_KEYS},
            'rng':rng_state(),'trainer':copy.deepcopy(trainer)}

def signatures(model,state):
    return {'weights':digest(model.policy.state_dict()),'optimizer':digest(model.policy.optimizer.state_dict()),
            'rng':digest(state['rng']),'environment':digest(state['vec']),
            'model_runtime':digest(state['model_runtime']),'trainer':digest(state['trainer']),
            'timesteps':model.num_timesteps,'epochs':model._n_updates,'optimizer_steps':optimizer_steps(model)}

def save_checkpoint(run,model,trainer,cfg,reason):
    state=runtime_state(model,trainer)
    folder=Path(run)/'checkpoints'/f'step_{model.num_timesteps:010d}_{unique()}'
    folder.mkdir(exist_ok=False)
    try:
        model.save(folder/'model.zip')
        with (folder/'runtime.pkl').open('xb') as f:
            pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL);f.flush()
            import os
            os.fsync(f.fileno())
        manifest={'schema':1,'created_utc':now(),'reason':reason,'config_hash':logical_hash(cfg),
                  'fingerprint':fingerprint(),'signatures':signatures(model,state),
                  'files':{x:sha(folder/x) for x in ('model.zip','runtime.pkl')}}
        write_json(folder/'COMMITTED.json',manifest,exclusive=True)
    finally:restore_rng(state['rng'])
    return folder

def validate_checkpoint(run,folder,cfg):
    folder=contained(folder,Path(run)/'checkpoints')
    m=read_json(folder/'COMMITTED.json')
    imported=folder/'EXTENSION_ADOPTION.json'
    if imported.exists():
        a=read_json(imported)
        if a.get('schema')!=1 or a.get('run')!=Path(run).name:
            raise RuntimeError('Imported checkpoint adoption invalid')
        if a.get('original_committed_sha256')!=sha(folder/'COMMITTED.json'):
            raise RuntimeError('Imported COMMITTED changed')
        if a.get('original_config_hash')!=m['config_hash'] or a.get('original_fingerprint')!=m['fingerprint']:
            raise RuntimeError('Original fingerprint/config provenance mismatch')
        if a.get('extension_config_hash')!=logical_hash(cfg) or a.get('extension_fingerprint')!=fingerprint():
            raise RuntimeError('Extension fingerprint/config mismatch')
        if a.get('target_budget')!=cfg['budget'] or m['signatures']['timesteps']!=10240000:
            raise RuntimeError('Imported baseline or target invalid')
        if m['reason']!='complete':raise RuntimeError('Imported checkpoint not complete')
    else:
        if m['config_hash']!=logical_hash(cfg):raise RuntimeError('Checkpoint config mismatch')
        if m['fingerprint']!=fingerprint():raise RuntimeError('Source/library fingerprint mismatch; do not silently resume')
    for name,expected in m['files'].items():
        if sha(folder/name)!=expected:raise RuntimeError('Checkpoint checksum mismatch: '+name)
    return folder,m

def latest_checkpoint(run):
    candidates=[]
    for p in (Path(run)/'checkpoints').glob('*/COMMITTED.json'):
        m=read_json(p);candidates.append((m['signatures']['timesteps'],m['created_utc'],p.parent))
    if not candidates:raise FileNotFoundError('No committed checkpoint')
    return max(candidates)[2]

def load_checkpoint(run,folder,cfg,vec):
    from stable_baselines3 import PPO
    folder,m=validate_checkpoint(run,folder,cfg)
    with (folder/'runtime.pkl').open('rb') as f:state=pickle.load(f)
    model=PPO.load(folder/'model.zip',env=vec,device='cuda',force_reset=False)
    vec.close();vec.__dict__.clear();vec.__dict__.update(state['vec'])
    model.observation_space=vec.observation_space;model.action_space=vec.action_space
    model.policy.observation_space=vec.observation_space;model.policy.action_space=vec.action_space
    for k,v in state['model_runtime'].items():setattr(model,k,v)
    if signatures(model,state)!=m['signatures']:
        raise RuntimeError('Baseline model+optimizer+env+runtime semantic signatures mismatch before setup')
    # Setup logger/callback before restoring RNG, by caller. Never reset these restored envs.
    return model,state,m
