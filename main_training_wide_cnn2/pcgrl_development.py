"""Development-only review. No final evaluation pool access; no training metric changes."""
import csv
from collections import deque
from pathlib import Path
import time
import numpy as np
import torch
from pcgrl_checkpoint import rng_state,restore_rng
from pcgrl_runtime_io import WORK,write_json,unique,now,sha

def exact_diameter(m):
    cells=[tuple(x) for x in np.argwhere(m==0)];diameter=0
    for start in cells:
        distances={start:0};q=deque([start])
        while q:
            y,x=q.popleft()
            for p in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                a,b=p
                if 0<=a<14 and 0<=b<14 and m[a,b]==0 and p not in distances:
                    distances[p]=distances[(y,x)]+1;q.append(p)
        diameter=max(diameter,max(distances.values()))
    return diameter

def review(model,run,cfg,stop_requested,smoke=False):
    from wide_cnn2 import make_wide_cnn2_env
    from PIL import Image
    saved=rng_state();mode=model.policy.training
    folder=Path(run)/'development_reviews'/f'step_{model.num_timesteps:010d}_{unique()}'
    development_input=WORK/'reproduction_binary/inputs/initial_maps.npz'
    folder.mkdir(exist_ok=False)
    with np.load(development_input,allow_pickle=False) as archive:
        maps=archive['maps']
    rows=[];initials=[];finals=[];complete=True
    model.policy.set_training_mode(False)
    try:
        env=make_wide_cnn2_env()
        for i in range(2 if smoke else 10):
            if stop_requested():complete=False;break
            seed=6070000+cfg['seed']*100+i
            obs,info=env.reset(seed=seed,options={'initial_map':maps[i],**({} if cfg['representation']=='wide' else {'cursor':[7,7]})})
            initial=env.unwrapped._rep._map.copy();p0=int(env.unwrapped._rep_stats['path-length']);b0=exact_diameter(initial)
            local=np.random.default_rng(seed+10000000);reward=0;steps=0;t=time.perf_counter();counts=np.zeros(env.action_space.n,dtype=int)
            while True:
                if steps%64==0 and stop_requested():complete=False;break
                with torch.no_grad():
                    tensor,_=model.policy.obs_to_tensor(obs)
                    probabilities=model.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy()
                action=min(int(np.searchsorted(np.cumsum(probabilities,dtype=np.float64),local.random())),env.action_space.n-1)
                counts[action]+=1;obs,r,term,trunc,info=env.step(action);reward+=r;steps+=1
                if term or trunc:break
            if not complete:break
            final=env.unwrapped._rep._map.copy();p1=int(env.unwrapped._rep_stats['path-length']);b1=exact_diameter(final)
            regions=int(env.unwrapped._rep_stats['regions'])
            row={'map_id':i,'seed':seed,'timesteps':model.num_timesteps,'reward':reward,'regions':regions,
                 'upstream_path_delta':p1-p0,'exact_diameter_delta':b1-b0,'upstream_goal':regions==1 and p1-p0>=20,
                 'bfs_goal':regions==1 and b1-b0>=20,'changes':info['changes'],'episode_steps':steps,
                 'hamming_fraction':float(np.mean(final!=initial)),'wall_seconds':time.perf_counter()-t}
            rows.append(row);initials.append(initial);finals.append(final)
            write_json(folder/f'actions_{i:02d}.json',counts.tolist(),exclusive=True)
            for label,m in [('initial',initial),('final',final)]:
                Image.fromarray(np.repeat(np.repeat((1-m)*255,12,axis=0),12,axis=1).astype(np.uint8)).save(folder/f'{i:02d}_{label}.png')
        if rows:
            with (folder/'episodes.csv').open('x',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        np.savez_compressed(folder/'maps.npz',initial=np.asarray(initials),final=np.asarray(finals))
        write_json(folder/'review.json',{'complete':complete,'smoke_only':smoke,'maps_completed':len(rows),
            'development_pool_sha256':sha(development_input),'final_pool_used':False,
            'created_utc':now(),'timesteps':model.num_timesteps},exclusive=True)
    finally:
        if 'env' in locals():env.close()
        model.policy.set_training_mode(mode);restore_rng(saved)
    return complete,str(folder)
