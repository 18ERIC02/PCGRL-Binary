"""Read-only checkpoint inference. No learn(), optimizer step, or runtime.pkl load."""
import argparse
from collections import deque, defaultdict
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
REPS = ('narrow', 'turtle', 'wide')
SEEDS = (42, 1042, 2042)
STEPS = (10240000, 20480000)
BUDGETS = tuple(i / 10 for i in range(11))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def digest_array(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def exact_stats(m):
    """4-neighbor graph; max finite component diameter, zero for empty graph."""
    nodes = {(int(y), int(x)) for y, x in zip(*((m == 0).nonzero()))}
    remaining, regions, diameter = set(nodes), 0, 0
    for source in sorted(nodes):
        distance = {source: 0}
        queue = deque([source])
        while queue:
            y, x = queue.popleft()
            for nxt in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if nxt in nodes and nxt not in distance:
                    distance[nxt] = distance[(y,x)] + 1
                    queue.append(nxt)
        diameter = max(diameter, max(distance.values()))
        if source in remaining:
            regions += 1
            remaining.difference_update(distance)
    return regions, diameter


class OutputLock:
    """OS-held lock: released automatically on reboot, no stale PID deletion."""
    def __init__(self, path): self.path = path
    def __enter__(self):
        self.f = open(self.path, 'a+b')
        self.f.seek(0, 2)
        if self.f.tell() == 0:
            self.f.write(b'0'); self.f.flush()
        self.f.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            raise RuntimeError('Another evaluator holds this output directory')
        return self
    def __exit__(self, *args): self.f.close()


def inspect_sources(project):
    source = project / 'reproduction_binary'
    expected = json.loads((HERE / 'source_hashes.json').read_text())
    for rel, wanted in expected.items():
        p = source / rel
        if not p.is_file() or sha(p) != wanted:
            raise RuntimeError(f'Source/pool changed: {p}; do not bypass this check')
    return source, expected


def inventory(project, campaign, source_hashes):
    rows = []
    for rep in REPS:
        for seed in SEEDS:
            run = campaign / f'{rep}_seed_{seed}'
            candidates = []
            for p in (run / 'checkpoints').glob('*/COMMITTED.json'):
                try: m = json.loads(p.read_text(encoding='utf-8-sig'))
                except (ValueError, OSError) as e: raise RuntimeError(f'Invalid marker {p}') from e
                candidates.append((p, m))
            for step in STEPS:
                eligible = [(p, m) for p, m in candidates
                            if m['signatures']['timesteps'] == step and m['reason'] == 'complete']
                if not eligible:
                    raise RuntimeError(f'Missing COMPLETE checkpoint: {run.name} at {step}')
                p, m = max(eligible, key=lambda pm: pm[1]['created_utc'])
                for name in ('model.zip', 'runtime.pkl'):
                    if sha(p.parent / name) != m['files'][name]:
                        raise RuntimeError(f'Checkpoint SHA mismatch: {p.parent / name}')
                fingerprint = {k.replace('\\', '/'): v for k, v in m['fingerprint']['files'].items()}
                for rel, wanted in source_hashes.items():
                    if rel.endswith('.npz'): continue
                    key = 'reproduction_binary/' + rel
                    if fingerprint.get(key) != wanted:
                        raise RuntimeError(f'Checkpoint source fingerprint differs: {run.name}: {key}')
                # Passive inspection, no deserialization here.
                with zipfile.ZipFile(p.parent / 'model.zip') as z:
                    data = json.loads(z.read('data'))
                if data['num_timesteps'] != step:
                    raise RuntimeError('model.zip timestep disagrees with marker')
                if data.get('seed') != seed:
                    raise RuntimeError('Model seed disagrees with run folder')
                rows.append({'rep': rep, 'seed': seed, 'step': step,
                             'path': str(p.parent), 'model_sha': m['files']['model.zip'],
                             'marker_sha': sha(p), 'training_versions': m['fingerprint']['versions']})
    return rows


def imports(source):
    sys.path.insert(0, str(source))
    global np, torch, PPO, make_env, policy_metadata, Image
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from environment import make_env
    from policies import policy_metadata
    from PIL import Image
    torch.set_num_threads(2)


def load_model(item, device):
    model = PPO.load(str(Path(item['path']) / 'model.zip'), device=device)
    if model.num_timesteps != item['step'] or model.policy.representation != item['rep']:
        raise RuntimeError('Loaded model identity mismatch')
    model.policy.set_training_mode(False)
    model.policy.requires_grad_(False)
    return model


def weights_sha(model):
    h = hashlib.sha256()
    for name, value in sorted(model.policy.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def episode(rep, model, initial, cursor, budget, trajectory_seed, action_seed):
    start = time.perf_counter()
    env = make_env(rep, change_percentage=budget)
    try:
        options = {'initial_map': initial}
        if rep != 'wide': options['cursor'] = cursor
        obs, first = env.reset(seed=int(trajectory_seed), options=options)
        if not np.array_equal(env.unwrapped._rep._map, initial): raise RuntimeError('Reset map mismatch')
        cap = max(int(budget * 196), 1)
        if first['max_changes'] != cap or first['max_iterations'] != cap * 196:
            raise RuntimeError('Budget semantics changed')
        initial_regions, initial_exact = exact_stats(initial)
        if initial_regions != first['regions']: raise RuntimeError('Initial component oracle mismatch')
        uniforms = np.random.default_rng(int(action_seed)).random(196 * 196)
        actions, rewards, cursors = [], [], []
        changed = np.zeros((14,14), dtype=bool)
        previous = initial.copy()
        for i in range(cap * 196):
            core = env.unwrapped
            cursors.append([int(core._rep._x), int(core._rep._y)] if rep != 'wide' else [-1,-1])
            if model is None:
                action = min(int(uniforms[i] * env.action_space.n), env.action_space.n - 1)
            else:
                with torch.inference_mode():
                    tensor, _ = model.policy.obs_to_tensor(obs)
                    probs = model.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy().astype(np.float64)
                if not np.isfinite(probs).all() or np.any(probs < 0) or probs.sum() <= 0:
                    raise RuntimeError('Invalid policy probabilities')
                probs /= probs.sum()
                cdf = np.cumsum(probs); cdf[-1] = 1.0
                action = min(int(np.searchsorted(cdf, uniforms[i], side='right')), len(probs)-1)
            obs, reward, terminated, truncated, info = env.step(action)
            actions.append(action); rewards.append(reward)
            current = core._rep._map
            changed |= current != previous
            previous = current.copy()
            if terminated or truncated: break
        else: raise RuntimeError('Environment failed to stop at native iteration cap')
        final = previous
        regions, diameter = exact_stats(final)
        if regions != info['regions']: raise RuntimeError('Final component oracle mismatch')
        delta = int(info['path-length'] - first['path-length'])
        goal = regions == 1 and delta >= 20
        if goal != bool(info['goal_reached']): raise RuntimeError('Goal flag mismatch')
        row = dict(budget=budget, trajectory_seed=int(trajectory_seed), action_seed=int(action_seed),
                   initial_regions=initial_regions, final_regions=regions, connected=int(regions == 1),
                   initial_path=int(first['path-length']), final_path=int(info['path-length']), path_delta=delta,
                   initial_exact=initial_exact, final_exact=diameter, exact_delta=diameter-initial_exact,
                   success=int(goal), exact_success=int(regions == 1 and diameter-initial_exact >= 20),
                   reward_sum=float(sum(rewards)), successful_edits=int(info['changes']), steps=len(actions),
                   hamming_fraction=float(np.mean(initial != final)), unique_edited_fraction=float(changed.mean()),
                   goal_reached=bool(info['goal_reached']), edit_cap_reached=bool(info['change_budget_reached']),
                   iteration_cap_reached=bool(info['iteration_budget_reached']), terminated=bool(terminated),
                   truncated=bool(truncated), max_changes=cap, max_iterations=cap*196,
                   initial_map_sha=digest_array(initial), final_map_sha=digest_array(final),
                   wall_seconds=time.perf_counter()-start)
        arrays = dict(initial=initial, final=final, actions=np.asarray(actions,dtype=np.int16),
                      rewards=np.asarray(rewards,dtype=np.float64), cursors_xy=np.asarray(cursors,dtype=np.int16))
        return row, arrays
    finally: env.close()


def write_csv(path, rows):
    if not rows: return
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def summarize(out):
    rows = []
    for p in sorted((out/'episodes').glob('*/result.json')):
        if p.parent.name.startswith('pending_'): continue
        row = json.loads(p.read_text())
        if row.pop('artifact_sha') != sha(p.parent/'trace.npz'): raise RuntimeError(f'Corrupt result: {p}')
        rows.append(row)
    write_csv(out/'episodes.csv', rows)
    groups = defaultdict(list)
    for row in rows: groups[(row['agent'],row['rep'],row['seed'],row['budget'])].append(row)
    per_run = []
    for key, rr in sorted(groups.items()):
        if len(rr) != 40: continue
        agent, rep, seed, budget = key
        per_run.append(dict(agent=agent, rep=rep, seed=seed, budget=budget, n=40,
                            success_rate=float(np.mean([r['success'] for r in rr])),
                            exact_success_rate=float(np.mean([r['exact_success'] for r in rr])),
                            mean_path_delta=float(np.mean([r['path_delta'] for r in rr])),
                            mean_seconds=float(np.mean([r['wall_seconds'] for r in rr]))))
    write_csv(out/'per_run.csv', per_run)
    groups = defaultdict(list)
    for row in per_run: groups[(row['agent'],row['rep'],row['budget'])].append(row)
    means=[]
    for (agent,rep,budget), rr in sorted(groups.items()):
        if len(rr)!=3: continue
        values=[r['success_rate'] for r in rr]
        means.append(dict(agent=agent,rep=rep,budget=budget,n_seeds=3,
                          mean=float(np.mean(values)),sd_ddof0=float(np.std(values,ddof=0))))
    write_csv(out/'mean_sd.csv', means)
    paired=[]
    lookup={(r['agent'],r['rep'],r['seed'],r['budget']):r for r in per_run}
    for rep in REPS:
        for seed in SEEDS:
            for b in BUDGETS:
                a=lookup.get(('ppo_10240000',rep,seed,b)); z=lookup.get(('ppo_20480000',rep,seed,b))
                if a and z: paired.append(dict(rep=rep,seed=seed,budget=b,
                    success_10m=a['success_rate'],success_20m=z['success_rate'],
                    delta_percentage_points=100*(z['success_rate']-a['success_rate'])))
    write_csv(out/'paired_10m_20m.csv', paired)
    if means:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,rep in zip(axes,REPS):
            for agent in ('random','ppo_10240000','ppo_20480000'):
                rr=sorted([r for r in means if r['rep']==rep and r['agent']==agent],key=lambda r:r['budget'])
                if not rr: continue
                x=np.array([r['budget'] for r in rr]); y=np.array([r['mean'] for r in rr]); s=np.array([r['sd_ddof0'] for r in rr])
                ax.plot(x,y,label=agent);ax.fill_between(x,np.maximum(0,y-s),np.minimum(1,y+s),alpha=.15)
            ax.set(title=rep,xlabel='Edit budget fraction',ylim=(0,1))
            if ax.lines: ax.legend(fontsize=7)
        axes[0].set_ylabel('Success rate (upstream metric)')
        fig.tight_layout();fig.savefig(out/'success_curves.png',dpi=180);plt.close(fig)
    expected=27*40*11
    write_json(out/'evaluation_status.json',dict(completed=len(rows),expected=expected,
               complete=len(rows)==expected,scope='18 PPO checkpoints + 9 random rep/seed groups'))
    print(f'SUMMARY: {len(rows)}/{expected} episodes',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['preflight','smoke','evaluate','summarize'])
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--campaign',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args();project=args.project.resolve()
    campaign=(args.campaign or project/'main_training_extend_20m/campaigns/binary_20m_continuation').resolve()
    out=(args.out or project/'evaluation_10m_20m_v1').resolve()
    if out==project or out.is_relative_to(campaign) or out.is_relative_to(project/'reproduction_binary'):
        raise RuntimeError('Output must be separate from source/checkpoints')
    source, hashes=inspect_sources(project)
    out.mkdir(parents=True,exist_ok=True)
    with OutputLock(out/'evaluator.lock'):
        if args.command=='summarize':
            imports(source);summarize(out);return
        items=inventory(project,campaign,hashes)
        if args.command=='preflight':
            write_json(out/'preflight.json',dict(status='PASS',checkpoints=items,source_hashes=hashes,
                       note='Byte verification only; no model loaded'))
            print('PREFLIGHT PASS: 18 checkpoints, both files hashed; source/pool hashes match.');return
        imports(source)
        if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        versions={k:importlib.metadata.version(k) for k in ('torch','numpy','gymnasium','stable-baselines3')}
        mismatches=[(k,versions[k],v) for item in items for k,v in item['training_versions'].items()
                    if k in versions and versions[k]!=v]
        if mismatches:raise RuntimeError(f'Use original training venv; version differences: {sorted(set(mismatches))}')
        manifest=dict(schema=1,script_sha=sha(__file__),source_hashes=hashes,checkpoints=items,
                      device=args.device,versions=versions,python=platform.python_version(),
                      seeds=SEEDS,budgets=BUDGETS,maps_per_run=40,
                      sampling='local PCG64 inverse CDF; same uniform prefix per run/map',
                      exact_metric='max finite component diameter; disconnected graph is not valid')
        # Compare JSON-normalized forms, including immutable checkpoint identity.
        manifest=json.loads(json.dumps(manifest))
        if args.command=='smoke':
            results=[]
            for item in items:
                model=load_model(item,args.device);before=weights_sha(model)
                # Synthetic probe inputs ONLY, never the final evaluation pool.
                initial=np.random.default_rng(991130).integers(0,2,(14,14),dtype=np.uint8)
                a,aa=episode(item['rep'],model,initial,np.array([7,7]),0.0,991131,991132)
                b,bb=episode(item['rep'],model,initial,np.array([7,7]),0.0,991131,991132)
                for key in aa:
                    if not np.array_equal(aa[key],bb[key]):raise RuntimeError(f'Repeatability failure: {key}')
                if {k:v for k,v in a.items() if k!='wall_seconds'}!={k:v for k,v in b.items() if k!='wall_seconds'}:
                    raise RuntimeError('Repeatability metrics mismatch')
                c,cc=episode(item['rep'],model,initial,np.array([7,7]),0.2,991131,991132)
                if before!=weights_sha(model):raise RuntimeError('Inference modified weights')
                results.append(dict(rep=item['rep'],seed=item['seed'],step=item['step'],
                       policy=policy_metadata(model.policy),probe_steps=c['steps'],probe_seconds=c['wall_seconds'],
                       repeatability='PASS',weights_unchanged=True))
                print(f"SMOKE PASS {item['rep']} seed={item['seed']} step={item['step']}",flush=True)
                del model
            write_json(out/'smoke.json',dict(status='PASS',manifest=manifest,results=results))
            return
        smoke=json.loads((out/'smoke.json').read_text())
        if smoke['status']!='PASS' or smoke['manifest']!=manifest:
            raise RuntimeError('Run smoke first with identical inputs/device/script')
        mp=out/'manifest.json'
        if mp.exists():
            if json.loads(mp.read_text())!=manifest:raise RuntimeError('Existing output has different protocol; use new output')
        else:write_json(mp,manifest)
        pool=np.load(source/'protocol_lock/final_evaluation_inputs.npz',allow_pickle=False)
        maps,cursors=pool['maps'],pool['cursors_xy']
        if maps.shape!=(3,40,14,14) or cursors.shape!=(3,40,2) or not np.isin(maps,[0,1]).all():
            raise RuntimeError('Invalid pool')
        (out/'episodes').mkdir(exist_ok=True)
        jobs=[(f"ppo_{it['step']}",it) for it in items]
        jobs += [('random',dict(rep=r,seed=s,step=0,model_sha='none')) for r in REPS for s in SEEDS]
        try:
            for agent,item in jobs:
                rep,seed=item['rep'],item['seed'];run_index=SEEDS.index(seed)
                model=None if agent=='random' else load_model(item,args.device)
                before=None if model is None else weights_sha(model)
                for budget in BUDGETS:
                    for map_id in range(40):
                        eid=f'{agent}_{rep}_{seed}_b{round(budget*100):03d}_m{map_id:02d}'
                        dest=out/'episodes'/eid
                        if (dest/'result.json').exists():
                            old=json.loads((dest/'result.json').read_text())
                            if old['artifact_sha']!=sha(dest/'trace.npz'):raise RuntimeError(f'Corrupt completed episode {eid}')
                            continue
                        tmp=out/'episodes'/('pending_'+eid)
                        if tmp.exists():shutil.rmtree(tmp)  # Only this evaluator's incomplete output.
                        tmp.mkdir()
                        row,arrays=episode(rep,model,maps[run_index,map_id],cursors[run_index,map_id],budget,
                                           4040000+1000*run_index+map_id,3030000+1000*run_index+map_id)
                        row.update(agent=agent,rep=rep,seed=seed,map_id=map_id,checkpoint_step=item['step'],
                                   checkpoint_sha=item['model_sha'],episode_id=eid)
                        np.savez_compressed(tmp/'trace.npz',**arrays)
                        pair=np.concatenate([arrays['initial'],np.ones((14,1),dtype=np.uint8),arrays['final']],axis=1)
                        Image.fromarray(((1-pair)*255).astype(np.uint8)).resize((464,224),resample=Image.Resampling.NEAREST).save(tmp/'before_after.png')
                        row['artifact_sha']=sha(tmp/'trace.npz');write_json(tmp/'result.json',row)
                        os.replace(tmp,dest)
                        print(f"DONE {eid} success={row['success']} steps={row['steps']} seconds={row['wall_seconds']:.2f}",flush=True)
                    summarize(out)
                if model is not None and weights_sha(model)!=before:raise RuntimeError('Inference modified weights')
                del model
        finally:summarize(out)


if __name__=='__main__':
    try: main()
    except KeyboardInterrupt:
        print('Stopped. Completed episodes retained; rerun identical evaluate command.',flush=True)
        sys.exit(130)
