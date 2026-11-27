"""Freeze a documented SB3 protocol and a new evaluation input pool; never train.

Uses only the already validated environment/policies. No optimizer is constructed.
Existing files are verified against audit.py's pre-task SHA256 manifest.
"""
from __future__ import annotations
import csv
import hashlib
import json
from collections import deque
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
WORK = REPRO.parent
sys.path.insert(0, str(REPRO))
import numpy as np
from environment import BinaryEnv

PIN = '0385b2e7c20ad6726f9855eb83d033f08c6bac02'
PAPER = 'https://arxiv.org/pdf/2001.09212#page=4'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name, data):
    (HERE/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def write_csv(name, rows):
    with (HERE/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ref(rel, needle=None, label=None):
    path = WORK/rel
    line = 1
    if needle is not None:
        lines = path.read_text(encoding='utf-8-sig').splitlines()
        line = next(i for i, s in enumerate(lines, 1) if needle in s)
    return f'[{label or rel}:{line}]({path.as_posix()}:{line})'


def exact_stats(m):
    """Independent four-neighbour all-sources BFS; evaluation input metadata only."""
    empty = {(int(y), int(x)) for y, x in np.argwhere(m == 0)}
    remaining = set(empty)
    components = 0
    diameter = 0
    for start in sorted(empty):
        distances = {start: 0}
        queue = deque([start])
        while queue:
            y, x = queue.popleft()
            for nxt in ((y-1,x), (y+1,x), (y,x-1), (y,x+1)):
                if nxt in empty and nxt not in distances:
                    distances[nxt] = distances[y,x] + 1
                    queue.append(nxt)
        diameter = max(diameter, max(distances.values()))
        if start in remaining:
            components += 1
            remaining.difference_update(distances)
    return components, diameter


def freeze_eval_pool():
    old_maps = np.load(REPRO/'inputs/initial_maps.npz')['maps']
    development = {hashlib.sha256(m.tobytes()).hexdigest() for m in old_maps}
    used = set(development)
    maps = np.empty((3,40,14,14), dtype=np.uint8)
    cursors = np.empty((3,40,2), dtype=np.int64)
    rows = []
    rejected = []
    for run in range(3):
        env = BinaryEnv('wide')
        cursor_rng = np.random.default_rng(5050000+run*1000)
        seed = 2020000+run*1000
        accepted = attempts = rejects = 0
        while accepted < 40:
            probability = .5 if attempts == 0 else env._prob._prob['empty']
            _, info = env.reset(seed=seed if attempts == 0 else None)
            m = env._rep._map.copy()
            attempts += 1
            digest = hashlib.sha256(m.tobytes()).hexdigest()
            if digest in used:
                rejects += 1
                continue
            used.add(digest)
            maps[run,accepted] = m
            cursors[run,accepted] = cursor_rng.integers(0,14,size=2)
            regions, diameter = exact_stats(m)
            assert regions == info['regions']
            rows.append({'run':run+1, 'map_id':accepted, 'sha256_uint8_C_order':digest,
                         'generator':'BinaryEnv(wide), random_probs=True', 'generator_seed':seed,
                         'reset_attempt_1_based':attempts, 'empty_probability_used':probability,
                         'cursor_x':int(cursors[run,accepted,0]), 'cursor_y':int(cursors[run,accepted,1]),
                         'trajectory_seed':4040000+1000*run+accepted,
                         'action_seed':3030000+1000*run+accepted,
                         'initial_regions':regions, 'initial_path_upstream':info['path-length'],
                         'initial_exact_diameter':diameter})
            accepted += 1
        rejected.append({'run':run+1,'attempts':attempts,'duplicate_rejections':rejects})
        env.close()
    path = HERE/'final_evaluation_inputs.npz'
    np.savez_compressed(path, maps=maps, cursors_xy=cursors)
    write_csv('final_evaluation_manifest.csv', rows)
    result = {'maps_shape':list(maps.shape), 'cursors_shape':list(cursors.shape),
              'distinct_map_hashes':len({r['sha256_uint8_C_order'] for r in rows}),
              'overlap_with_reproduction_development_40':0,
              'duplicate_handling':rejected, 'npz_sha256':sha(path),
              'purpose':'frozen future evaluation inputs only; no policy evaluated',
              'sampling_status':'APPROXIMATION: new seeds, Wide generator stream and explicit deduplication',
              'generator_seeded_once_per_run':True}
    dump('evaluation_pool_audit.json',result)
    return result


def main():
    pool = freeze_eval_pool()
    config = {
        'protocol_id':'binary-pinned-snapshot-sb3-v1', 'date':'2026-11-09',
        'claim':'Controlled SB3 approximation of pinned author snapshot; not exact 2020 paper reproduction',
        'upstream_commit':PIN, 'run_authorized_now':False,
        'training_timesteps_executed_this_task':0, 'optimizer_steps_this_task':0,
        'policy':{'class':'policies.PCGRLCNNPolicy','cnn_variant':'snapshot',
                  'narrow':'Cnn2','turtle':'Cnn2','wide':'FullyConv2',
                  'initialization':'fresh PyTorch orthogonal; no resume from pilot/smoke/author checkpoints',
                  'channels':1,'transport':'CHW float32 0..1','normalize_images':False,
                  'flatten':'NHWC y,x,channel','position':'translated solid-padded crop; no extra channels',
                  'optimizer_class':'torch.optim.Adam','optimizer_kwargs':{'eps':1e-5,'betas':[.9,.999],'weight_decay':0}},
        'environment':{'factory':'environment.make_env', 'width':14,'height':14,
                       'change_percentage':.2,'max_changes':39,'max_iterations':7644,
                       'target_path_increase':20,'random_tile':True,'warp':False,'random_start':True,
                       'random_probs':True,'reward_weights':{'regions':5,'path-length':1},
                       'metric':'unchanged upstream calc_longest_path',
                       'termination':'native goal OR edit cap OR iteration cap; terminated=True; truncated=False',
                       'map_pool_for_training':None,'vec_normalize':False,'reward_normalization':False},
        'ppo':{'implementation':'stable_baselines3.PPO','version':'2.9.2','n_envs':50,
               'n_steps':128,'rollout_size':6400,'batch_size':1600,'n_epochs':4,
               'learning_rate':.00025,'learning_rate_schedule':'constant',
               'gamma':.99,'gae_lambda':.95,'ent_coef':.01,'vf_coef':.5,
               'max_grad_norm':.5,'clip_range':.2,'clip_range_vf':.2,
               'normalize_advantage':True,'target_kl':None,'use_sde':False,
               'loss_status':'APPROXIMATION; standard SB3, not ported PPO2 objective'},
        'future_training_design':{'seeds':[42,1042,2042],'environment_seed':'run_seed + worker_rank (0..49)',
                                   'runs_per_representation':3,'planned_timesteps_per_run':100000000,
                                   'rollouts_per_run':15625,'epochs_counter_per_run':62500,
                                   'optimizer_steps_per_run':250000,'not_executed':True,
                                   'checkpoint_selection':'terminal checkpoint for primary evaluation; no test-based best model'},
        'historical_author_parallelism':{'narrow':[50,50,50],'turtle':[50,50,50],'wide':[100,100,50]},
        'runtime':{'vector_backend':'SubprocVecEnv, Windows spawn, 50 logical workers',
                   'learner_torch_threads':2,'worker_numeric_threads':1,
                   'device':'UNRESOLVED: benchmark target 50-env/batch1600 workload before main training',
                   'target_workload_memory_and_throughput_validated':False,
                   'source_50_worker_feasibility_on_16GB_machine':'UNRESOLVED; do not silently reduce n_envs/batch'},
        'evaluation':{'pool':'protocol_lock/final_evaluation_inputs.npz','maps_per_model':40,
                       'pool_runs':3,'map_pool_sha256':pool['npz_sha256'],
                       'budgets':[i/10 for i in range(11)],
                       'edit_limit':'max(int(p*196),1)','iteration_limit':'edit_limit*196',
                       'policy_sampling':'stochastic categorical, local seeded Generator inverse CDF; deterministic=False',
                       'one_episode_per_model_map_budget':True,'narrow_random_tile':True,'turtle_warp':False,
                       'paired':'same explicit maps/cursors/action seeds/trajectory seeds across reps and budgets within each run',
                       'action_uniforms':'pre-generate max_iterations_at_100pct uniforms per map and reuse prefix across budgets',
                       'trajectory_seeds':'4040000 + 1000*run_index + map_id',
                       'action_seeds':'3030000 + 1000*run_index + map_id',
                       'primary_success':'upstream regions==1 AND final_upstream_path-initial_upstream_path>=20',
                       'bfs_success':'regions==1 AND final_exact_diameter-initial_exact_diameter>=20; supplement only',
                       'aggregation':'mean and population std (ddof=0) of three per-run rates, not pooled binomial interval',
                       'random_agent':'uniform over 3/6/392 native wrapped actions; retain each rep, mean of three reps for paper-style line',
                       'zero_percent':'native min-one-edit semantics retained; exact paper zero endpoint unresolved',
                       'secondary_metrics':['reward_sum','regions','connected','upstream_path_initial_final_delta',
                                            'exact_diameter_initial_final_delta','successful_edit_events',
                                            'episode_steps','Hamming_final_initial/196','unique_edited_coordinates/196',
                                            'termination_flags','map_and_checkpoint_hashes','wall_seconds'],
                       'outputs':'episode CSV; initial/final map arrays and PNG; action trace; per-run aggregate CSV; mean±SD Figure4a-style chart',
                       'statistical_status':'APPROXIMATION for new seed/coupling/sampling details; paper confirms high-level design only'}
    }
    assert config['ppo']['n_envs']*config['ppo']['n_steps']==6400
    assert 6400//config['ppo']['batch_size']==4
    assert 100000000//6400==15625 and 100000000%6400==0
    assert len(set(config['future_training_design']['seeds']))==3
    assert exact_stats(np.array([[0,0],[0,0],[0,1]],dtype=np.uint8))==(1,3)
    dump('locked_protocol.json',config)

    model = 'gym-pcgrl/model.py'
    train = 'gym-pcgrl/train.py'
    utils = 'gym-pcgrl/utils.py'
    wrappers = 'gym-pcgrl/gym_pcgrl/wrappers.py'
    env = 'reproduction_binary/environment.py'
    policy = 'reproduction_binary/policies.py'
    bp = 'reproduction_binary/ported/binary_prob.py'
    core = 'reproduction_binary/ported/pcgrl_env.py'
    sb2 = 'reproduction_binary/source_reference/sb2_ppo2_ppo2.py'
    sb3 = 'reproduction_binary/protocol_lock/sb3_PPO_train.py'
    evidence=[]
    def row(item,status,paper,decision,*citations):
        evidence.append({'item':item,'status':status,'paper_evidence':paper,
                         'locked_decision_or_limit':decision,'code_artifact_evidence':' ; '.join(citations)})
    row('Binary objective','MATCH','p98 Binary: connected empty spaces; path increase20',
        'Keep original goal; implementation metric separately unresolved',ref(bp,'return new_stats["regions"]'))
    row('Training edit percentage','MATCH','p98 method:20%', '20%;39 actual edits,7644 iterations at14x14',ref(core,"self._max_iterations ="))
    row('Exact reward weights and budget rounding','UNRESOLVED','Paper does not specify exact formula/rounding',
        'Source-only: regions5,path1; floor then min1; unchanged',ref(bp,'"regions": 5'),ref(core,"percentage ="))
    row('Narrow random position','MATCH','p98: random each turn in training',
        'Discrete3; random_tile=True; random cursor after each action',ref('reproduction_binary/ported/narrow_rep.py','def update'))
    row('Turtle and Wide action semantics','MATCH','p97 Representations/Fig3:move/edit vs choose coordinate/tile',
        'Turtle6; Wide joint392; precise index order supported by source',ref('reproduction_binary/ported/turtle_rep.py','def update'),ref(wrappers,'np.unravel_index(action'))
    row('Position translation','MATCH','p98 method/Fig3:double map size, cursor at center',
        '28x28 crop; source padding14 solid; no position/heatmap input',ref(wrappers,'padded ='),ref(env,'m=np.pad'))
    row('Dense CNN high-level topology','MATCH','p98:3 convolutions,FC,actor/value FC heads',
        '3conv32/64/64 andFC512; exact widths/strides are source-only',ref(model,'def Cnn2'),ref(policy,'class DenseCNN'))
    row('Cnn1 vs Cnn2/Table1','UNRESOLVED','p98 Table1 N/T15918 thousand each',
        'Choose Cnn2 for snapshot/artifact consistency; exact paper run architecture unknown',ref(model,'def Cnn1'),ref(train,'policy = CustomPolicyBigMap'),ref('reproduction_binary/protocol_lock/author_archives.csv'))
    row('Binary one-hot claim','UNRESOLVED','p98 method:generic one-hot statement',
        'Keep author one-channel0/1; not two-channel one-hot',ref(wrappers,"if 'binary' not in game:"),ref('reproduction_binary/protocol_lock/author_archive_details.json','"shape"'))
    row('Wide spatial body/action/critic topology','MATCH','p98:8conv body directly actor;3 extra critic convolutions',
        'FullyConv2; no dense actor; scalar linear vf remains source implementation',ref(model,'def FullyConv2'),ref(model,'pdparam = pi_latent_vector'),ref(policy,'class WideCNN'))
    row('Wide exact parameter total','UNRESOLVED','p98 Table1:246 thousand',
        'Source+all3author checkpoints247171; do not delete layers/biases to force fit',ref('reproduction_binary/protocol_lock/measured_parameter_counts.json','"representation": "wide"'))
    row('Tensor layout/scaling Gymnasium port','APPROXIMATION','No framework layout/normalization details',
        'HWC->CHWfloat32; no/255; flattenNHWC; numeric graph tests in previous readiness',ref(env,'class BinaryCNNObservation'),ref(policy,'def flatten_nhwc'))
    row('Gymnasium RNG/reset/step','APPROXIMATION','Historical engine/seeds not specified',
        'Generator instead of oldGym RNG; terminated native done,truncatedFalse',ref(env,'def reset'),ref(env,'return self._obs(),float(reward)'))
    row('Path metric correctness','UNRESOLVED','p98 describes longest shortest path',
        'Keep approximate upstream helper in reward; all-sources BFS evaluation only; known2vs3 counterexample',ref('reproduction_binary/ported/helper.py','def calc_longest_path'),ref('reproduction_binary/protocol_lock/finalize_protocol.py','def exact_stats'))
    row('PPO implementation','APPROXIMATION','p98:Stable Baselines PPO; version unspecified',
        'SB3 2.9.2 PPO; SB2 2.9.0 source is reference, not proven exact historical dependency',ref(sb2,'class PPO2'),ref(sb3,'def train'))
    row('Parallel environments/rollout/minibatch','UNRESOLVED','Paper omits counts',
        'Lock50x128/4=1600; authorWide100,100,50 disproves universal archived50 claim',ref(train,'n_cpu = 50'),ref(utils,'SubprocVecEnv(env_lst)'),ref('reproduction_binary/protocol_lock/author_archives.csv'))
    row('Scalar PPO hyperparameters','APPROXIMATION','Paper does not enumerate optimizer hyperparameters',
        'Preserve source/archive scalar values; not evidence of identical training objective',ref(sb2,'def __init__'),ref('reproduction_binary/protocol_lock/author_archive_details.json','"gamma"'))
    row('Value objective','APPROXIMATION','Not specified in paper',
        'SB3 MSE(clippedv) differs from PPO2 .5 max(raw/clipped squared errors)',ref(sb2,'self.vf_loss = .5'),ref(sb3,'value_loss = F.mse_loss'))
    row('Advantage normalization','APPROXIMATION','Not specified in paper',
        'Both minibatch-normalized; population std vs sample std',ref(sb2,'advs.std()'),ref(sb3,'advantages.std()'))
    row('Adam/initialization/runtime numerics','APPROXIMATION','Not specified in paper',
        'PyTorch orthogonal/Adam; same scalar eps is not TF1 numerical equivalence',ref(sb2,'tf.train.AdamOptimizer'),ref(policy,'nn.init.orthogonal_'))
    row('Policy clipping/entropy/GAE implementation','APPROXIMATION','Only PPO named in paper',
        'Same reference algebra/scalars; no cross-engine numeric equivalence',ref(sb2,'self.pg_loss = tf.reduce_mean'),ref(sb3,'policy_loss ='),ref('reproduction_binary/protocol_lock/sb3_RolloutBuffer_returns.py','delta ='))
    row('Three runs and total budget','MATCH','p98:3models,100Mframes each',
        'Planned3runs/rep x100M transitions, NOT executed',ref(train,'steps = 1e8'))
    row('Figure4a sample count/aggregation','MATCH','p99 Results:40/model;120/budget;mean3models,SD',
        'Keep40/run and model-level mean±SD; no pooled-binomial replacement',ref('reproduction_binary/protocol_lock/locked_protocol.json','"maps_per_model"'))
    row('Final evaluation seeds/maps/coupling','APPROXIMATION','Paper does not supply seed/map archive or pairing specification',
        'Freeze new120 explicit maps, shared within run across reps/budgets; do not tune on them',ref('reproduction_binary/protocol_lock/final_evaluation_manifest.csv'),ref('reproduction_binary/protocol_lock/evaluation_pool_audit.json'))
    row('Figure4a zero endpoint and exact sampling','UNRESOLVED','Figure4a spans0..100; no exact evaluator trace',
        'Native nominal0% still1edit; source stochastic inference retained; historical evaluator uses incompatible target/criterion',ref(core,'max(int(percentage'),ref(utils,'def get_action'),ref('reproduction_binary/protocol_lock/history/historical_evaluate_6bfa4d8.py',"'pathlength_const'"))
    row('Historical seeds and archive/run identity','UNRESOLVED','No exact seed/run hash in paper',
        'New seeds42/1042/2042; nine release archives not proven Figure4/Table1 runs',ref('reproduction_binary/protocol_lock/author_archive_details.json'),ref('reproduction_binary/protocol_lock/git_model_archives_history.txt'))
    row('Target runtime throughput/memory','UNRESOLVED','No machine-equivalent workload in paper',
        'Existing measured1env/batch32 only; 50workers/batch1600 unbenchmarked',ref('reproduction_binary/results/benchmark.csv'),ref('reproduction_binary/protocol_lock/locked_protocol.json','"runtime"'))
    write_csv('evidence_classification.csv',evidence)
    dump('evidence_classification.json',evidence)

    counts=json.loads((HERE/'measured_parameter_counts.json').read_text())
    benchmarks=list(csv.DictReader((REPRO/'results/benchmark.csv').open(encoding='utf-8')))
    parameter_table='\n'.join(f"| {r['representation']} / {r['cnn_variant']} | {r['parameters_used_by_ppo']:,} | {r['unused_aux_q_parameters']:,} | {r['parameters_total']:,} | {r['paper_nominal_parameters']:,} | {r['active_minus_paper']:+,} |" for r in counts)
    benchmark_table='\n'.join(f"| {r['representation']}/{r['cnn_variant']} | {r['device']} | {float(r['init_seconds']):.2f} | {float(r['learn_seconds']):.2f} | {float(r['steps_per_second']):.2f} | {float(r['process_peak_working_set_mib']):.1f} | {float(r['cuda_peak_allocated_mib']):.1f} |" for r in benchmarks)
    evidence_table='\n'.join(f"| {r['item']} | **{r['status']}** | {r['paper_evidence']} | {r['locked_decision_or_limit']} | {r['code_artifact_evidence']} |" for r in evidence)
    import re
    report=(HERE/'PROTOCOL_TEMPLATE.md').read_text(encoding='utf-8')
    def replace_reference(match):
        pieces=match.group(1).split('|',1)
        return ref(pieces[0],pieces[1] if len(pieces)>1 else None)
    report=re.sub(r'@@ref:([^@]+)@@',replace_reference,report)
    report=report.replace('@@parameters@@',parameter_table).replace('@@evidence@@',evidence_table).replace('@@benchmarks@@',benchmark_table)
    assert '@@' not in report
    (REPRO/'FINAL_REPRODUCTION_PROTOCOL.md').write_text(report,encoding='utf-8')
    protected=json.loads((HERE/'prior_files_sha256.json').read_text())
    differences=[rel for rel,h in protected.items() if not (WORK/rel).is_file() or sha(WORK/rel)!=h]
    assert not differences,differences
    dump('final_integrity.json',{'status':'PASS','prior_files_checked':len(protected),
                               'modified_prior_files':differences,'new_training_steps':0,
                               'evaluation_policy_episodes_executed':0,
                               'pool_baseline_bfs_checked':120,'evidence_rows':len(evidence),
                               'all_local_citation_needles_resolved':True})
    artifacts={str(p.relative_to(REPRO)):sha(p) for p in sorted(HERE.rglob('*'))
               if p.is_file() and p.name!='protocol_artifacts_sha256.json'}
    artifacts['FINAL_REPRODUCTION_PROTOCOL.md']=sha(REPRO/'FINAL_REPRODUCTION_PROTOCOL.md')
    dump('protocol_artifacts_sha256.json',artifacts)
    print(json.dumps({'status':'PASS','protected_files':len(protected),'evidence_rows':len(evidence),
                      'evaluation_maps':120,'training_steps':0,'report':str(REPRO/'FINAL_REPRODUCTION_PROTOCOL.md')}))


if __name__=='__main__':
    main()
