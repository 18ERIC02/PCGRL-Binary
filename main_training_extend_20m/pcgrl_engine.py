"""Manual SB3 orchestration only: collect_rollouts + unchanged PPO.train at full boundaries."""
import csv
import math
import signal
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from pcgrl_runtime_io import WORK,ROOT,write_json,append_json,now,guard,stop_tokens,Telemetry
from pcgrl_config import BUDGET,ROLLOUT,scheduled_checkpoint,scheduled_review,logical_hash,fingerprint
from pcgrl_checkpoint import save_checkpoint,load_checkpoint,restore_rng,runtime_state,signatures,optimizer_steps,digest,RUNTIME_KEYS

sys.path.insert(0,str(WORK/'reproduction_binary'))
from environment import make_env
from policies import PCGRLCNNPolicy,policy_metadata
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

class EpisodeStream(BaseCallback):
    def __init__(self,session,trainer,stop):super().__init__();self.session=session;self.trainer=trainer;self.stop=stop
    def _on_step(self):
        self.trainer['episode_returns']+=self.locals['rewards']
        self.trainer['episode_lengths']+=1
        for i,done in enumerate(self.locals['dones']):
            if done:
                append_json(self.session/'episodes.jsonl',{'timesteps':self.num_timesteps,'env':i,
                    'reward':float(self.trainer['episode_returns'][i]),'steps':int(self.trainer['episode_lengths'][i]),
                    'info':self.locals['infos'][i] | {'terminal_observation':None}})
                self.trainer['episode_returns'][i]=0;self.trainer['episode_lengths'][i]=0
        # Resource failure preserves last committed checkpoint, never an invalid partial rollout.
        if self.n_calls%32==0:guard()
        return True  # Stop only after collect + PPO.train, never halfway through a rollout.

def run(run_path,run_meta,session,resume=None,validation_limit=None,review_smoke=False):
    cfg=run_meta['config'];session=Path(session);run_path=Path(run_path)
    if validation_limit is not None and (not run_meta['validation'] or not 1<=validation_limit<=4):
        raise RuntimeError('Short validation cap only permitted in marked validation runs, <=4 updates')
    smeta=__import__('json').loads((session/'session.json').read_text(encoding='utf-8'))
    controls=[run_path/'control',Path(run_meta['campaign'])/'control'];ack=set(smeta['acknowledged_stop_tokens'])
    interrupted=[False]
    def handle(*_):interrupted[0]=True
    signal.signal(signal.SIGINT,handle)
    if hasattr(signal,'SIGBREAK'):signal.signal(signal.SIGBREAK,handle)
    def stopped():return interrupted[0] or bool(set(stop_tokens(controls))-ack)
    telemetry=Telemetry(session).start();model=None;vec=None;t0=time.perf_counter()
    try:
        guard();torch.set_num_threads(2)
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no device fallback allowed')
        torch.cuda.reset_peak_memory_stats()
        vec=DummyVecEnv([lambda r=cfg['representation']:make_env(r) for _ in range(50)])
        trainer={'rounds':0,'episode_returns':np.zeros(50,dtype=np.float64),'episode_lengths':np.zeros(50,dtype=np.int64),'reviews_done':[]}
        pending_rng=None
        if resume:
            model,state,manifest=load_checkpoint(run_path,resume,cfg,vec);trainer=state['trainer'];pending_rng=state['rng']
        else:
            model=PPO(PCGRLCNNPolicy,vec,seed=cfg['seed'],device='cuda',verbose=0,**cfg['ppo'],
                policy_kwargs={'representation':cfg['representation'],'cnn_variant':'snapshot',
                    'optimizer_class':torch.optim.Adam,'optimizer_kwargs':{'eps':1e-5,'betas':(.9,.999),'weight_decay':0}})
        validation_round_start=trainer['rounds']
        callback=EpisodeStream(session,trainer,stopped)
        model.set_logger(configure(str(session/'sb3'),['csv']))
        remaining=BUDGET-model.num_timesteps
        _,callback=model._setup_learn(remaining,callback,reset_num_timesteps=not bool(resume),progress_bar=False)
        callback.on_training_start(locals(),globals())
        if pending_rng:restore_rng(pending_rng)
        if model._total_timesteps!=BUDGET:raise RuntimeError('Total budget changed during setup')
        assert model.n_envs==50 and model.n_steps==128 and model.batch_size==1600 and model.n_epochs==4
        assert model.policy.optimizer.param_groups[0]['eps']==1e-5
        if resume:
            actual=signatures(model,runtime_state(model,trainer))
            imported=(Path(resume)/'EXTENSION_ADOPTION.json').exists()
            if imported:
                for key,original_value in manifest['signatures'].items():
                    if key!='model_runtime' and actual[key]!=original_value:
                        raise RuntimeError('Imported boundary changed during setup: '+key)
                if state['model_runtime']['_total_timesteps']!=10240000 or model._total_timesteps!=BUDGET:
                    raise RuntimeError('Intentional budget extension not as expected')
                for key in RUNTIME_KEYS:
                    if key!='_total_timesteps' and digest(getattr(model,key))!=digest(state['model_runtime'][key]):
                        raise RuntimeError('Unexpected model runtime change after setup: '+key)
                print('BASELINE_TO_20M_BOUNDARY_PASS',flush=True)
            elif actual!=manifest['signatures']:
                raise RuntimeError('Resumed extension semantic state differs from committed checkpoint')
        for e in vec.envs:
            core=e.unwrapped
            assert core._max_changes==39 and core._max_iterations==7644
        write_json(session/'initial_state.json',{'pid':__import__('os').getpid(),'resumed':bool(resume),
            'source_checkpoint':str(resume) if resume else None,'signatures':signatures(model,runtime_state(model,trainer)),
            'policy':policy_metadata(model.policy),'config_hash':logical_hash(cfg),'fingerprint':fingerprint()},exclusive=True)
        last_checkpoint=str(resume) if resume else str(save_checkpoint(run_path,model,trainer,cfg,'initial'))
        init_seconds=time.perf_counter()-t0
        metrics_path=session/'updates.csv'
        with metrics_path.open('x',newline='',encoding='utf-8') as stream:
            writer=None
            while model.num_timesteps<BUDGET:
                # Also complete a pending milestone review after resume, before consuming another training sample.
                if scheduled_review(model.num_timesteps) and model.num_timesteps not in trainer['reviews_done'] and not stopped():
                    from pcgrl_development import review
                    done,folder=review(model,run_path,cfg,stopped)
                    append_json(session/'events.jsonl',{'event':'development_review','folder':folder,'complete':done})
                    if done:
                        trainer['reviews_done'].append(model.num_timesteps)
                        last_checkpoint=str(save_checkpoint(run_path,model,trainer,cfg,'development_review_complete'))
                if stopped():break
                if validation_limit is not None and trainer['rounds']-validation_round_start>=validation_limit:break
                guard();torch.cuda.synchronize();start=time.perf_counter()
                if not model.collect_rollouts(vec,callback,model.rollout_buffer,n_rollout_steps=128):
                    raise RuntimeError('Unexpected partial rollout cancellation')
                torch.cuda.synchronize();rollout_seconds=time.perf_counter()-start
                if not all(np.isfinite(getattr(model.rollout_buffer,k)).all() for k in ('observations','actions','rewards','returns','advantages','values','log_probs')):
                    raise FloatingPointError('Nonfinite rollout tensor')
                rollout_hash=digest({k:getattr(model.rollout_buffer,k) for k in ('observations','actions','rewards','episode_starts','returns','advantages','values','log_probs')})
                model._update_current_progress_remaining(model.num_timesteps,BUDGET)
                before=optimizer_steps(model);start=time.perf_counter();model.train();torch.cuda.synchronize()
                update_seconds=time.perf_counter()-start
                if optimizer_steps(model)-before!=16:raise RuntimeError('Expected exactly 16 Adam steps/update')
                for p in model.policy.parameters():
                    if not torch.isfinite(p).all() or (p.grad is not None and not torch.isfinite(p.grad).all()):
                        raise FloatingPointError('Nonfinite parameters/gradient')
                trainer['rounds']+=1
                values={k:float(v) for k,v in model.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v)}
                if not all(math.isfinite(v) for v in values.values()):raise FloatingPointError('Nonfinite PPO metric')
                row={'round':trainer['rounds'],'timesteps':model.num_timesteps,'epochs':model._n_updates,
                    'optimizer_steps':optimizer_steps(model),'rollout_seconds':rollout_seconds,'update_seconds':update_seconds,
                    'training_fps':ROLLOUT/(rollout_seconds+update_seconds),'rollout_sha256':rollout_hash,
                    'cuda_peak_allocated':torch.cuda.max_memory_allocated(),'cuda_peak_reserved':torch.cuda.max_memory_reserved(),**values}
                if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);stream.flush();model.logger.dump(model.num_timesteps)
                write_json(session/'status.json',{'state':'RUNNING','utc':now(),'timesteps':model.num_timesteps,
                    'last_committed_checkpoint':last_checkpoint,'telemetry':telemetry.summary()})
                print(f"update={trainer['rounds']} timesteps={model.num_timesteps} loss={values.get('train/loss')} fps={row['training_fps']:.1f}",flush=True)
                if scheduled_checkpoint(model.num_timesteps):
                    last_checkpoint=str(save_checkpoint(run_path,model,trainer,cfg,'periodic_post_update'))
            # Final milestone review (loop may reach budget just before its next iteration).
            if model.num_timesteps==BUDGET and BUDGET not in trainer['reviews_done'] and not stopped():
                from pcgrl_development import review
                done,folder=review(model,run_path,cfg,stopped)
                if done:trainer['reviews_done'].append(BUDGET)
            if review_smoke:
                from pcgrl_development import review
                before_review=signatures(model,runtime_state(model,trainer))
                complete,folder=review(model,run_path,cfg,lambda:False,smoke=True)
                after_review=signatures(model,runtime_state(model,trainer))
                if before_review!=after_review:raise RuntimeError('Development evaluation contaminated training state')
                write_json(session/'review_isolation.json',{'complete':complete,'state_unchanged':True,'folder':folder},exclusive=True)
        reason='complete' if model.num_timesteps==BUDGET and BUDGET in trainer['reviews_done'] else ('safe_stop' if stopped() else 'validation_limit')
        last_checkpoint=str(save_checkpoint(run_path,model,trainer,cfg,reason))
        result={'state':'COMPLETE' if reason=='complete' else 'STOPPED','reason':reason,'utc':now(),
            'timesteps':model.num_timesteps,'rounds':trainer['rounds'],'optimizer_steps':optimizer_steps(model),
            'checkpoint':last_checkpoint,'init_seconds':init_seconds,'wall_seconds':time.perf_counter()-t0,
            'signatures':signatures(model,runtime_state(model,trainer)),'telemetry':telemetry.summary(),
            'cuda_peak_allocated':torch.cuda.max_memory_allocated(),'cuda_peak_reserved':torch.cuda.max_memory_reserved()}
        write_json(session/'result.json',result,exclusive=True);write_json(session/'status.json',result)
        callback.on_training_end();return 0 if reason=='complete' else 20
    except BaseException as exc:
        write_json(session/'error.json',{'utc':now(),'error':repr(exc),'traceback':traceback.format_exc(),
            'timesteps':getattr(model,'num_timesteps',None),'policy':'No checkpoint of partial/failed update'},exclusive=True)
        write_json(session/'status.json',{'state':'FAILED','error':repr(exc),'utc':now()});traceback.print_exc();return 1
    finally:
        telemetry.close()
        if vec is not None:vec.close()
