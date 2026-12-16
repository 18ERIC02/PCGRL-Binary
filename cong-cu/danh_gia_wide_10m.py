"""Đánh giá bổ sung checkpoint Wide - CNN 10,24 triệu trên các trường hợp đã khóa."""
from pathlib import Path
import argparse, csv, hashlib, json, sys
from types import SimpleNamespace
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "evaluation_40m_20261117_134534"
PROFILE = "wide_cnn2"
STEP = 10_240_000
SEEDS = (42, 1042, 2042)
sys.path.insert(0, str(BASE))
import evaluate as evaluator
from provenance import load_pool, episode_name, require, sha, read_json

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf8")

def make_manifest(output):
    original = read_json(BASE / "manifest.json")
    cases = original["cases"]
    require(len(cases) == len({(r["seed"], r["budget_pct"], r["map_id"]) for r in cases}) == 1320, "case keys")
    require(sha(ROOT / original["pool"]) == original["pool_sha256"], "frozen inputs")
    items = []
    for seed in SEEDS:
        run = ROOT / f"main_training_wide_cnn2/campaigns/wide_cnn2_20m/wide_seed_{seed}"
        cfg = read_json(run / "run.json")["config"]
        paths = list((run / "checkpoints").glob("step_0010240000*"))
        require(len(paths)==1 and (cfg["seed"],cfg["variant"],cfg["policy"])==(seed,"wide_cnn2_fixed_padding","wide_cnn2.WideCnn2Policy"),"checkpoint identity")
        folder = paths[0]
        marker = read_json(folder / "COMMITTED.json")
        require(marker["signatures"]["timesteps"]==STEP and marker["config_hash"]==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(), "commit identity")
        for name, digest in marker["files"].items(): require(sha(folder/name)==digest, str(folder/name))
        require(all(version(k)==v for k,v in marker["fingerprint"]["versions"].items()),"runtime versions")
        items.append(dict(profile=PROFILE, rep="wide", seed=seed, step=STEP, path=folder.relative_to(ROOT).as_posix(),
                          marker_sha=sha(folder/"COMMITTED.json"), model_sha=marker["files"]["model.zip"],
                          runtime_sha=marker["files"]["runtime.pkl"],signatures=marker["signatures"]))
    return dict(experiment="supplementary_evaluation_original_weights", original_manifest_sha256=sha(BASE/"manifest.json"),
                evaluator_sha256=sha(BASE/"evaluate.py"), episode_loop_sha256=sha(Path(evaluator.legacy.__file__)),
                script_sha256=sha(Path(__file__)), pool_sha256=original["pool_sha256"], sampling=original["sampling"],
                cases=cases,models=items,device="cpu",torch_threads=2, historical_rows=18480, new_episodes=1320)

def run_phase(out, manifest, seed, phase):
    from wide_cnn2 import WideCnn2Policy, WideCnn2Network
    from pcgrl_checkpoint import digest
    legacy = evaluator.legacy
    maps, cursors = load_pool()
    item = next(m for m in manifest["models"] if m["seed"]==seed)
    folder = ROOT / item["path"]
    model=legacy.load_model({**item,"path":folder},"cpu")
    # The original campaign target stays at 20.48M even in the intermediate model archive.
    require(type(model.policy) is WideCnn2Policy and type(model.policy.network) is WideCnn2Network
            and model.seed==seed and model._total_timesteps==20_480_000 and model._n_updates==item["signatures"]["epochs"]
            and tuple(model.observation_space.shape)==(1,28,28) and model.action_space.n==392
            and not model.policy.normalize_images and not model.policy.training, "loaded model")
    def signatures():
        return digest(model.policy.state_dict()),digest(model.policy.optimizer.state_dict())
    expected=(item["signatures"]["weights"],item["signatures"]["optimizer"])
    require(signatures()==expected,"original weights and optimizer")
    evaluator.FINAL=STEP  # Only the metadata used by commit()/committed() is parameterized.
    proxy=SimpleNamespace(policy=evaluator.CachedPolicy(model))
    manifest_sha=sha(out/"manifest.json")
    records=out/"episodes"/PROFILE;records.mkdir(parents=True,exist_ok=True)
    cases=[c for c in manifest["cases"] if c["seed"]==seed and ((c["budget_pct"]==20)==(phase=="20"))]
    if phase=="rest":
        for c in (c for c in manifest["cases"] if c["budget_pct"]==20):
            eid=episode_name(PROFILE,STEP,c["seed"],20,c["map_id"])
            require((records/eid/"COMMITTED.json").is_file(),"complete the 120 cases at 20% first")
    with evaluator.environment_for(PROFILE):
        for i,c in enumerate(cases):
            j=c["map_id"];g=c["group"]
            require(legacy.digest_array(maps[g,j])==c["initial_map_sha"],"initial map changed")
            job=dict(profile=PROFILE,episode_id=episode_name(PROFILE,STEP,seed,c["budget_pct"],j))
            if not evaluator.committed(out,job,c,item,manifest_sha):
                row,trace,cdf=evaluator.sampled_episode(PROFILE,proxy,maps[g,j],cursors[g,j],c)
                if i==0 and phase=="20":
                    direct,arr,witness=evaluator.sampled_episode(PROFILE,model,maps[g,j],cursors[g,j],c)
                    require(all(legacy.np.array_equal(v,arr[k]) for k,v in trace.items()) and legacy.np.array_equal(cdf,witness),"cached vs native stochastic trajectory")
                evaluator.commit(out,job,c,item,manifest_sha,row,trace,cdf)
            if i%50==0:print(f"{seed} {phase} {i+1}/{len(cases)}",flush=True)
    require(signatures()==expected,"inference changed model")
    dump(out/f"seed_{seed}_{phase}.json",dict(seed=seed,cases=len(cases),weights_and_adam_unchanged=True,native_comparison=phase=="20"))
    print("COMPLETE",seed,phase,flush=True)

def audit(out,m):
    import numpy as np
    from audit_results import inspect_sampler
    from audit_pcgrl import Checks, audit_episode
    from ported import helper
    evaluator.FINAL=STEP
    cases=m["cases"];maps,cursors=load_pool();checks=Checks();endpoints={};rows=[];expected=set()
    prior=None
    for c in sorted(cases,key=lambda r:(r["seed"],r["map_id"],r["budget_pct"])):
        s,j,b=c["seed"],c["map_id"],c["budget_pct"]
        if prior!=(s,j):previous=last_cdf=None
        prior=(s,j)
        item=next(x for x in m["models"] if x["seed"]==s)
        eid=episode_name(PROFILE,STEP,s,b,j);job=dict(profile=PROFILE,episode_id=eid)
        folder,marker,_=evaluator.committed(out,job,c,item,sha(out/"manifest.json"))
        key=(f"ppo_{STEP}","wide",s,b,j)
        row,previous,trace_hash=audit_episode(folder,key,maps,cursors,{("wide",s,STEP):item["model_sha"]},None,previous,checks,helper,endpoints)
        for k in ("trajectory_seed","action_seed","initial_map_sha","max_changes","max_iterations","budget"):
            checks.equal(row[k],c[k],"pairing",eid)
        cdf=inspect_sampler(folder,row,392,checks,eid)
        if last_cdf is not None:
            n=min(len(cdf[0]),len(last_cdf[0]))
            require(all(np.array_equal(a[:n],b[:n]) for a,b in zip(cdf,last_cdf)),"budget sampling prefix")
        last_cdf=cdf;expected.add(eid)
        reasons="+".join(tag for tag,field in (("goal","goal_reached"),("edit_cap","edit_cap_reached"),("iteration_cap","iteration_cap_reached")) if row[field])
        rows.append(dict(profile=PROFILE,budget_pct=b,episode_key=f"{PROFILE}/{eid}",trace_path=f"{out.name}/episodes/{PROFILE}/{eid}/trace.npz",stop_reasons=reasons,**row))
    require(not checks.issues and len(expected)==1320 and {x.name for x in (out/"episodes"/PROFILE).iterdir()}==expected,str(checks.issues[:5]))
    with (BASE/"episodes_recomputed.csv").open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;old=list(reader)
    def key(r):return (r["profile"],int(r["checkpoint_step"]),int(r["seed"]),int(r["budget_pct"]),int(r["map_id"]))
    require(len({key(r) for r in old+rows})==len(old)+len(rows)==19800,"historical/supplement duplicate")
    with (out/"episodes_recomputed.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
    result={s:{metric:sum(int(r[metric]) for r in rows if r["seed"]==s and r["budget_pct"]==20) for metric in ("success","exact_success")} for s in SEEDS}
    dump(out/"audit.json",dict(status="PASS",checks=dict(checks.counts),original_cases=len(old),new_distinct_cases=len(rows),n_at_20_per_seed=40,
                               results_at_20=result,steps_replayed=sum(r["steps"] for r in rows),manifest_sha256=sha(out/"manifest.json"),
                               csv_sha256=sha(out/"episodes_recomputed.csv")))
    print(result,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","20","rest","audit"));parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--output",type=Path,required=True,help="Thư mục đánh giá riêng")
    a=parser.parse_args();out=a.output.resolve();out.mkdir(exist_ok=True,parents=True);path=out/"manifest.json"
    if a.phase=="prepare":
        m=make_manifest(out)
        if path.exists():require(read_json(path)==m,"manifest mismatch")
        else:dump(path,m)
    else:
        m=read_json(path);require(m==make_manifest(out),"inputs changed")
        evaluator.imports()
        if a.phase=="audit":audit(out,m)
        elif a.seed is None:parser.error("--seed is required")
        else:run_phase(out,m,a.seed,a.phase)

