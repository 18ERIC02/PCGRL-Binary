"""Rerun locked stochastic cases and compare against the archived actions and results."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation_40m_20261117_134534"
sys.path.insert(0, str(EVAL))
import evaluate as evaluator
import provenance as provenance

def verify():
    manifest = provenance.read_json(EVAL / "manifest.json")
    archive = provenance.read_json(EVAL / "bundle_sha256.json")
    provenance.check_sha(EVAL / "manifest.json", archive["manifest.json"])
    provenance.check_sha(EVAL / "episodes_recomputed.csv", archive["episodes_recomputed.csv"])
    if provenance.versions() != manifest["version_info"]:
        raise RuntimeError("Phiên bản Python hoặc thư viện khác giao thức")
    adapted = provenance.read_json(ROOT / "nguon-goc/duong-dan-di-dong.json")
    for name, expected in manifest["evaluation_code_sha256"].items():
        provenance.check_sha(EVAL / name, expected)
    for name, expected in manifest["source_sha256"].items():
        if name in adapted:
            changed = adapted[name]
            if changed["original_sha256"] != expected:
                raise ValueError(f"Nguồn của hồ sơ di động khác manifest: {name}")
            expected = changed["published_sha256"]
        provenance.check_sha(ROOT / name, expected)
    if provenance.cases_for_pool() != manifest["cases"]:
        raise ValueError("Map, con trỏ, ngân sách hoặc seed đã thay đổi")
    return manifest

def run(args):
    manifest = verify()
    if args.kiem_tra_nguon:
        print(f"Khớp {len(manifest['source_sha256'])} tệp nguồn/dữ liệu, hai tệp evaluator và 1.320 trường hợp ghép cặp.")
        return
    evaluator.imports()
    np = evaluator.legacy.np
    maps, cursors = provenance.load_pool()
    cases = {(c["seed"], c["budget_pct"], c["map_id"]): c for c in manifest["cases"]}
    models = {(m["profile"], m["seed"], m["step"]): m for m in manifest["new_models"] + manifest["reference_models"]}
    with (EVAL / "episodes_recomputed.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r["profile"], int(r["checkpoint_step"]), int(r["seed"]), int(r["budget_pct"]), int(r["map_id"])))
    supplement = ROOT / "evaluation_wide_cnn_10240000"
    supplement_manifest = provenance.read_json(supplement / "manifest.json")
    supplement_audit = provenance.read_json(supplement / "audit.json")
    provenance.check_sha(supplement / "manifest.json", supplement_audit["manifest_sha256"])
    provenance.check_sha(supplement / "episodes_recomputed.csv", supplement_audit["csv_sha256"])
    if supplement_manifest["cases"] != manifest["cases"] or supplement_audit["status"] != "PASS":
        raise ValueError("Hồ sơ đánh giá bổ sung không khớp giao thức")
    models.update({(m["profile"],m["seed"],m["step"]):m for m in supplement_manifest["models"]})
    with (supplement / "episodes_recomputed.csv").open(encoding="utf-8-sig", newline="") as f:
        rows.extend(csv.DictReader(f))
    if not args.tat_ca:
        rows = [r for r in rows if (r["profile"], int(r["seed"]), int(r["checkpoint_step"]), int(r["budget_pct"]), int(r["map_id"])) ==
                (args.cau_hinh, args.seed, args.moc, args.ngan_sach, args.ban_do)]
    if not rows:
        raise ValueError("Mốc/cấu hình chưa được đánh giá. Random của Wide dùng khóa wide_fullyconv2.")
    folder = ROOT / "ket-qua-cua-ban" / ("danh-gia-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True)
    previous = None
    with (folder / "doi-chieu.csv").open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("profile","seed","checkpoint_step","budget_pct","map_id","success","exact_success","steps","successful_edits","trace_match"))
        for i,r in enumerate(rows,1):
            profile, seed, step, budget, identity = r["profile"], int(r["seed"]), int(r["checkpoint_step"]), int(r["budget_pct"]), int(r["map_id"])
            key = profile,seed,step
            if key != previous:
                if profile == "wide_cnn2" and step == 10240000:
                    from pcgrl_checkpoint import digest
                    from wide_cnn2 import WideCnn2Policy
                    item = models[key]
                    cp = ROOT / item["path"]
                    for filename, hash_key in (("model.zip", "model_sha"), ("runtime.pkl", "runtime_sha"), ("COMMITTED.json", "marker_sha")):
                        provenance.check_sha(cp / filename, item[hash_key])
                    model = evaluator.legacy.load_model({**item, "path":cp}, "cpu")
                    if not (type(model.policy) is WideCnn2Policy and model.seed == seed and model.num_timesteps == step and
                            digest(model.policy.state_dict()) == item["signatures"]["weights"] and
                            digest(model.policy.optimizer.state_dict()) == item["signatures"]["optimizer"]):
                        raise ValueError("Danh tính checkpoint 10,24 triệu khác manifest")
                else:
                    model = evaluator.checked_model(models[key])[0] if step else None
                policy = SimpleNamespace(policy=evaluator.CachedPolicy(model)) if model is not None else None
                previous = key
            case = cases[seed,budget,identity]
            with evaluator.environment_for(profile):
                result, trace = evaluator.legacy.episode(provenance.PROFILE[profile]["rep"], policy, maps[case["group"],identity],
                    cursors[case["group"],identity],case["budget"],case["trajectory_seed"],case["action_seed"])
            with np.load(ROOT / r["trace_path"],allow_pickle=False) as stored:
                if not all(np.array_equal(stored[n], v) for n,v in trace.items()):
                    raise ValueError(f"Khác trace tại {r['episode_key']}")
            for n, value in result.items():
                if n == "wall_seconds":continue
                if isinstance(value,bool):
                    same = str(value).lower() == r[n].lower()
                elif isinstance(value,(int,float)):
                    same = float(r[n]) == value
                else:
                    same = str(value) == r[n]
                if not same:
                    raise ValueError(f"{r['episode_key']} khác chỉ số {n}: {value} / {r[n]}")
            writer.writerow([profile,seed,step,budget,identity,*[result[n] for n in ("success","exact_success","steps","successful_edits")],True])
            if i%100==0:out.flush(); print(f"{i}/{len(rows)}",flush=True)
    print(f"{len(rows)}/{len(rows)} lượt khớp hành động, reward, map, con trỏ và chỉ số. {folder.relative_to(ROOT)}")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cau-hinh",choices=provenance.PROFILE,default="wide_fullyconv2")
    p.add_argument("--seed",type=int,choices=provenance.SEEDS,default=42)
    p.add_argument("--ban-do",type=int,choices=range(40),default=0)
    p.add_argument("--ngan-sach",type=int,choices=provenance.BUDGETS,default=20)
    p.add_argument("--moc",type=int,choices=(0,10240000,20480000,40960000),default=40960000)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--tat-ca",action="store_true")
    group.add_argument("--kiem-tra-nguon",action="store_true")
    run(p.parse_args())
