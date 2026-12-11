"""Gated post-A controller. Preview and review are offline; run dispatches to lab workers."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
import subprocess
import tempfile

from filelock import FileLock
import numpy as np
import torch
import yaml

from collect_results import atomic_bytes, json_bytes, require
from data_pipeline import FEATURES, file_sha256
from dataset_smoke import verify_files
from hpo import LEARNED, digest, job_key, load_config
from model_registry import build, load_forecast
from post_forecast import BASELINES, PAIR, PhaseData, day5, local_ids, measure, train_variant, variant_job, variants
from post_probe import paired_probe
from post_policy import run_policy
from post_review import CONFIG_HASH, SOURCE, read_phase, review
from post_report import publish

ROOT = Path(__file__).resolve().parent


def validate_plan(plan):
    from post_controller import validate_execution
    validate_execution(plan)
    require((plan["phase_a_sha"], plan["phase_a_config"]) == (SOURCE,CONFIG_HASH), "Wrong source plan")
    b,c,h = (plan[k] for k in ("phase_b","phase_c","hpo_review"))
    def subset(items, allowed):
        return bool(items) and len(set(items)) == len(items) and set(items) <= set(allowed)
    seeds = load_config()["stages"]["A4"]["seeds"]
    require(subset(b["models"],LEARNED) and subset(b["seeds"],seeds) and subset(c["seeds"],seeds),
            "Unknown model or seed")
    require(subset(c["experts"], (*BASELINES,*LEARNED)) and len(c["experts"])>=2, "Invalid Phase C experts")
    require(subset(b["histories"],range(1,289)) and all(isinstance(x,int) for x in b["histories"]),
            "Invalid history ablation")
    require(all(t in ([PAIR[0]], [PAIR[1]], PAIR) for t in b["targets"])
            and len({tuple(t) for t in b["targets"]}) == len(b["targets"]), "Invalid forecast targets")
    sets = b["input_sets"]
    require(all(subset(names,FEATURES) and names != PAIR for names in sets)
            and len({tuple(s) for s in sets}) == len(sets), "Invalid feature ablation")
    require(b["pooled_reference"] in ("alibaba","borg") and plan["device"] in ("cpu","cuda")
            and min(plan["inference_batch"],c["rounds"],c["threads"])>0, "Invalid execution settings")
    require(min(h["train_windows"],h["validation_windows"],h["epochs"],h["patience"],h["tree_patience"])>0
            and len(set(h["boosting_rounds"]))>=2 and min(h["boosting_rounds"])>0, "Invalid proposed budget")
    require(isinstance(h["run_paired_probe"],bool), "Budget probe must be enabled explicitly")
    # Reject incompatible architectural settings before expensive work.
    from hpo import candidates
    cfg = load_config()
    for name in b["models"]:
        if name == "patchtst":
            require(min(b["histories"])>=max(v["patch"] for v in candidates(cfg,name).values()), "Patch exceeds history")



def unit(root, spec, fn):
    dest = root / "units" / digest(spec)
    if dest.exists():
        receipt = json.loads((dest/"receipt.json").read_bytes())
        require(receipt["spec"]==spec and "result.json" in receipt["files"]
                and all(file_sha256(dest/k)==v for k,v in receipt["files"].items()), "Damaged follow-up unit")
    else:
        dest.parent.mkdir(parents=True,exist_ok=True)
        # Interrupted staging directories are outside the verified units and backup tree.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp)/"unit"
            work.mkdir()
            result = fn(work)
            atomic_bytes(work/"result.json",json_bytes(result))
            files = {f.name:file_sha256(f) for f in work.iterdir() if f.is_file()}
            atomic_bytes(work/"receipt.json",json_bytes(dict(spec=spec, files=files)))
            work.rename(dest)
    return json.loads((dest/"result.json").read_bytes())


def execute(phase_root, root, reports, plan, caches):
    batch, device = plan["inference_batch"], plan["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Confirmed plan requires CUDA")
    a4 = {(r["job"]["dataset"],r["job"]["model"],r["job"]["seed"]):r for r in reports if r["job"]["stage"]=="A4"}
    datasets = {ds:PhaseData(cache) for ds,cache in caches.items()}
    forecasts, policies = [], []
    def weight(r):
        return phase_root/"jobs"/job_key(r["job"])/"forecast.pt"

    def evaluate(net, view, ds, study, j, dev, scope=None, source=None, cost=None):
        return dict(study=study,dataset=ds,source=source or ds,server=scope,model=j["model"],
                    seed=j.get("seed"),history=j["history"],inputs=j["inputs"],targets=j["targets"],
                    days=view.days, **measure(net,view,dev,batch), **(cost or dict(training_seconds=None,training_peak_gpu_bytes=None)))

    for ds,data in datasets.items():
        base = dict(history=24,horizon=6,inputs=PAIR,targets=PAIR)
        indexed = np.load(caches[ds]/"samples_val.npy", mmap_mode="r", allow_pickle=False)
        require(np.array_equal(day5(data,base).starts,indexed), "Day 5 cohort differs from the verified v1.6 index")
        del indexed
        for stage in ("A1","A2","A3","A4"):
            rows = [r for r in reports if r["job"]["dataset"]==ds and r["job"]["stage"]==stage]
            j = rows[0]["job"]
            def baselines(work):
                if stage=="A4":
                    view = day5(data,base)
                else:
                    view = data.view([3],24,6,PAIR,PAIR,j["val_cap"],j["sample_seed"])
                    require(all(view.audit==r["audit"]["validation"] for r in rows), "Baseline cohort differs")
                return [evaluate(build(dict(base,model=m)),view,ds,stage,dict(base,model=m),"cpu",
                                 cost=dict(training_seconds=0.,training_peak_gpu_bytes=None)) for m in BASELINES]
            forecasts.extend(unit(root,dict(kind="baseline",stage=stage,dataset=ds),baselines))
    for (ds,name,seed),r in sorted(a4.items()):
        j = r["job"]
        dev = "cpu" if name=="lightgbm" else device
        def fixed(work):
            return evaluate(load_forecast(weight(r),dev),day5(datasets[ds],j),ds,"A4",j,dev)
        forecasts.append(unit(root,dict(kind="A4",source=r["forecast_sha256"]),fixed))

    common = max(24,*plan["phase_b"]["histories"])
    for ds in datasets:
        selection = plan["phase_b"]["local_servers"]
        servers = local_ids(caches[ds],selection[ds] if isinstance(selection,dict) else selection)
        for name in plan["phase_b"]["models"]:
            dev = "cpu" if name=="lightgbm" else device
            for seed in plan["phase_b"]["seeds"]:
                anchor = a4[ds,name,seed]
                for v in variants(plan,ds,servers):
                    if v["study"] == "input_features":
                        if name in ("dlinear","nlinear","patchtst"):
                            continue  # These implementations consume only the target channels.
                        if name in ("tsmixer","itransformer") and not set(PAIR) <= set(v["inputs"]):
                            continue  # Their prediction tokens correspond to named input variables.
                    j = variant_job(anchor["job"],v)
                    # A short history may be smaller than the selected decomposition kernel.
                    # Use the largest supported odd width and record this adaptation in the job.
                    if name=="dlinear" and j["params"]["kernel"]>j["history"]:
                        j["params"] = dict(j["params"],kernel=2*((j["history"]-1)//2)+1)
                    if v["study"] != "global":
                        j.update(stage="B",study=v["study"],source_domains=v["sources"],training_server=v["server"],
                                 anchor_sha256=anchor["forecast_sha256"])
                    def variant(work):
                        study,server = v["study"],v["server"]
                        if study=="global":
                            net,cost = load_forecast(weight(anchor),dev),None
                            tests = [(ds,None,"global"),(next(k for k in datasets if k!=ds),None,"cross_domain")]
                            tests += [(ds,s,"global_on_local") for s in servers]
                        else:
                            sources = [datasets[k] if server is None else PhaseData(caches[k],server) for k in v["sources"]]
                            net,cost = train_variant(j,sources,torch.device(dev),work)
                            tests = [(k,server,study) for k in v["sources"]]
                            for f in work.glob("*.x"):
                                f.unlink()
                            for f in work.glob("*.y"):
                                f.unlink()
                        results = []
                        for target,scope,label in tests:
                            domain = datasets[target] if scope is None else PhaseData(caches[target],scope)
                            results.append(evaluate(net,day5(domain,j,common),target,label,j,dev,
                                                    scope,"+".join(v["sources"]),cost))
                        return results
                    spec = dict(kind="B",variant=v,anchor=anchor["forecast_sha256"],job=j)
                    forecasts.extend(unit(root,spec,variant))
        for seed in plan["phase_c"]["seeds"]:
            c = plan["phase_c"]
            selected = {m:a4[ds,m,seed] for m in c["experts"] if m not in BASELINES}
            spec = dict(kind="C",dataset=ds,seed=seed, experts={m:r["forecast_sha256"] for m,r in selected.items()})
            def policy(work):
                return dict(dataset=ds, seed=seed, **run_policy(caches[ds],{m:weight(r) for m,r in selected.items()},
                            c, device, batch, work))
            policies.append(unit(root,spec,policy))
    return forecasts, policies


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan","dry-run","review","run","resume","local"])
    p.add_argument("--phase-a",type=Path)
    p.add_argument("--plan",type=Path,default=ROOT/"post_plan.yaml")
    p.add_argument("--approved-plan")
    p.add_argument("--dataset-root",type=Path,help="Optional local copy of the pinned ClearML dataset")
    p.add_argument("--graph",action="store_true",help="Include every node and dependency in the offline dry-run")
    args = p.parse_args(argv)
    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    def git(*args):
        return subprocess.check_output(["git","-C",str(ROOT),*args], text=True).strip()
    revision = git("rev-parse","HEAD")
    identity = dict(revision=revision,plan=plan)
    token = digest(identity)
    if args.action=="plan":
        print(json.dumps(dict(**identity,approval_digest=token),indent=2))
        return
    from post_dag import build_graph, inventory, source_bindings
    if args.action=="dry-run":
        probes = []
        if args.phase_a and plan["hpo_review"]["run_paired_probe"]:
            evidence = read_phase(args.phase_a,False)
            findings = review(evidence,plan["hpo_review"])
            probes = source_bindings(evidence,findings,plan)[2].values()
        graph = build_graph(plan,probes=probes)
        result = dict(**inventory(graph),queue=plan["execution"]["queue"],parallelism=plan["execution"]["parallelism"],
                      plan_digest=token,source_sha=SOURCE,
                      dynamic_scopes="all expands on worker training catalog; enabled probes expand on flagged A3 evidence")
        if args.graph:
            result["nodes"]=graph
        print(json.dumps(result,indent=2))
        return
    root = ROOT/"post_results"/token
    approval = root/"approval.json"
    if args.action=="resume":
        require(approval.is_file(),"No saved post-A approval")
        saved = json.loads(approval.read_bytes())
        require(saved["token"]==token,"Saved approval differs")
        if args.phase_a:
            require(args.phase_a.resolve()==Path(saved["source"]),"Approved source path differs")
        args.phase_a = Path(saved["source"])
    if args.phase_a is None:
        p.error("--phase-a must identify the original run directory")
    source = args.phase_a.resolve()
    require(not source.is_relative_to(root.resolve()) and not root.resolve().is_relative_to(source),"Input/output overlap")
    if args.action in ("run","resume","local"):
        require((args.action=="resume" or args.approved_plan==token) and not git("status","--porcelain"),
                "Confirmed clean plan revision required")
    reports = read_phase(source,args.action!="review")
    analysis = review(reports,plan["hpo_review"])
    if args.action=="review":
        print(json.dumps(analysis,indent=2,allow_nan=False))
        return
    if args.action in ("run","resume"):
        require(args.dataset_root is None,"Distributed workers use the pinned ClearML Dataset")
        require(git("branch","--show-current")==plan["execution"]["branch"],"Wrong controller checkout")
        from post_controller import run
        sources = source_bindings(reports,analysis,plan)
        root.mkdir(parents=True,exist_ok=True)
        with FileLock(root/"approval.lock",timeout=0):
            record = dict(token=token,revision=revision,plan=plan,source=str(source))
            if approval.exists():
                require(json.loads(approval.read_bytes())==record,"Saved approval differs")
            else:
                atomic_bytes(approval,json_bytes(record))
        return run(root,plan,revision,token,analysis,sources)
    root = root/"local"
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(root/"post.lock", timeout=0):
        env = dict(python=platform.python_version(), device=plan["device"],
                   packages={k:version(k) for k in ("torch","lightgbm","numpy","duckdb","matplotlib","PyYAML")},
                   cuda=torch.version.cuda, gpu=(torch.cuda.get_device_name() if plan["device"]=="cuda" else None))
        environment = root/"environment.json"
        if environment.exists():
            require(json.loads(environment.read_bytes())==env,"Runtime changed since the previous follow-up units")
        else:
            atomic_bytes(environment,json_bytes(env))
        identity = dict(identity,environment=env)
        from remote_data import download_verified_dataset, get_cache
        src = args.dataset_root or download_verified_dataset()
        if args.dataset_root:
            verify_files(src)
        caches = {ds:get_cache(ds,src) for ds in ("alibaba","borg")}
        analysis["paired_probes"] = []
        proposal = plan["hpo_review"]
        if proposal["run_paired_probe"]:
            flagged = {(g["dataset"],g["model"]) for g in analysis["groups"] if g["reasons"]}
            for r in reports:
                j = r["job"]
                if j["stage"] == "A3" and (j["dataset"],j["model"]) in flagged:
                    spec = dict(kind="budget_probe",reference=r["forecast_sha256"],proposal=proposal)
                    analysis["paired_probes"].append(unit(root,spec,lambda work: paired_probe(
                        PhaseData(caches[j["dataset"]]),r,proposal,plan["device"],plan["inference_batch"])))
        forecasts,policies = execute(source,root,reports,plan,caches)
        publish(root,identity,analysis,forecasts,policies)
        print(root/"published"/"report.md")


if __name__=="__main__":
    main()
