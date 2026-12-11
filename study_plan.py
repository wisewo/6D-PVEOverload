"""Frozen study design. No observations from Day 4 onward enter model selection."""
from collections import defaultdict
from math import floor
from statistics import median

from collect_results import require
from dataset_smoke import DATASET_ID
from hpo import LEARNED, candidates, digest, load_config, rank
from post_dag import DOMAINS, placement, validate_graph
from post_forecast import BASELINES, PAIR
from post_review import CONFIG_HASH, SOURCE

SEEDS = (20261209, 20261210, 20261211)
PROJECT = "6D-PVEOverload/Phase-Plus-AX"
BRANCH = "phase-ax"
PLAN = dict(dataset_id=DATASET_ID, source_commit=SOURCE, source_config=CONFIG_HASH,
            queue="lab-poc", parallelism=18, project=PROJECT, branch=BRANCH,
            protocol=1, inference_batch=512, bootstrap=4999, minimum_servers=8,
            minimum_windows=100, noninferiority_mae=.001)
NORM = ("lstm","transformer","patchtst","itransformer","tsmixer")
NATIVE_ON = ("patchtst","itransformer","tsmixer")
# Each pair is (control, treatment). Native means the exact A+ architecture.
PAIRS = {
    "patchtst": [("point_flat","native"),("point_pool","patch_pool"),
                 ("native","channel_mix"),("channel_control","channel_mix")],
    "itransformer": [("diagonal","native")],
    "tsmixer": [("time_only","native"),("independent","time_only")],
    "nlinear": [("absolute","native")],
    "transformer": [("native","mean_pool")],
}


def add(graph, kind, device, deps=(), **args):
    node = dict(kind=kind, device=device, deps=list(deps), args=args)
    key = kind + "-" + digest(node)[:24]
    require(graph.setdefault(key,node)==node, "Node hash collision")
    return key


def group(rows):
    groups = defaultdict(list)
    for r in rows:
        j = r["job"]
        groups[j["dataset"],j["model"]].append(r)
    return groups


def anchors(reports):
    return {(r["job"]["dataset"],r["job"]["model"],r["job"]["seed"]):r for r in reports
            if r["job"]["stage"]=="A4"}


def selected(rows):
    winner = rank(rows, SEEDS[:2])[0]
    wins = [r for r in rows if r["job"]["candidate"]==winner]
    steps = [floor(median(s)+.5) for s in zip(*(r["best_steps"] for r in wins),strict=True)]
    return winner, steps


def plus_graph(stage, original, previous=()):
    cfg = load_config()
    graph = {}
    old = anchors(original)
    groups = group(previous)
    for ds in DOMAINS:
        for model in LEARNED:
            base = old[ds,model,SEEDS[0]]["job"]
            grid = candidates(cfg,model)
            rows = groups[ds,model]
            tree = model=="lightgbm"
            if stage=="A+1":
                ids, seeds, steps = grid, SEEDS[:1], None
            elif stage=="A+2":
                require(len(rows)==12,"Incomplete A+1 search")
                ids = sorted(set(rank(rows,SEEDS[:1])[:2]) | {base["candidate"]})
                seeds, steps = SEEDS[:2], None
            elif stage=="A+3":
                require(len(rows) in (4,6),"Incomplete A+2 confirmation")
                cid, steps = selected(rows)
                ids, seeds = [cid], SEEDS
            else:
                raise ValueError("Unknown A+ stage")
            for cid in ids:
                for seed in seeds:
                    ref = old[ds,model,seed]
                    final = stage=="A+3"
                    if final and (grid[cid],steps)==(ref["job"]["params"],ref["best_steps"]):
                        continue
                    j = dict(base,stage=stage,params=grid[cid],candidate=cid,seed=seed,
                             parents=sorted(r["task_id"] for r in rows) or base["parents"],
                             fit_days=[1,2,3] if final else [1,2],val_days=[] if final else [3],
                             fixed_steps=steps,max_steps=None if final else (512 if tree else 30),
                             patience=15 if tree else 5,train_cap=262144 if stage=="A+1" else None,
                             val_cap=65536 if stage=="A+1" else None)
                    kind = {"A+1":"plus_search","A+2":"plus_confirm","A+3":"plus_refit"}[stage]
                    add(graph,kind,placement(model),dataset=ds,job=j)
        if stage in ("A+1","A+2"):
            add(graph,"plus_baseline","cpu",dataset=ds,stage=stage)
    return graph


def reference(r,origin):
    return dict(origin=origin,task_id=r["task_id"],sha256=r["forecast_sha256"],job=r["job"],
                commit=r["commit"],config_hash=r["config_hash"],audit=r["audit"],stats=r["stats"],
                identity=r["identity"],steps=r["best_steps"],train_count=r["audit"]["train"]["count"],
                training_seconds=r.get("training_seconds"),training_peak_gpu_bytes=r.get("training_peak_gpu_bytes"))


def manifest(original, confirmed, refits):
    old = anchors(original)
    new = {(r["job"]["dataset"],r["job"]["model"],r["job"]["seed"]):r for r in refits}
    out = []
    for (ds,model), rows in sorted(group(confirmed).items()):
        cid,steps = selected(rows)
        for seed in SEEDS:
            key = ds,model,seed
            r = new.pop(key,None)
            prior = old[key]
            reuse = (prior["job"]["candidate"],prior["best_steps"])==(cid,steps)
            require(reuse==(r is None),"Unexpected or missing final refit")
            r = prior if reuse else r
            require(r["job"]["fit_days"]==[1,2,3] and r["job"]["val_days"]==[] and
                    r["job"]["train_cap"] is None and (r["job"]["candidate"],r["best_steps"])==(cid,steps),
                    "Final checkpoint differs from Day 3 selection")
            out.append(reference(r,"A4" if reuse else "A+3"))
    require(len(out)==54 and not new,"Expected 54 frozen checkpoints")
    return out


def treatments(model):
    variants = {"native"}
    if model in NORM:
        variants.add("norm_toggle")
    for pair in PAIRS.get(model,[]):
        variants.update(pair)
    return sorted(variants)


def ax_graph(refs):
    graph = {}
    for ds in DOMAINS:
        feature = add(graph,"ax_features","cpu",dataset=ds)
        bases = [add(graph,"ax_predict","cpu",dataset=ds,model=m,seed=None,variant="native") for m in BASELINES]
        analyses = []
        for seed in SEEDS:
            preds = list(bases)
            for model in LEARNED:
                ref = refs[ds,model,seed]
                for variant in treatments(model):
                    args = dict(dataset=ds,model=model,seed=seed,variant=variant,anchor=ref)
                    fit = [] if variant=="native" else [add(graph,"ax_train","cuda",**args)]
                    preds.append(add(graph,"ax_predict",placement(model),fit,**args))
            analyses.append(add(graph,"ax_analysis","cpu",[feature,*preds],dataset=ds,seed=seed))
        add(graph,"ax_compare","cpu",analyses,dataset=ds)
    validate_graph(graph)
    return graph
