"""Fit new expert routers on Day 4 and replay their frozen decisions on Day 5."""
import json
import zipfile

import numpy as np
import torch

import allocation_router as alloc
import router_core as router
from followup_v2 import decision_forecasts
from model2_core import decisions, evaluate, project
from model2_pilot import load_arrays
from router_experiment import features
from post_forecast import BASELINES, PAIR, Profile, TrainingProfile, parameters
from model_registry import build, load_forecast


def predict_one(arrays, d, name, paths, device, batch, output):
    dev = torch.device("cpu" if name=="lightgbm" else device)
    if name in BASELINES:
        net = build(dict(model=name,history=24,horizon=6,inputs=PAIR,targets=PAIR)).to(dev).eval()
    else:
        net = load_forecast(paths[name],dev)
    offset = 0
    with Profile(dev) as timer:
        for block in decision_forecasts(net,arrays[0],d.last,24,PAIR,dev,batch):
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite expert predictions")
            output[offset:offset+len(block)] = block
            offset += len(block)
    if offset != len(d.last):
        raise ValueError("Incomplete expert predictions")
    return dict(inference_seconds=timer.seconds,inference_peak_gpu_bytes=timer.peak,
                device=str(dev),windows=offset,**parameters(net))


def cohort(arrays, day, experts, paths, device, batch):
    d = decisions(*arrays, day-1)
    p = np.empty((len(experts),len(d.last),6,2), np.float32)
    telemetry = {m:predict_one(arrays,d,m,paths,device,batch,p[i]) for i,m in enumerate(experts)}
    keep = d.observed.all(1)
    if not keep.any() or not np.isfinite(p).all():
        raise ValueError("Invalid decision cohort")
    return d,p,features(arrays[0],d),keep,telemetry


def run_policy(cache, paths, cfg, device, batch, directory):
    arrays = load_arrays(cache)
    train = cohort(arrays,4,cfg["experts"],paths,device,batch)
    metadata = fit_policy(cfg, directory, *train)
    del train
    val = cohort(arrays,5,cfg["experts"],paths,device,batch)
    return replay_policy(cfg, directory/"routers.zip", metadata, *val)


def fit_policy(cfg, directory, d, p, x, keep, train_profile, family="both", recovery=None, save=None):
    experts = cfg["experts"]
    train_audit = d.audit
    with TrainingProfile("cpu",recovery,save) as fit:
        kwargs = dict(rounds=cfg["rounds"],threads=cfg["threads"],experts=experts,
                      snapshots=fit.recovery or {},save=fit.snapshot if save is not None else None)
        routers,allocation = {},{}
        fixed,rules = None,None
        if family in ("both","router"):
            cost = router.losses(p[:,keep],d.y[keep])
            fixed,rules = router.fit_rules(x[keep],cost)
            routers = router.train(x[keep],cost,**kwargs)
        if family in ("both","allocation"):
            actions = alloc.requests(p)
            allocation = alloc.train(alloc.context(x,d)[keep],alloc.targets(actions,d,keep),**kwargs)
    with zipfile.ZipFile(directory/"routers.zip","w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(dict(experts=experts,fixed=fixed,rules=rules,fit_day=4,family=family)))
        for name,model in {**routers,**allocation}.items():
            z.writestr(name+".txt",model.model_to_string())
    leaf_values = sum(t["num_leaves"] for m in [*routers.values(),*allocation.values()]
                      for t in m.dump_model()["tree_info"])
    return dict(train_coverage=train_audit, train_profile=train_profile,
                training_seconds=fit.seconds, leaf_values=leaf_values)


def replay_policy(cfg, archive, metadata, d, p, x, keep, val_profile, family="both"):
    import lightgbm as lgb
    experts = cfg["experts"]
    with zipfile.ZipFile(archive) as z:
        info = json.loads(z.read("manifest.json"))
        if info["experts"] != experts or info["fit_day"] != 4 or info["family"]!=family:
            raise ValueError("Frozen router experts or training day differ")
        fixed, rules = info["fixed"], info["rules"]
        models = {name[:-4]:lgb.Booster(model_str=z.read(name).decode()) for name in z.namelist()
                  if name.endswith(".txt")}
    routers = {k:v for k,v in models.items() if k.startswith(("cls_","reg_"))}
    allocation = {k:v for k,v in models.items() if k not in routers}
    with Profile("cpu") as infer:
        choices,achoices = {},{}
        if routers:
            choices = router.apply_rules(x,rules)
            choices.update(router.route(x,routers,cfg["threads"],experts))
            choices["fixed-day4"] = np.tile(fixed,(len(x),1))
        if allocation:
            achoices = alloc.route(alloc.context(x,d),allocation,cfg["threads"],experts)
    outcomes, forecast = {}, {}
    def record(name,request):
        r = evaluate(project(request,d),d)
        outcomes[name] = dict(**r,weighted_cost=alloc.weighted_cost(r))
    if choices:
        for i,name in enumerate(experts):
            record(name,p[i].max(1))
        # Only after causal choices have been made are complete labels used for scoring.
        cost = router.losses(p[:,keep],d.y[keep])
        oracle = cost.argmin(2)
        for name,c in choices.items():
            forecast[name] = router.score(p,c,d.y,keep,cost,experts)
            record(name,router.choose(p,c).max(1))
        forecast["oracle-mae"] = router.score(p[:,keep],oracle,d.y[keep],np.ones(len(cost),bool),cost,experts)
    if achoices:
        req = alloc.requests(p)
        for w,choice in achoices.items():
            record("allocation-cost-"+str(w),alloc.selected_request(req,choice))
    return dict(fit_day=4,eval_day=5,experts=experts,train_coverage=metadata["train_coverage"],coverage=d.audit,
                expert_inference={"day4":metadata["train_profile"],"day5":val_profile},
                allocation=outcomes,forecast=forecast,router_training_seconds=metadata["training_seconds"],
                router_inference_seconds=infer.seconds,router_device="cpu",router_peak_gpu_bytes=None,
                router_leaf_values=metadata["leaf_values"])


def combine_families(parts):
    """One comparable policy record per dataset/seed, with compute time summed over CPU tasks."""
    by_family = {r["family"]:r for r in parts}
    if len(parts)!=2 or set(by_family)!={"router","allocation"}:
        raise ValueError("Incomplete policy families")
    router_result,allocation = by_family["router"],by_family["allocation"]
    for key in ("dataset","seed","fit_day","eval_day","experts","coverage","train_coverage","expert_inference"):
        if router_result[key]!=allocation[key]:
            raise ValueError("Policy replay cohorts differ")
    result = {k:v for k,v in router_result.items() if k!="family"}
    result["allocation"] = {**router_result["allocation"],**allocation["allocation"]}
    for k in ("router_training_seconds","router_inference_seconds","router_leaf_values"):
        result[k] += allocation[k]
    return result
