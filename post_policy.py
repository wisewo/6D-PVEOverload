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
from post_forecast import BASELINES, PAIR, Profile, parameters
from model_registry import build, load_forecast


def cohort(arrays, day, experts, paths, device, batch):
    d = decisions(*arrays, day-1)
    p = np.empty((len(experts),len(d.last),6,2), np.float32)
    telemetry = {}
    for i,name in enumerate(experts):
        dev = torch.device("cpu" if name=="lightgbm" else device)
        if name in BASELINES:
            net = build(dict(model=name,history=24,horizon=6,inputs=PAIR,targets=PAIR)).to(dev).eval()
        else:
            net = load_forecast(paths[name],dev)
        offset = 0
        with Profile(dev) as timer:
            for block in decision_forecasts(net, arrays[0], d.last,24,PAIR,dev,batch):
                p[i,offset:offset+len(block)] = block
                offset += len(block)
        telemetry[name] = dict(inference_seconds=timer.seconds,inference_peak_gpu_bytes=timer.peak,
                               device=str(dev),windows=offset,**parameters(net))
        if offset != len(d.last):
            raise ValueError("Incomplete expert predictions")
    keep = d.observed.all(1)
    if not keep.any() or not np.isfinite(p).all():
        raise ValueError("Invalid decision cohort")
    return d,p,features(arrays[0],d),keep,telemetry


def run_policy(cache, paths, cfg, device, batch, directory):
    experts = cfg["experts"]
    kwargs = dict(rounds=cfg["rounds"], threads=cfg["threads"], experts=experts)
    arrays = load_arrays(cache)
    d,p,x,keep,train_profile = cohort(arrays,4,experts,paths,device,batch)
    train_audit = d.audit
    with Profile("cpu") as fit:
        cost = router.losses(p[:,keep],d.y[keep])
        fixed,rules = router.fit_rules(x[keep],cost)
        routers = router.train(x[keep],cost,**kwargs)
        actions = alloc.requests(p)
        allocation = alloc.train(alloc.context(x,d)[keep],alloc.targets(actions,d,keep),**kwargs)
    del actions, cost, d, p, x, keep
    with zipfile.ZipFile(directory/"routers.zip","w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(dict(experts=experts,fixed=fixed,rules=rules,fit_day=4)))
        for name,model in {**routers,**allocation}.items():
            z.writestr(name+".txt",model.model_to_string())
    d,p,x,keep,val_profile = cohort(arrays,5,experts,paths,device,batch)
    with Profile("cpu") as infer:
        choices = router.apply_rules(x,rules)
        choices.update(router.route(x,routers,cfg["threads"],experts))
        choices["fixed-day4"] = np.tile(fixed,(len(x),1))
        achoices = alloc.route(alloc.context(x,d),allocation,cfg["threads"],experts)
    outcomes, forecast = {}, {}
    def record(name,request):
        r = evaluate(project(request,d),d)
        outcomes[name] = dict(**r,weighted_cost=alloc.weighted_cost(r))
    for i,name in enumerate(experts):
        record(name,p[i].max(1))
    # Only after causal choices have been made are complete labels used for scoring.
    cost = router.losses(p[:,keep],d.y[keep])
    oracle = cost.argmin(2)
    for name,c in choices.items():
        forecast[name] = router.score(p,c,d.y,keep,cost,experts)
        record(name,router.choose(p,c).max(1))
    forecast["oracle-mae"] = router.score(p[:,keep],oracle,d.y[keep],np.ones(len(cost),bool),cost,experts)
    req = alloc.requests(p)
    for w,choice in achoices.items():
        record("allocation-cost-"+str(w),alloc.selected_request(req,choice))
    return dict(fit_day=4,eval_day=5,experts=experts,train_coverage=train_audit,coverage=d.audit,
                expert_inference={"day4":train_profile,"day5":val_profile},
                allocation=outcomes,forecast=forecast,router_training_seconds=fit.seconds,
                router_inference_seconds=infer.seconds,router_device="cpu",router_peak_gpu_bytes=None,
                router_leaf_values=sum(t["num_leaves"] for m in [*routers.values(),*allocation.values()]
                                       for t in m.dump_model()["tree_info"]))
