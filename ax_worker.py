"""Train from the exact A+ fit contract; cache each prediction once per cohort."""
import json
import math
import numpy as np
import torch

from ax_features import histories,make_features
from ax_models import build_variant
from collect_results import require
from data_v2 import PhaseData, phase_views
from model_registry import PhysicalForecast, build, load_forecast
from post_forecast import BASELINES, PAIR, TrainingProfile, Profile, day5, parameters
from study_plan import NORM, treatments
from train_model1_v2 import seed_all, train_neural


def checked_view(data,cache):
    view=day5(data,dict(history=24,horizon=6,inputs=PAIR,targets=PAIR))
    require(np.array_equal(view.starts,np.load(cache/"samples_val.npy",mmap_mode="r")),
            "Day 5 cohort differs from v1.6 sample index")
    return view


def train(a,data,work,device,recovery,save):
    ref=a["anchor"]
    job=dict(ref["job"],ax_variant=a["variant"])
    view,val,stats,audit=phase_views(data,job)
    require(val is None and job["fixed_steps"]==ref["steps"] and audit==ref["audit"] and stats==ref["stats"],
            "Ablation fit differs from the frozen anchor")
    seed_all(job["seed"])
    with TrainingProfile(device,recovery,save) as prof:
        net,steps,trace=train_neural(job,view,None,stats,device,prof.recovery,prof.snapshot,
                                     lambda *args: None,factory=build_variant)
    require(steps==ref["steps"],"Training budget mismatch")
    torch.save(dict(job=job,stats=stats,state_dict=net.state_dict()),work/"forecast.pt")
    return dict(dataset=data.name,steps=steps,trace=trace,audit=audit,training_seconds=prof.seconds,
                training_peak_gpu_bytes=prof.peak,updates=steps[0]*math.ceil(len(view)/job["params"]["batch"]))


@torch.inference_mode()
def predict(a,net,view,device,work,batch,cost):
    pred=np.lib.format.open_memmap(work/"predictions.npy",mode="w+",dtype="<f4",shape=(len(view),6,2))
    seconds=0.
    peak=None
    net.eval()
    for lo in range(0,len(view),batch):
        sl=slice(lo,lo+batch)
        x=histories(view.source,view.starts[sl])
        with Profile(device) as p:
            y=net(torch.from_numpy(x).to(device)).cpu().numpy()
        require(np.isfinite(y).all() and y.shape==pred[sl].shape,"Invalid forecast tensor")
        pred[sl]=y
        seconds+=p.seconds
        if p.peak is not None:
            peak=max(peak or 0,p.peak)
    pred.flush()
    return dict(dataset=a["dataset"],model=a["model"],variant=a["variant"],seed=a["seed"],
                cohort=view.audit,count=len(view),days=[5],inference_seconds=seconds,
                inference_peak_gpu_bytes=peak,**parameters(net),**cost)


def smoke(refs,device):
    out={}
    x=torch.linspace(0,1,2*24*2,device=device).reshape(2,24,2)
    for ref in refs:
        j=ref["job"]
        for v in treatments(j["model"]):
            net=build_variant(dict(j,ax_variant=v)).to(device)
            y=net(x)
            require(y.shape==(2,6,2) and torch.isfinite(y).all(),"A-X synthetic GPU smoke failed")
            y.square().mean().backward()
            out[j["model"]+"/"+v]=int(sum(p.numel() for p in net.parameters()))
    return out


def execute_ax(payload,work,caches,artifact,parent_result,recovery,save):
    node=payload["node"]
    kind,a=node["kind"],node["args"]
    ds=a["dataset"]
    dev=torch.device(node["device"])
    if kind=="ax_smoke":
        return dict(dataset=ds,parameters=smoke(a["refs"],dev))
    def parent(k,name):
        ref=payload["parents"][k]
        return artifact(ref["task_id"],name,ref["files"][name])
    if kind=="ax_compare":
        from ax_statistics import read_comparisons
        from study_plan import SEEDS
        refs=[parent_result(k) for k in node["deps"]]
        require([r["seed"] for r in refs]==list(SEEDS) and
                all(r["cohort"]==refs[0]["cohort"] and r["dataset"]==ds for r in refs),"Paired seed cohorts differ")
        return dict(dataset=ds,rows=read_comparisons(ds,[parent(k,"tables") for k in node["deps"]]))
    cache=caches(ds)
    data=PhaseData(cache)
    if kind=="ax_train":
        return train(a,data,work,dev,recovery,save)
    view=checked_view(data,cache)
    if kind=="ax_features":
        from post_forecast import local_ids
        return dict(make_features(data,view,work/"features.npz"),eligible_servers=local_ids(cache,"all"))
    if kind=="ax_analysis":
        from ax_analysis import analyze
        feature,*preds=node["deps"]
        meta=parent_result(feature)
        require(meta["cohort"]==view.audit,"Feature cohort mismatch")
        results={}
        for key in preds:
            r=parent_result(key)
            require(r["cohort"]==view.audit and r["dataset"]==ds and r["seed"] in (None,a["seed"]),
                    "Misaligned prediction cohort")
            results[r["model"],r["variant"]]=np.load(parent(key,"predictions"),mmap_mode="r",allow_pickle=False)
        keys=json.loads((cache/"task_keys.json").read_bytes())
        with np.load(parent(feature,"features"),allow_pickle=False) as codes:
            return analyze(a,view,keys,codes,results,work)
    require(kind=="ax_predict","Unknown A-X node")
    m=a["model"]
    cost=dict(training_seconds=0.,training_peak_gpu_bytes=None,updates=0)
    if m in BASELINES:
        net=build(dict(model=m,history=24,horizon=6,targets=PAIR,inputs=PAIR))
    elif node["deps"]:
        k,=node["deps"]
        ck=torch.load(parent(k,"forecast"),map_location="cpu",weights_only=True)
        j=ck["job"]
        require(j==dict(a["anchor"]["job"],ax_variant=a["variant"]) and ck["stats"]==a["anchor"]["stats"],
                "Unexpected ablation checkpoint")
        core=build_variant(j)
        core.load_state_dict(ck["state_dict"],strict=True)
        net=PhysicalForecast(core,j,ck["stats"]).to(dev)
        cost={k:parent_result(node["deps"][0])[k] for k in cost}
    else:
        ref=a["anchor"]
        path=artifact(ref["task_id"],"forecast",ref["sha256"])
        ck=torch.load(path,map_location="cpu",weights_only=True)
        require(ck["identity"]==ref["identity"] and ck["job"]==ref["job"] and ck["stats"]==ref["stats"]
                and ck["commit"]==ref["commit"] and ck["best_steps"]==ref["steps"],"Anchor contents differ")
        net=load_forecast(path,dev)
        cost.update(training_seconds=ref["training_seconds"],training_peak_gpu_bytes=ref["training_peak_gpu_bytes"],
                    updates=sum(ref["steps"]) if m=="lightgbm" else
                    ref["steps"][0]*math.ceil(ref["train_count"]/ref["job"]["params"]["batch"]))
    return predict(a,net,view,dev,work,payload["plan"]["protocol"]["inference_batch"],cost)
