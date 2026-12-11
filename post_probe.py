"""Optional paired budget comparison. It never changes the original promotion or uses Day 5."""
import tempfile
from pathlib import Path

import torch

from model_registry import PhysicalForecast
from post_forecast import Profile, measure
from train_model1_v2 import seed_all, train_neural, train_trees


def paired_probe(data, reference, proposal, device, batch):
    src=reference["job"]
    tree=src["model"]=="lightgbm"
    budgets=(proposal["boosting_rounds"] if tree else sorted({src["max_steps"],proposal["epochs"]}))
    train=data.view([1,2],src["history"],6,src["inputs"],src["targets"],proposal["train_windows"],src["sample_seed"])
    val=data.view([3],src["history"],6,src["inputs"],src["targets"],proposal["validation_windows"],src["sample_seed"])
    stats=data.moments([1,2])
    dev=torch.device("cpu" if tree else device)
    results=[]
    for limit in sorted(budgets):
        j=dict(src,max_steps=limit,train_cap=proposal["train_windows"],val_cap=proposal["validation_windows"],
               patience=proposal["tree_patience"] if tree else proposal["patience"])
        seed_all(j["seed"])
        with tempfile.TemporaryDirectory() as tmp, Profile(dev) as cost:
            common=(j,train,val,stats)
            callbacks=(None,lambda state: None,lambda *args: None)
            if tree:
                net,steps,trace=train_trees(*common,Path(tmp),*callbacks)
            else:
                net,steps,trace=train_neural(*common,dev,*callbacks)
        r=measure(PhysicalForecast(net,j,stats).to(dev).eval(),val,dev,batch)
        score=sum(m["mae"] for m in r["metrics"].values())/len(r["metrics"])
        results.append(dict(limit=limit,patience=j["patience"],score=score,best_steps=steps,trace=trace,
                            training_seconds=cost.seconds,training_peak_gpu_bytes=cost.peak,**r))
    return dict(dataset=src["dataset"],model=src["model"],candidate=src["candidate"],seed=src["seed"],
                train=train.audit,validation=val.audit,results=results,
                extended_minus_reference_mae=results[-1]["score"]-results[0]["score"])
