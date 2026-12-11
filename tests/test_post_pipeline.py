import copy
import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np
import pytest
import torch
import yaml

from allocation_router import requests,selected_request
from data_pipeline import DAY, FEATURES, file_sha256, iter_sample_starts
from data_v2 import PhaseData
from hpo import candidates, load_config, job_key
from model_registry import build
from post_forecast import PAIR, JoinedWindows, day5, variant_job
from post_report import forecast_table, publish
from post_probe import paired_probe
from post_review import CONFIG_HASH, SOURCE, read_phase, review
from post_run import ROOT, execute, main, unit, validate_plan
from router_core import choose, losses


def source(root, ds):
    root.mkdir()
    w=np.arange(6*DAY,dtype=np.int32)
    t=np.zeros_like(w)
    real=np.ones_like(w,dtype=bool)
    real[4*DAY+50]=False
    rng=np.random.default_rng(37 if ds=="borg" else 13)
    values=rng.uniform(.005,.07,(len(w),4)).astype("f4")
    values[5*DAY:]=np.nan
    pairs=list(iter_sample_starts(t,t,w,real))
    starts,days=(np.concatenate(v) for v in zip(*pairs))
    server=np.full((1,len(w),6),.4)
    server[:,:,4:]=.8
    for k,v in dict(window=w,values=values,real=real,task_index=t,segment=t,
                    samples_m1_train=starts[days<3],samples_val=starts[days==4],server_values=server,
                    server_usable=np.ones((1,len(w)),dtype=bool)).items():
        np.save(root/(k+".npy"),v)
    (root/"manifest.json").write_text(json.dumps(dict(schema="v1.6-cache-1",dataset=ds,
        features=list(FEATURES),task_samples_by_day=np.bincount(days).tolist())))
    (root/"task_keys.json").write_text('[["s1","t1"]]')
    (root/"server_ids.json").write_text('["s1"]')
    return PhaseData(root)


def plan():
    return yaml.safe_load((ROOT/"post_plan.yaml").read_text(encoding="utf-8"))


def test_gate_never_opens_data_or_creates_output(tmp_path):
    s=dict(commit=SOURCE,config_hash=CONFIG_HASH,dataset_id="dc52fbf80e964b7da2097d73d233b757",
           finished=["A1"],halt=None,jobs={})
    (tmp_path/"state.json").write_text(json.dumps(s))
    before=(tmp_path/"state.json").read_bytes()
    with pytest.raises(ValueError,match="incomplete"):
        read_phase(tmp_path, True)
    with patch("post_run.read_phase",side_effect=AssertionError("read before approval")):
        with pytest.raises(ValueError,match="Confirmed"):
            main(["run","--phase-a",str(tmp_path),"--approved-plan","wrong"])
    assert (tmp_path/"state.json").read_bytes()==before
    assert list(tmp_path.iterdir())==[tmp_path/"state.json"]


def test_ranks_and_caps():
    rows=[]
    for stage,scores in (("A2",[.1,.2]),("A3",[.22,.15])):
        for i,score in enumerate(scores):
            for seed in ([1] if stage=="A2" else [1,2]):
                for model in ("lstm","lightgbm"):
                    j=dict(dataset="borg",model=model,stage=stage,candidate=f"c{i}",seed=seed,max_steps=2)
                    trace=([dict(step=1,train_mse=.3,day3_mae=.3),dict(step=2,train_mse=.2,day3_mae=score)]
                           if model=="lstm" else [dict(head=0,best_round=2,day3_mae=score)])
                    rows.append(dict(job=j,score=score,best_steps=[2],trace=trace))
    a=review(rows,plan()["hpo_review"])
    for g in a["groups"]:
        assert g["ranks"][0]["a3_rank"]==2 and g["decision"]=="review additional HPO"
        assert g["proposal"]["train_windows"]==262144 and g["proposal"]["validation_windows"]==65536
        assert g["trials"][0]["ran_to_limit"] is (True if g["model"]=="lstm" else None)
    assert a["curves"] and all(g["a3_model_rank"] for g in a["groups"])


def test_dynamic_fifth_expert_and_univariate_round_mapping():
    p=np.zeros((5,3,6,2))
    p[-1]=.2
    y=np.full((3,6,2),.2)
    c=losses(p,y).argmin(2)
    assert (c==4).all() and np.allclose(choose(p,c),y)
    req=requests(p)
    assert np.allclose(selected_request(req,np.full((3,2),len(req)-1)),.3)
    j=dict(model="lightgbm",targets=PAIR,fixed_steps=list(range(1,13)))
    assert variant_job(j,dict(inputs=["mem_mean"],targets=["mem_mean"],history=12))["fixed_steps"]==[2,4,6,8,10,12]


def test_matched_history_and_pooled_boundaries(tmp_path):
    ds=source(tmp_path/"alibaba","alibaba")
    j=dict(history=12,horizon=6,inputs=PAIR,targets=PAIR)
    a=day5(ds,j,48)
    b=day5(ds,dict(j,history=48),48)
    np.testing.assert_array_equal(a.starts+12,b.starts+48)
    assert np.all(ds.windows[a.starts+12]//DAY==4) and np.all(ds.windows[a.starts+17]//DAY==4)
    join=JoinedWindows([a,a])
    x,y=join.batch(slice(len(a)-1,len(a)+2))
    np.testing.assert_array_equal(y,np.concatenate([a.batch([-1])[1],a.batch([0,1])[1]]))
    assert np.isfinite(x).all()


def test_isolated_pipeline_and_backup(tmp_path):
    torch.set_num_threads(1)
    old=tmp_path/"phase-a"
    dest=tmp_path/"post"
    dest.mkdir()
    cfg=plan()
    cfg["phase_b"].update(seeds=[20261209,20261210],models=["lstm"])
    cfg["phase_c"].update(seeds=[20261209],experts=["persistence","moving_average","lstm"],rounds=2,threads=1)
    cfg["phase_b"]["input_sets"].append(["mem_mean"])
    validate_plan(cfg)
    reports=[]
    caches={}
    for ds in ("alibaba","borg"):
        caches[ds]=tmp_path/ds
        d=source(caches[ds],ds)
        for stage,cap in (("A1",12),("A2",40),("A3",None)):
            j=dict(stage=stage,model="lstm",dataset=ds,seed=20261209,candidate="c00",val_cap=cap,sample_seed=99,max_steps=1)
            view=d.view([3],24,6,PAIR,PAIR,cap,99)
            reports.append(dict(job=j,audit=dict(validation=view.audit),score=.1,best_steps=[1],
                                trace=[dict(step=1,train_mse=.02,day3_mae=.1)]))
        for seed in cfg["phase_b"]["seeds"]:
            j=dict(stage="A4",model="lstm",dataset=ds,candidate="c00",seed=seed,history=24,horizon=6,
                   inputs=PAIR,targets=PAIR,params=dict(hidden=4,layers=1,dropout=0,lr=.001,batch=128),
                   fixed_steps=[1],sample_seed=99,fit_days=[1,2,3],val_days=[],tree_threads=1)
            folder=old/"jobs"/job_key(j)
            folder.mkdir(parents=True)
            ck=dict(schema="phase-a-forecast-v2",stats=d.moments([1,2,3]),job=j,state_dict=build(j).state_dict())
            torch.save(ck,folder/"forecast.pt")
            reports.append(dict(job=j,forecast_sha256=file_sha256(folder/"forecast.pt")))
    original={p:file_sha256(p) for p in old.rglob("*.pt")}
    f,p=execute(old,dest,reports,cfg,caches)
    assert {"A4","univariate","input_features","history","local","global_on_local","pooled","cross_domain"}<={r["study"] for r in f}
    for ds in caches:
        for seed in cfg["phase_b"]["seeds"]:
            match=[r for r in f if r["dataset"]==ds and r["seed"]==seed and r["study"] in ("local","global_on_local")]
            assert len(match)==2 and match[0]["cohort"]==match[1]["cohort"]
    assert any(r["inputs"]==["mem_mean"] and r["targets"]==PAIR for r in f)
    assert len(p)==2 and all("oracle-mae" in r["forecast"] and "allocation-cost-9" in r["allocation"] for r in p)
    assert all(r["training_seconds"]>0 for r in f if r["study"]=="univariate")
    assert all(r["inference_seconds"]>0 and r["inference_peak_gpu_bytes"] is None for r in f)
    assert any(r["n"]==2 and r["sample_sd"] is not None and r["horizon"]==6 for r in forecast_table(f))
    identity=dict(revision="synthetic",plan=cfg)
    publish(dest,identity,review(reports,cfg["hpo_review"]),f,p)
    assert (dest/"published"/"forecast-alibaba.png").read_bytes().startswith(b"\x89PNG")
    with zipfile.ZipFile(dest/"backup.zip") as z:
        assert z.testzip() is None and any(n.endswith("/routers.zip") for n in z.namelist())
    with patch("post_run.train_variant",side_effect=AssertionError("duplicate training")):
        assert execute(old,dest,reports,cfg,caches)==(f,p)
    assert original=={k:file_sha256(k) for k in original}


@pytest.mark.parametrize("model",["lightgbm","lstm"])
def test_paired_probe_uses_identical_cohort(tmp_path,model):
    torch.set_num_threads(1)
    ds=source(tmp_path/"source","alibaba")
    params=(dict(leaves=5,min_data=8,max_bin=63,lr=.08) if model=="lightgbm" else
            dict(hidden=4,layers=1,dropout=0,lr=.001,batch=32))
    j=dict(history=24,horizon=6,inputs=PAIR,targets=PAIR,seed=12,sample_seed=21,model=model,
           dataset="alibaba",candidate="c00",max_steps=1,params=params,tree_threads=1)
    budget=dict(train_windows=120,validation_windows=50,epochs=3,patience=2,boosting_rounds=[1,3],tree_patience=2)
    p=paired_probe(ds,dict(job=j),budget,"cpu",32)
    a,b=p["results"]
    assert p["train"]["days"]==[1,2] and p["validation"]["days"]==[3]
    assert p["train"]["count"]==120 and a["cohort"]==b["cohort"] and a["count"]==b["count"]==50
    assert (a["limit"],b["limit"])==(1,3) and np.isfinite(p["extended_minus_reference_mae"])
    assert (b["tree_leaf_values"] is not None) == (model=="lightgbm")


def test_reject_mismatched_seed_cohort():
    base=dict(study="A4",source="borg",dataset="borg",server=None,model="lstm",history=24,
              seed=1,days=[5],inputs=PAIR,targets=PAIR,cohort="a",count=2,metrics={})
    with pytest.raises(ValueError,match="cohort"):
        forecast_table([base,dict(base,seed=2,cohort="b")])


def test_phase_c_all_eleven_real_adapters(tmp_path):
    from post_policy import run_policy
    from post_forecast import train_variant
    torch.set_num_threads(1)
    directory=tmp_path/"data"
    ds=source(directory,"borg")
    c=plan()["phase_c"]
    c.update(rounds=1,threads=1)
    cfg=load_config()
    paths={}
    for name in c["experts"]:
        if name in ("persistence","moving_average"):
            continue
        work=tmp_path/name
        work.mkdir()
        j=dict(model=name,history=24,horizon=6,inputs=PAIR,targets=PAIR,seed=12,sample_seed=11,
               params=candidates(cfg,name)["c00"],tree_threads=1,fixed_steps=[1]*12 if name=="lightgbm" else [1])
        path=work/"forecast.pt"
        if name=="lightgbm":
            train_variant(j,[ds],torch.device("cpu"),work)
        else:
            torch.save(dict(schema="phase-a-forecast-v2",job=j,stats=ds.moments([1,2,3]),state_dict=build(j).state_dict()),path)
        paths[name]=path
    r=run_policy(directory,paths,c,"cpu",16,tmp_path)
    assert set(c["experts"]) <= set(r["allocation"]) and len(r["expert_inference"]["day5"])==11
    for resource in ("cpu","mem"):
        assert len(r["forecast"]["regression"][resource]["selection_counts"])==11


def test_unit_refuses_corrupt_result(tmp_path):
    unit(tmp_path,{"key":1},lambda w: {"score":1})
    next(tmp_path.rglob("result.json")).write_text("{}")
    with pytest.raises(ValueError,match="Damaged"):
        unit(tmp_path,{"key":1},lambda w: {})
