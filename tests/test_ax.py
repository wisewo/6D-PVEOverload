import json
from pathlib import Path
import zipfile
import copy
import numpy as np
import pytest
import torch

from ax_analysis import analyze
from ax_features import make_features,fit_rules,histories,COLS
from ax_models import build_variant,ControlledForecast
from ax_report import merge_seed_tables,publish
from ax_statistics import comparisons,holm,verdict
from ax_worker import checked_view,train,predict
from bc_from_plus import graph_for,proposal
from data_pipeline import DAY
from data_v2 import phase_views
from hpo import LEARNED,candidates,load_config
from model_registry import build,PhysicalForecast
from post_forecast import PAIR,BASELINES
from study_plan import NORM,SEEDS,treatments
from test_post_pipeline import source


def job(m):
    return dict(model=m,stage="A+3",dataset="alibaba",fit_days=[1,2,3],val_days=[],
                history=24,horizon=6,inputs=PAIR,targets=PAIR,
                params=candidates(load_config(),m)["c00"],fixed_steps=[1],train_cap=None,
                val_cap=None,sample_seed=162412,seed=SEEDS[0])


@pytest.mark.parametrize("m",["lstm","transformer","itransformer","tsmixer","patchtst","nlinear"])
def test_controlled_native_parity_input_only_and_active_parameters(m):
    torch.set_num_threads(1)
    j=job(m)
    torch.manual_seed(3)
    native=build(j).eval()
    torch.manual_seed(3)
    control=ControlledForecast(j,"native").eval()
    x=torch.randn(4,24,2)
    with torch.inference_mode():
        torch.testing.assert_close(native(x),control(x))
    params={}
    other=x.clone()
    other[:,:,1]=torch.randn_like(other[:,:,1])*2
    for v in treatments(m):
        net=build_variant(dict(j,ax_variant=v)).eval()
        params[v]=sum(p.numel() for p in net.parameters())
        with torch.inference_mode():
            pred=net(x)
            assert pred.shape==(4,6,2) and torch.isfinite(net(torch.ones_like(x))).all()
            if v in ("diagonal","channel_control","independent") or (m=="patchtst" and v=="native"):
                torch.testing.assert_close(net(other)[:,:,0],pred[:,:,0])
        if v in ("channel_mix","channel_control"):
            net(x).square().sum().backward()
            assert torch.all(net.weight.grad!=0)
    if m=="patchtst":
        assert params["channel_control"]==params["channel_mix"]
        torch.testing.assert_close(build_variant(dict(j,ax_variant="point_pool")).net.head.weight,
                                   build_variant(dict(j,ax_variant="patch_pool")).net.head.weight,rtol=0,atol=0)
    if m=="itransformer":
        assert params["diagonal"]==params["native"]


def test_training_and_thresholds_ignore_future(tmp_path):
    torch.set_num_threads(1)
    cache=tmp_path/"alibaba"
    d=source(cache,"alibaba")
    rules=fit_rules(d)
    a=job("nlinear")
    view,val,stats,audit=phase_views(d,a)
    ref=dict(job=a,stats=stats,audit=audit,steps=[1])
    args=dict(anchor=ref,variant="absolute",seed=a["seed"],model=a["model"],dataset="alibaba")
    cost=train(args,d,tmp_path,torch.device("cpu"),None,None)
    ck=torch.load(tmp_path/"forecast.pt",weights_only=True)
    model=build_variant(ck["job"])
    model.load_state_dict(ck["state_dict"])
    future=checked_view(d,cache)
    forecast=PhysicalForecast(model,ck["job"],stats)
    def forbid_targets(_):
        raise AssertionError("Forecast read future targets")
    future.batch=forbid_targets
    result=predict(args,forecast,future,"cpu",tmp_path,32,dict(updates=cost["updates"]))
    assert result["count"]==len(future) and cost["steps"]==[1]
    x=histories(d,future.starts[:1]).copy()
    raw=np.load(cache/"values.npy",mmap_mode="r+")
    raw[future.starts[0]+24:]=.99
    raw.flush()
    assert np.array_equal(histories(d,future.starts[:1]),x)
    assert rules==fit_rules(d)
    assert np.isfinite(np.load(tmp_path/"predictions.npy")).all()
    bad=copy.deepcopy(args)
    bad["anchor"]["audit"]["train"]["count"]+=1
    with pytest.raises(ValueError,match="frozen"):
        train(bad,d,tmp_path,torch.device("cpu"),None,None)


def test_distinguish_idle_windows_from_intermittent_use(tmp_path):
    from ax_features import TYPES,classify,descriptors
    data=source(tmp_path/"alibaba","alibaba")
    rules=fit_rules(data)
    x=np.zeros((3,24,2))
    x[1,:,0]=.5
    x[2,::2,0]=.5
    features=descriptors(x,rules["mean"],rules["scale"],rules["spike_threshold"])
    code=classify(features,rules)["type"]
    assert code[0]==TYPES.index("idle") and code[1]!=TYPES.index("intermittent")
    assert code[2]==TYPES.index("intermittent")
    assert features["cpu_switch_frequency"].tolist()==[0.,0.,1.]


def test_three_seed_report_and_bc_gate(tmp_path):
    from study_plan import DOMAINS
    graph,results={},{}
    for ds in DOMAINS:
        cache=tmp_path/ds
        d=source(cache,ds)
        view=checked_view(d,cache)
        k=ds+"-features"
        graph[k]=dict(kind="ax_features",args=dict(dataset=ds))
        results[k]=dict(make_features(d,view,cache/"features.npz"),eligible_servers=["s1"])
        truth=view.batch(slice(None))[1]
        preds={}
        for m in (*BASELINES,*LEARNED):
            for v in treatments(m):
                preds[m,v]=truth.copy()
                for s in (SEEDS if m not in BASELINES else [None]):
                    k=f"{ds}-{m}-{v}-{s}"
                    graph[k]=dict(kind="ax_predict",args=dict(dataset=ds,model=m,variant=v,seed=s))
                    results[k]=dict.fromkeys(("training_seconds","inference_seconds","training_peak_gpu_bytes",
                                    "inference_peak_gpu_bytes","updates","tree_leaf_values","torch_parameters"),0)
        for s in SEEDS:
            k=f"{ds}-{s}"
            graph[k]=dict(kind="ax_analysis",args=dict(dataset=ds,seed=s))
            folder=tmp_path/"units"/k
            folder.mkdir(parents=True)
            with np.load(cache/"features.npz") as codes:
                results[k]=analyze(dict(dataset=ds,seed=s),view,[["s1","t0"]],codes,preds,folder)
        from ax_statistics import read_comparisons
        graph[ds+"-compare"]=dict(kind="ax_compare",args=dict(dataset=ds))
        paths=[tmp_path/"units"/f"{ds}-{s}"/"tables.zip" for s in SEEDS]
        results[ds+"-compare"]=dict(dataset=ds,rows=read_comparisons(ds,paths))
    meta=dict(plus_jobs=288,a4_reused=54)
    p=proposal(dict(checkpoints=[{}]*54),"sha",dict(token="t",revision="r"),results,graph)
    assert p["phase_c"]==140 and p["status"]=="awaiting separate B/C approval"
    assert len(p["plan"]["phase_c"]["experts"])==11
    out=tmp_path/"published"
    publish(out,tmp_path,graph,results,meta,p)
    assert json.loads((out/"experiment_manifest.json").read_bytes())["files"]["phase_bc_plan.json"]
    assert "판단 보류" in (out/"HYPOTHESIS_RESULTS.md").read_text(encoding="utf-8")
    import csv
    with (out/"normalization_ablation.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert sum(r["seed"]!="mean" for r in rows)==60 and all(float(r["mae"])==0 for r in rows)


def test_report_uses_only_corresponding_frozen_learning_curve(tmp_path):
    from ax_report import learning_curves
    from hpo import job_key
    plus=tmp_path/"plus"
    plus.mkdir()
    original=tmp_path/"original"
    (plus/"checkpoint_manifest.json").write_text(json.dumps(dict(source=str(original))))
    j=dict(job("lstm"),stage="A4",candidate="c00")
    ref=dict(job=j,origin="A4",task_id="a4",identity="old",sha256="f"*64,steps=[1])
    dest=original/"jobs"/job_key(j)
    dest.mkdir(parents=True)
    trace=[dict(step=1,train_mse=.7)]
    (dest/"metrics.json").write_text(json.dumps(dict(job=j,identity="old",trace=trace,forecast_sha256="f"*64)))
    root=tmp_path/"ax"/"evaluation"
    curves=learning_curves(root,{}, {},[ref])
    assert curves["alibaba","lstm","native",SEEDS[0]]==trace
    with pytest.raises(ValueError,match="lineage"):
        learning_curves(root,{}, {},[dict(ref,steps=[2])])


def test_cluster_pairing_and_correction():
    rng=np.random.default_rng(9)
    counts=np.array([[110,500,220,250,600,250,140,350]])
    base=np.array([.2,.21,.19,.22,.2,.18,.21,.19])
    from ax_statistics import Paired
    arr=dict(groups=["all"],servers=list(range(8)),counts=counts,models=[["control","n"],["treat","n"]],
             sums=np.array([counts*base,counts*(base-.02)]))
    b=Paired([arr,arr,arr])
    r=b.row("test","paired","H2",[("control","n")],[("treat","n")])
    holm([r])
    assert r["delta"]==pytest.approx(-.02) and r["high"]<0 and verdict([r])=="지지"
    bad=dict(arr,servers=list(reversed(range(8))))
    with pytest.raises(ValueError):
        Paired([arr,bad,arr])


def test_verify_manifest_ignores_smoke_as_a_plus_1_parent(tmp_path,monkeypatch):
    import ax_runner
    from data_pipeline import file_sha256
    from dataset_smoke import DATASET_ID
    from hpo import digest
    from study_controller import smoke_graph
    from study_plan import PLAN,manifest,plus_graph
    from test_plus_plan import inputs

    old=inputs()
    plan=dict(protocol=PLAN,phase="A+",source=digest(sorted(r["forecast_sha256"] for r in old)))
    rev="c"*40
    identity=dict(revision=rev,token=digest(dict(revision=rev,plan=plan)),dataset_id=DATASET_ID)
    plus=tmp_path/"plus"
    plus.mkdir()
    (plus/"run.json").write_text(json.dumps(dict(**identity,plan=plan)))

    def make_results(name,graph):
        by_key={}
        for k,n in graph.items():
            if "job" in n["args"]:
                j=n["args"]["job"]
                ds=j["dataset"]
                audit={"train":{"count":30},"validation":{"dataset":ds,"stage":name}}
                step=3 if j["model"]=="lstm" else 2
                by_key[k]=dict(job=j,score=float(j["candidate"][1:]),
                               best_steps=[step]*(12 if j["model"]=="lightgbm" else 1),
                               task_id=f"{name}-{k}",forecast_sha256="b"*64,identity="id",
                               stats={},commit=rev,config_hash=identity["token"],audit=audit)
            else:
                ds=n["args"]["dataset"]
                by_key[k]=dict(dataset=ds,scores={"persistence":{},"moving_average":{}},
                               audit={"dataset":ds,"stage":name})
        return by_key

    stored={}
    previous=[]
    confirmed=[]
    for name in ("smoke","A+1","A+2","A+3"):
        folder=plus/name
        (folder/"backups").mkdir(parents=True)
        graph=smoke_graph(old) if name=="smoke" else plus_graph(name,old,previous)
        (folder/"graph.json").write_text(json.dumps(graph))
        res=make_results(name,graph)
        stored[name]=res
        backup_hashes={}
        if graph:
            z=folder/"backups"/(name+".zip")
            with zipfile.ZipFile(z,"w") as f:
                f.writestr("ok","1")
            backup_hashes[name]=file_sha256(z)
        state=dict(**identity,halt=None,backup_hashes=backup_hashes,
                   jobs={k:dict(status="verified",receipt=dict(task_id=f"{name}-{k}",stage=name,key=k)) for k in graph})
        (folder/"state.json").write_text(json.dumps(state))
        if name!="smoke":
            previous=[r for r in res.values() if "job" in r]
        if name=="A+2":
            confirmed=previous

    refs=manifest(old,confirmed,previous)
    record=dict(schema="phase-plus-final-v1",**identity,checkpoints=refs,source=str(tmp_path/"orig"),plus_jobs=288)
    (plus/"checkpoint_manifest.json").write_text(json.dumps(record))

    monkeypatch.setattr(ax_runner,"git",lambda *a: "")
    monkeypatch.setattr(ax_runner,"read_phase",lambda *a: old)
    monkeypatch.setattr(ax_runner,"verify_unit",lambda path,r,payload: stored[r["stage"]][r["key"]])

    verified=ax_runner.verify_manifest(plus)
    assert len(verified["checkpoints"])==54
    assert sum(c["origin"]=="A+3" for c in verified["checkpoints"])==6
    assert sum(c["origin"]=="A4" for c in verified["checkpoints"])==48

    tampered=json.loads((plus/"A+1"/"graph.json").read_bytes())
    first_key=next(k for k,n in tampered.items() if "job" in n["args"])
    tampered[first_key]["args"]["job"]["parents"]=["tampered"]
    (plus/"A+1"/"graph.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError,match="promotion graph changed"):
        ax_runner.verify_manifest(plus)
