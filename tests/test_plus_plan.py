from collections import Counter
from copy import deepcopy
import pytest
from hpo import candidates, load_config
from study_plan import DOMAINS, LEARNED, SEEDS, manifest, plus_graph, ax_graph, NORM
from study_controller import smoke_graph


def inputs():
    original=[]
    cfg=load_config()
    for ds in DOMAINS:
        for m in LEARNED:
            for seed in SEEDS:
                steps=[2]*(12 if m=="lightgbm" else 1)
                j=dict(stage="A4",dataset=ds,model=m,seed=seed,params=candidates(cfg,m)["c00"],
                       candidate="c00",fit_days=[1,2,3],val_days=[],parents=["old"],train_cap=None)
                original.append(dict(job=j,task_id=f"{ds}{m}{seed}",forecast_sha256="a"*64,
                            identity="id",stats={},commit="old",config_hash="old",best_steps=steps,
                            audit={"train":{"count":30}}))
    return original


def reports(graph):
    return [dict(job=j,score=float(j["candidate"][1:]),best_steps=[2]*(12 if j["model"]=="lightgbm" else 1),
                 task_id=k) for k,n in graph.items() if (j:=n["args"].get("job"))]


def test_promotion_deduplication_and_full_reuse():
    old=inputs()
    search=plus_graph("A+1",old)
    assert len(smoke_graph(old))==2 and len(search)==218
    first=reports(search)
    assert all(r["job"]["fit_days"]==[1,2] and r["job"]["val_days"]==[3] for r in first)
    confirm=plus_graph("A+2",old,first)
    assert len(confirm)==74 and all(r["job"]["train_cap"] is None for r in reports(confirm))
    final=reports(confirm)
    assert not plus_graph("A+3",old,final)
    assert all(r["origin"]=="A4" for r in manifest(old,final,[]))
    for r in first:
        if r["job"]["candidate"]=="c00":
            r["score"]=20
    assert len(plus_graph("A+2",old,first))==110
    for r in final:
        r["best_steps"]=[3 for _ in r["best_steps"]]
    assert len(plus_graph("A+3",old,final))==54
    with pytest.raises(ValueError):
        manifest(old,final,[])


def test_ax_native_once_and_budget():
    refs={(r["job"]["dataset"],r["job"]["model"],r["job"]["seed"]):{} for r in inputs()}
    graph=ax_graph(refs)
    assert len([n for n in graph.values() if n["kind"]=="ax_predict" and n["args"]["model"] in NORM and
                n["args"]["variant"] in ("native","norm_toggle")])==60
    for n in graph.values():
        if n["kind"]=="ax_train":
            assert n["device"]=="cuda" and n["args"]["variant"]!="native"
