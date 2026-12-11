"""Offline DAG, ClearML boundary, restart and scientific parity checks."""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from graphlib import CycleError

from collect_results import json_bytes
from data_pipeline import file_sha256
from dataset_smoke import DATASET_ID
from hpo import digest, package_pins
from orchestrator import checkpoint, open_state
from post_artifacts import download, verify_payload
from post_controller import Backend, backup_stages, install, payload_for, progress, tick
from post_dag import build_graph, inventory, validate_graph
from post_forecast import PAIR
from post_policy import combine_families, run_policy
from post_review import CONFIG_HASH, SOURCE
from post_run import main
from post_worker import run_node
from test_post_pipeline import plan, source


def test_complete_dry_run_and_independent_dependencies(capsys):
    with patch("post_controller.Backend",side_effect=AssertionError("ClearML contacted")):
        main(["dry-run","--graph"])
    r=json.loads(capsys.readouterr().out)
    g=r["nodes"]
    assert (r["total"],r["by_device"],r["parallelism"])==(325,{"cpu":58,"cuda":267},18)
    assert r["initially_ready"]==247 and len(validate_graph(g))==325
    assert Counter(n["kind"] for n in g.values())==dict(baseline=8,a4_score=54,b_fit=51,b_score=72,
                                                       c_predict=116,c_fit=12,c_replay=12)
    for n in g.values():
        if n["kind"]=="c_fit":
            assert all(g[k]["args"]["day"]==4 for k in n["deps"]) and len(n["deps"])==11
        if n["kind"]=="c_replay":
            fit,*day5=n["deps"]
            assert g[fit]["args"]==n["args"] and all(g[k]["args"]["day"]==5 for k in day5)
        if n["kind"]=="b_score" and n["args"]["variant"]["study"]!="global":
            assert len(n["deps"])==1 and g[n["deps"][0]]["kind"]=="b_fit"
    with pytest.raises(CycleError):
        validate_graph({"a":{"deps":["b"]},"b":{"deps":["a"]}})
    with pytest.raises(ValueError):
        validate_graph({"a":{"deps":["missing"]}})


def test_runtime_server_expansion_and_lightgbm_placement():
    cfg=plan()
    cfg["phase_b"].update(models=["lightgbm"],local_servers={"alibaba":"all","borg":["s2"]})
    base=build_graph(cfg)
    final=build_graph(cfg,{"alibaba":["s1","s2"]})
    assert base.keys()<=final.keys()
    for k in final.keys()-base.keys():
        n=final[k]
        assert n["device"]=="cpu" and n["deps"]
    assert all(n["device"]=="cpu" for n in final.values() if n["kind"]=="b_fit")
    assert all(n["args"]["day"] in (4,5) for n in final.values() if n["kind"]=="c_predict")


def test_actual_submit_gate_before_backend_or_approval(tmp_path):
    p=plan()
    token=digest(dict(revision="sha",plan=p))
    src=tmp_path/"a"
    src.mkdir()
    state=dict(commit=SOURCE,config_hash=CONFIG_HASH,dataset_id=DATASET_ID,halt=None,jobs={},finished=["A1"])
    (src/"state.json").write_bytes(json_bytes(state))
    with patch("post_run.ROOT",tmp_path), patch("post_run.subprocess.check_output",side_effect=["sha",""]), \
         patch("post_controller.Backend",side_effect=AssertionError("ClearML contacted")):
        import yaml
        (tmp_path/"post_plan.yaml").write_text(yaml.safe_dump(p))
        with pytest.raises(ValueError,match="incomplete"):
            main(["run","--phase-a",str(src),"--approved-plan",token])
    assert not (tmp_path/"post_results").exists()


class FakeQueue:
    def __init__(self):
        self.remote={}
        self.creates=0
        self.crash=None
        self.seen_previous=[]
    def submit_node(self,attempt,payload,previous,persist):
        name=attempt["name"]
        if name not in self.remote:
            self.creates+=1
            self.remote[name]=["id"+str(self.creates),"created",""]
        r=self.remote[name]
        if self.crash=="created":
            self.crash=None
            raise ConnectionError("connection reset")
        attempt["id"]=r[0]
        persist()
        if r[1]=="created":
            r[1]="queued"
        self.seen_previous.append(previous)
        if self.crash=="enqueued":
            self.crash=None
            raise ConnectionError("connection reset")
        return r[1]
    def statuses(self,ids):
        return {i:(s,reason) for i,s,reason in self.remote.values() if i in ids}
    def collect_node(self,root,key,tid,payload):
        return dict(task_id=tid,files={},identity=digest(payload))
    def failure(self,tid,reason):
        return reason
    def finish(self,tid,status="completed",reason=""):
        v=next(r for r in self.remote.values() if r[0]==tid)
        v[1:]=[status,reason]


def scheduler_fixture(root,count=26):
    cfg=plan()
    identity=dict(revision="commit",dataset_id=DATASET_ID,token=digest(dict(revision="commit",plan=cfg)))
    n=lambda i:dict(kind="baseline",device="cpu",deps=[],args=dict(dataset=str(i),stage="A4"))
    g={str(i):n(i) for i in range(count)}
    g["child"]=dict(n(count),deps=["0"])
    state=open_state(root,identity)
    install(g,state)
    checkpoint(root,state)
    return cfg,identity,g,state


@pytest.mark.parametrize("where",["created","enqueued"])
def test_crash_reconcile_ready_child_and_parallel_ceiling(tmp_path,where):
    cfg,identity,g,s=scheduler_fixture(tmp_path)
    q=FakeQueue()
    q.crash=where
    def advance(s):
        return tick(tmp_path,s,g,cfg,({},{},{}),q,18)
    with pytest.raises(ConnectionError):
        advance(s)
    s=open_state(tmp_path,identity)
    advance(s)
    assert q.creates==18 and s["jobs"]["child"]["status"]=="pending"
    q.finish(s["jobs"]["0"]["attempts"][-1]["id"])
    advance(s)
    assert q.creates==19 and s["jobs"]["child"]["status"]=="queued"
    for _ in range(4):
        for _,r in q.remote.items():
            if r[1]=="queued":
                q.finish(r[0])
        outcome=advance(s)
    assert outcome=="complete" and q.creates==len(g)


def test_retry_backoff_resume_ids_and_failure_halts_descendants(tmp_path):
    cfg,identity,g,s=scheduler_fixture(tmp_path,1)
    q=FakeQueue()
    def advance(now):
        return tick(tmp_path,s,g,cfg,({},{},{}),q,18,now=now)
    advance(0)
    q.finish("id1","failed","worker lost")
    advance(1)
    assert s["jobs"]["0"]["status"]=="pending" and q.creates==1
    s=open_state(tmp_path,identity)
    advance(92)
    assert q.seen_previous[-1]==["id1"] and q.creates==2
    q.finish("id2","failed","ValueError: wrong cohort")
    assert advance(95)=="halted" and s["jobs"]["child"]["status"]=="pending"


class Artifact:
    def __init__(self,path):
        self.path=path
        self.hash=file_sha256(path)
        self.downloads=0
    def get_local_copy(self,*,extract_archive,raise_on_error):
        assert not extract_archive and raise_on_error
        self.downloads+=1
        return str(self.path)


def test_artifact_transfer_collect_and_backup(tmp_path):
    cfg=plan()
    g=build_graph(cfg)
    k,n=next((k,n) for k,n in g.items() if n["kind"]=="c_predict" and n["args"]["model"]=="persistence")
    token=digest(dict(revision="rev",plan=cfg))
    state=open_state(tmp_path,dict(revision="rev",token=token,dataset_id=DATASET_ID))
    graph={k:n}
    install(graph,state)
    payload=payload_for(k,g,state,cfg,({},{},{}))
    verify_payload(payload,"rev")
    with pytest.raises(ValueError,match="commit"):
        verify_payload(payload,"wrong")
    art={}
    for key,raw in (("predictions",b"simulated bulk data"),("result",json_bytes(dict(model="persistence",
                    day=n["args"]["day"],cohort="0"*64,profile=dict(windows=1))))):
        path=tmp_path/key
        path.write_bytes(raw)
        art[key]=Artifact(path)
    r=dict(task_id="t",files={k:a.hash for k,a in art.items()},identity=digest(payload),dataset_id=DATASET_ID,
           device="cpu",worker="lab",packages=package_pins())
    path=tmp_path/"receipt"
    path.write_bytes(json_bytes(r))
    art["receipt"]=Artifact(path)
    task=SimpleNamespace(id="t",artifacts=art)
    backend=Backend.__new__(Backend)
    with patch.object(backend,"get",return_value=task):
        assert backend.collect_node(tmp_path,k,"t",payload)==r
        assert art["predictions"].downloads==0
        assert download(task,"predictions",r["files"]["predictions"]).read_bytes()==b"simulated bulk data"
        art["predictions"].path.write_bytes(b"corrupt")
        with pytest.raises(ValueError,match="checksum"):
            download(task,"predictions",r["files"]["predictions"])
        art["predictions"].hash="0"*64
        with pytest.raises(ValueError,match="checksum"):
            backend.collect_node(tmp_path,k,"t",payload)
    state["jobs"][k].update(receipt=r,status="verified")
    backup_stages(tmp_path,state,graph)
    progress(tmp_path,state,graph)
    assert file_sha256(tmp_path/"backups/C.zip")==state["backup_hashes"]["C"]
    assert json.loads((tmp_path/"progress.json").read_bytes())["counts"]["c_predict"]=={"verified":1}


def test_worker_policy_parity_and_remote_fit_score_checkpoint(tmp_path):
    torch.set_num_threads(1)
    cfg=plan()
    seed=cfg["phase_b"]["seeds"][0]
    cfg["phase_b"].update(seeds=[seed],histories=[24])
    cfg["phase_c"].update(experts=["persistence","moving_average"],seeds=[seed],rounds=1,threads=1)
    ds="alibaba"
    data=tmp_path/ds
    source(data,ds)
    g=build_graph(cfg)
    files,results={},{}
    def artifact(tid,name,sha):
        path=files[tid,name]
        assert file_sha256(path)==sha
        return path
    def work(key,node,anchor=None,recovery=None,save=None):
        node=dict(node,device="cpu")
        folder=tmp_path/key
        folder.mkdir(exist_ok=True)
        parents={k:dict(task_id=k,files={n:file_sha256(p) for (t,n),p in files.items() if t==k})
                 for k in node["deps"]}
        payload=dict(node=node,plan=cfg,parents=parents,binding={"anchor":anchor} if anchor else {})
        result=run_node(payload,folder,lambda name:data,artifact,results.__getitem__,recovery,save)
        for name,f in (("routers","routers.zip"),("predictions","predictions.npy"),("forecast","forecast.pt")):
            if (folder/f).is_file():
                files[key,name]=folder/f
        results[key]=result
        return result
    replay=[]
    for k in validate_graph(g):
        n=g[k]
        if not n["kind"].startswith("c_") or n["args"]["dataset"]!=ds:
            continue
        r=work(k,n)
        if n["kind"]=="c_replay":
            replay.append(r)
    combined=combine_families(replay)
    local=run_policy(data,{},cfg["phase_c"],"cpu",cfg["inference_batch"],tmp_path)
    for field in ("allocation","forecast","coverage","train_coverage"):
        assert combined[field]==local[field]
    k,n=next((k,n) for k,n in g.items() if n["kind"]=="b_fit" and n["args"]["dataset"]==ds
             and n["args"]["variant"]["study"]=="univariate")
    j=dict(model="lstm",history=24,horizon=6,inputs=PAIR,targets=PAIR,seed=seed,sample_seed=11,
           params=dict(hidden=4,layers=1,lr=.001,batch=128,dropout=0),fixed_steps=[2])
    anchor=dict(job=j,sha256="f"*64,task_id="a4")
    resume=tmp_path/"checkpoint.pt"
    def interrupt(state):
        torch.save(state,resume)
        raise ConnectionError("worker lost")
    with pytest.raises(ConnectionError):
        work(k,n,anchor,save=interrupt)
    cost=work(k,n,anchor,torch.load(resume,weights_only=True))
    first={k:v.clone() for k,v in torch.load(files[k,"forecast"],weights_only=True)["state_dict"].items()}
    assert len(cost["trace"])==2
    work(k,n,anchor)
    for name,v in torch.load(files[k,"forecast"],weights_only=True)["state_dict"].items():
        torch.testing.assert_close(v,first[name],rtol=0,atol=0)
    sk,sn=next((sk,sn) for sk,sn in g.items() if sn["kind"]=="b_score" and sn["deps"]==[k])
    scored=work(sk,sn,anchor)
    assert scored["days"]==[5] and scored["count"] and scored["metrics"]["cpu_mean"]["mae_by_horizon"]



def test_once_approved_resume_checks_the_same_source(tmp_path):
    import yaml
    p=plan()
    revision="123"
    token=digest(dict(revision=revision,plan=p))
    src=tmp_path/"immutable"
    src.mkdir()
    (tmp_path/"post_plan.yaml").write_text(yaml.safe_dump(p))
    def git(args,**kwargs):
        return {"rev-parse":revision,"branch":"post-phase-a","status":""}[args[3]]
    with patch("post_run.ROOT",tmp_path),patch("post_run.subprocess.check_output",side_effect=git), \
         patch("post_run.read_phase",return_value=[]) as verify,patch("post_controller.run") as launch:
        main(["run","--phase-a",str(src),"--approved-plan",token])
        main(["resume"])
        assert verify.call_count==2 and all(c.args==(src.resolve(),True) for c in verify.call_args_list)
        assert launch.call_count==2 and launch.call_args_list[0]==launch.call_args_list[1]
        with pytest.raises(ValueError,match="source path"):
            main(["resume","--phase-a",str(tmp_path)])
        assert launch.call_count==2


def test_clearml_reconcile_exact_name_pinned_script_and_payload():
    from unittest.mock import MagicMock
    backend=Backend.__new__(Backend)
    backend.commit="a"*40
    backend.cfg=dict(project="6D-PVEOverload/Post-A",repository="repo",branch="post-phase-a")
    backend.queue_id="lab"
    api=backend.Task=MagicMock()
    t=api.create.return_value
    t.id,t.name="id","post-exact-r1"
    t.data.script=SimpleNamespace(repository="repo",version_num=backend.commit,entry_point="post_worker.py",diff="")
    t.get_status.side_effect=["created","queued","queued"]
    api.get_tasks.return_value=[]
    api.get_task.return_value=t
    att=dict(name=t.name,id=None,requirements="requirements_v2.txt")
    payload={"worker":"spec"}
    assert backend.submit_node(att,payload,[],lambda:None)=="queued"
    assert api.create.call_args.kwargs["commit"]==backend.commit
    assert api.enqueue.call_args.kwargs["queue_id"]=="lab"
    t.get_parameters.return_value=t.set_parameters.call_args.args[0]
    # Reconcile a server-side successful create even if the local ID write was lost.
    api.get_tasks.return_value=[t]
    att["id"]=None
    backend.submit_node(att,payload,[],lambda:None)
    assert api.get_tasks.call_args.kwargs["task_name"]=="^post\\-exact\\-r1$"
    assert att["id"]==t.id and api.create.call_count==api.enqueue.call_count==1
    with pytest.raises(ValueError,match="parameter mismatch"):
        backend.submit_node(att,{"worker":"changed"},[],lambda:None)


@pytest.mark.parametrize("family",["router","allocation"])
def test_policy_booster_resume_avoids_duplicate_fit(tmp_path,family):
    import lightgbm as lgb
    from model2_pilot import load_arrays
    from post_policy import cohort,fit_policy
    from unittest.mock import Mock
    cfg=dict(experts=["persistence","moving_average"],rounds=1,threads=1)
    src=tmp_path/"borg"
    source(src,"borg")
    args=cohort(load_arrays(src),4,cfg["experts"],{},"cpu",32)
    saved=[]
    def interrupt(state):
        saved.append(state)
        raise ConnectionError("worker lost")
    with pytest.raises(ConnectionError):
        fit_policy(cfg,tmp_path,*args,family=family,save=interrupt)
    assert len(saved[0]["training_state"])==1
    original=Mock(wraps=lgb.train)
    with patch.object(lgb,"train",original):
        r=fit_policy(cfg,tmp_path,*args,family=family,recovery=saved[0])
    assert original.call_count==(5 if family=="router" else 7)
    assert r["training_seconds"]>=saved[0]["seconds"] and r["leaf_values"]>0



def test_full_default_dag_simulated_to_completion_with_restart(tmp_path):
    cfg=plan()
    graph=build_graph(cfg)
    identity=dict(revision="rev",dataset_id=DATASET_ID,token=digest(dict(revision="rev",plan=cfg)))
    state=open_state(tmp_path,identity)
    install(graph,state)
    q=FakeQueue()
    anchors,cohorts={},{}
    for n in graph.values():
        a=n["args"]
        if a.get("seed") is not None and "model" in a:
            anchors[a["dataset"],a["model"],a["seed"]]=dict(task_id="phase-a",sha256="1"*64)
        if n["kind"]=="baseline":
            cohorts[a["dataset"],a["stage"]]={}
    sources=(anchors,cohorts,{})
    peak=0
    with patch("post_controller.checkpoint"):
        for cycle in range(150):
            outcome=tick(tmp_path,state,graph,cfg,sources,q,18)
            active=[r[0] for r in q.remote.values() if r[1]=="queued"]
            peak=max(peak,len(active))
            if outcome=="complete":
                break
            assert 0<len(active)<=18
            for tid in active[::2]:
                q.finish(tid)
            if cycle==8:
                checkpoint(tmp_path,state)
                state=open_state(tmp_path,identity)
    assert outcome=="complete" and peak==18 and q.creates==len(graph)==325
    assert all(len(e["attempts"])==1 for e in state["jobs"].values())


def test_baseline_and_a4_worker_use_direct_artifact_and_same_origins(tmp_path):
    from post_forecast import train_variant
    torch.set_num_threads(1)
    cfg=plan()
    graph=build_graph(cfg)
    ds="borg"
    data=tmp_path/ds
    d=source(data,ds)
    n=next(n for n in graph.values() if n["kind"]=="a4_score" and
           (n["args"]["dataset"],n["args"]["model"])==(ds,"lightgbm"))
    j=dict(model="lightgbm",dataset=ds,seed=n["args"]["seed"],history=24,horizon=6,inputs=PAIR,targets=PAIR,
           fixed_steps=[1]*12,params=dict(leaves=5,min_data=8,max_bin=63,lr=.08),sample_seed=13,tree_threads=1)
    train_variant(j,[d],torch.device("cpu"),tmp_path)
    ck=tmp_path/"forecast.pt"
    ref=dict(task_id="a4-source",sha256=file_sha256(ck),job=j)
    calls=[]
    def fetch(tid,name,sha):
        calls.append((tid,name,sha))
        assert (tid,name,sha)==("a4-source","forecast",file_sha256(ck))
        return ck
    def worker(node,bound):
        return run_node(dict(plan=cfg,node=node,binding=bound,parents={}),tmp_path,lambda _:data,fetch,{}.__getitem__)
    score=worker(n,dict(anchor=ref))
    base=next(n for n in graph.values() if n["kind"]=="baseline" and n["args"]==dict(dataset=ds,stage="A4"))
    baselines=worker(base,{})
    assert len(calls)==1 and score["tree_leaf_values"]>0 and score["days"]==[5]
    assert all((r["cohort"],r["count"])==(score["cohort"],score["count"]) for r in baselines)
