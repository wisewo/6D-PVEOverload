"""Prepare the approval-bound B/C graph from the verified A+ checkpoint manifest."""
import argparse
import io
import json
import math
from pathlib import Path
import zipfile

import torch
import yaml
from filelock import FileLock

from collect_results import json_bytes,require
from data_v2 import PhaseData
from data_pipeline import file_sha256
from hpo import digest
from model_registry import load_forecast
from post_dag import build_graph, inventory, validate_graph
from post_forecast import day5,train_variant,variant_job
from post_worker import forecast_result
from study_plan import DOMAINS,PLAN,SEEDS,add
from study_controller import ROOT,freeze,session,stage


def graph_for(plan):
    # Standard DAG supplies the common 48-step cohort, policy dependencies and placements.
    graph={}
    for k,n in build_graph(plan).items():
        kind,a=n["kind"],n["args"]
        if not kind.startswith(("b_","c_")):
            continue
        if a.get("variant",{}).get("server") is not None or a.get("server") is not None:
            continue
        graph[k]=n
        if kind=="b_fit" and a["variant"]["study"]=="pooled":
            v=dict(a["variant"],study="pooled_matched")
            args=dict(a,variant=v)
            key=add(graph,"bc_pool","cuda",**args)
            for ds in v["sources"]:
                add(graph,"b_score","cuda",[key],**args,target=ds,server=None,study="pooled_matched")
    for ds in DOMAINS:
        servers=plan["eligible"][ds]
        for model in ("lstm","tsmixer"):
            for seed in SEEDS:
                for start in range(0,len(servers),plan["servers_per_job"]):
                    add(graph,"bc_local","cuda",dataset=ds,model=model,seed=seed,
                        servers=servers[start:start+plan["servers_per_job"]])
    validate_graph(graph)
    return graph


def proposal(frozen,manifest_sha,identity,results,graph):
    plan=yaml.safe_load((ROOT/"post_plan.yaml").read_text(encoding="utf-8"))
    plan["phase_b"]["local_servers"]="all"
    plan["phase_b"]["models"]=["lstm","patchtst","itransformer","tsmixer"]
    catalogs={n["args"]["dataset"]:results[k]["eligible_servers"] for k,n in graph.items() if n["kind"]=="ax_features"}
    plan.update(protocol=PLAN,phase="B/C",manifest_sha256=manifest_sha,ax_token=identity["token"],
                eligible=catalogs,servers_per_job=8)
    plan["execution"].update(branch=PLAN["branch"],project=PLAN["project"])
    graph=graph_for(plan)
    b=sum(n["kind"].startswith(("b_","bc_")) for n in graph.values())
    c=len(graph)-b
    return dict(plan=plan,revision=identity["revision"],approval_digest=digest(dict(revision=identity["revision"],plan=plan)),
                inventory=inventory(graph),phase_b=b,phase_c=c,delta_b=b-123,delta_c=c-140,
                checkpoint_count=len(frozen["checkpoints"]),status="awaiting separate B/C approval")


def worker(payload,work,caches,artifact,recovery,save):
    n=payload["node"]
    a=n["args"]
    ref=payload["binding"]["anchor"]
    j=ref["job"]
    device=torch.device("cuda")
    if n["kind"]=="bc_pool":
        v=a["variant"]
        job=variant_job(j,v)
        cap=ref["train_count"]
        _,cost=train_variant(job,[PhaseData(caches(ds)) for ds in v["sources"]],device,work,recovery,save,
                             caps=[cap//2,cap-cap//2])
        require(cost["train_count"]==cap,"Pooled budget mismatch")
        return cost
    require(n["kind"]=="bc_local","Unknown server experiment")
    ds=a["dataset"]
    batch=payload["plan"]["inference_batch"]
    common=max(payload["plan"]["phase_b"]["histories"])
    global_net=load_forecast(artifact(ref["task_id"],"forecast",ref["sha256"]),device)
    state=recovery or dict(completed=[],models=[],current=None)
    # Each archive contains at most eight models. Persist completed servers and the active epoch.
    for server in a["servers"][len(state["completed"]):]:
        d=PhaseData(caches(ds),server)
        def snapshot(current):
            save(dict(state,current=current))
        net,cost=train_variant(dict(j,training_server=server),[d],device,work,state["current"],snapshot)
        view=day5(d,j,common)
        rows=[]
        for label,net_,count,profile in (("local",net,cost["train_count"],cost),
                                         ("global_on_local",global_net,ref["train_count"],{})):
            row=forecast_result(net_,view,j,device,batch,ds,label,ds,server,profile or None)
            row.update(train_count=count,updates=j["fixed_steps"][0]*math.ceil(count/j["params"]["batch"]))
            rows.append(row)
        state["completed"].append(rows)
        state["models"].append((work/"forecast.pt").read_bytes())
        state["current"]=None
        save(state)
    with zipfile.ZipFile(work/"locals.zip","w",zipfile.ZIP_DEFLATED) as z:
        for i,raw in enumerate(state["models"]):
            z.writestr(f"server-{i}.pt",raw)
        z.writestr("servers.json",json_bytes(a["servers"]))
    return dict(servers=a["servers"],rows=state["completed"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"study_results")
    parser.add_argument("--approved-plan",required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    final=output/"ax"/"published"
    record=json.loads((final/"phase_bc_plan.json").read_bytes())
    plan=record["plan"]
    from orchestrator import git
    require(record["revision"]==git("rev-parse","HEAD") and
            args.approved_plan==record["approval_digest"]==digest(dict(revision=record["revision"],plan=plan)),
            "Separate B/C approval must match the frozen plan digest")
    from ax_runner import verify_manifest
    published=json.loads((final/"experiment_manifest.json").read_bytes())
    require(file_sha256(final/"phase_bc_plan.json")==published["files"]["phase_bc_plan.json"]
            and published["token"]==plan["ax_token"] and
            file_sha256(output/"plus"/"checkpoint_manifest.json")==plan["manifest_sha256"],"Approval lineage differs")
    frozen=verify_manifest(output/"plus")
    refs={(r["job"]["dataset"],r["job"]["model"],r["job"]["seed"]):r for r in frozen["checkpoints"]}
    root=output/"bc"/args.approved_plan
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(output/"bc.lock",timeout=0):
        freeze(root,"approval.json",record)
        identity,backend=session(root,plan)
        stage(root,"approved",graph_for(plan),identity,plan,backend,sources=(refs,{},{}))


if __name__=="__main__":
    main()
