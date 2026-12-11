"""Verify the entire promotion chain before releasing forecast and analysis jobs."""
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

from collect_results import atomic_bytes,json_bytes,require
from data_pipeline import file_sha256
from dataset_smoke import DATASET_ID
from hpo import digest
from orchestrator import git
from post_controller import payload_for,verify_unit
from post_review import read_phase
from study_controller import ROOT,SOURCES,check_cohorts,freeze,session,smoke_graph,stage
from study_plan import PLAN,SEEDS,add,ax_graph,manifest,plus_graph


def verify_manifest(root):
    frozen=json.loads((root/"checkpoint_manifest.json").read_bytes())
    run=json.loads((root/"run.json").read_bytes())
    identity={k:run[k] for k in ("revision","token","dataset_id")}
    require(all(frozen[k]==v for k,v in identity.items()) and frozen["schema"]=="phase-plus-final-v1"
            and run["token"]==digest(dict(revision=run["revision"],plan=run["plan"]))
            and run["dataset_id"]==DATASET_ID and run["plan"]["protocol"]==PLAN,"Invalid A+ manifest origin")
    git("merge-base","--is-ancestor",run["revision"],"HEAD")
    original=read_phase(Path(frozen["source"]),True)
    require(run["plan"]["source"]==digest(sorted(r["forecast_sha256"] for r in original)),"Wrong original run")
    previous=[]
    for name in ("smoke","A+1","A+2","A+3"):
        folder=root/name
        graph=smoke_graph(original) if name=="smoke" else plus_graph(name,original,previous)
        require(json.loads((folder/"graph.json").read_bytes())==graph,"A+ promotion graph changed")
        state=json.loads((folder/"state.json").read_bytes())
        require(all(state[k]==v for k,v in identity.items()) and not state["halt"] and
                set(state["jobs"])==set(graph),"A+ stage state mismatch")
        results={}
        for k,e in state["jobs"].items():
            require(e["status"]=="verified","A+ stage incomplete")
            results[k]=verify_unit(folder/"units"/k,e["receipt"],payload_for(k,graph,state,run["plan"],SOURCES))
        if graph:
            require(file_sha256(folder/"backups"/(name+".zip"))==state["backup_hashes"][name],"A+ backup mismatch")
        if name!="smoke":
            check_cohorts(results)
            previous=[r for r in results.values() if "job" in r]
        if name=="A+2":
            confirmed=previous
    require(manifest(original,confirmed,previous)==frozen["checkpoints"],"Frozen checkpoints differ")
    return frozen


def run(output):
    plus=output/"plus"
    root=output/"ax"
    root.mkdir(parents=True,exist_ok=True)
    while not (plus/"checkpoint_manifest.json").is_file():
        for file in plus.glob("*/state.json"):
            state=json.loads(file.read_bytes())
            if state.get("halt"):
                atomic_bytes(root/"waiting.json",json_bytes(dict(status="upstream_halted",reason=state["halt"])))
                raise RuntimeError(state["halt"])
        atomic_bytes(root/"waiting.json",json_bytes(dict(status="waiting_for_A+",manifest=str(plus/"checkpoint_manifest.json"))))
        time.sleep(30)
    frozen=verify_manifest(plus)
    refs={(r["job"]["dataset"],r["job"]["model"],r["job"]["seed"]):r for r in frozen["checkpoints"]}
    plan=dict(protocol=PLAN,phase="A-X",manifest_sha256=file_sha256(plus/"checkpoint_manifest.json"))
    identity,backend=session(root,plan)
    atomic_bytes(root/"waiting.json",json_bytes(dict(status="running",**identity)))
    smoke={}
    names=("lstm","transformer","tsmixer","patchtst","itransformer","nlinear")
    add(smoke,"ax_smoke","cuda",dataset="alibaba",refs=[refs["alibaba",m,SEEDS[0]] for m in names])
    stage(root,"smoke",smoke,identity,plan,backend)
    graph=ax_graph(refs)
    results=stage(root,"evaluation",graph,identity,plan,backend)
    from bc_from_plus import proposal
    from ax_report import publish
    bc=proposal(frozen,plan["manifest_sha256"],identity,results,graph)
    folder=root/"evaluation"
    meta=dict(**identity,protocol=PLAN,checkpoint_manifest_sha256=plan["manifest_sha256"],
              plus_revision=frozen["revision"],plus_jobs=frozen["plus_jobs"],checkpoints=frozen["checkpoints"],
              a4_reused=sum(r["origin"]=="A4" for r in refs.values()),ax_native_reused=len(refs),
              tasks=json.loads((folder/"state.json").read_bytes())["jobs"])
    final=root/"published"
    if not final.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest=Path(tmp)/"published"
            publish(dest,folder,graph,results,meta,bc)
            dest.rename(final)
    published=json.loads((final/"experiment_manifest.json").read_bytes())
    require(all(published[k]==v for k,v in meta.items() if k!="files"),"Published run identity differs")
    for name,sha in published["files"].items():
        require(file_sha256(final/name)==sha,"Published checksum mismatch")
    target=root/"backup.zip"
    if not target.exists():
        tmp=target.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for base in (plus,root):
                for f in base.rglob("*"):
                    if f.is_file() and (f.parent==final or final in f.parents or "backups" in f.parts or
                                        f.name in ("state.json","graph.json","run.json","checkpoint_manifest.json")):
                        z.write(f,f.relative_to(output))
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None,"Final backup failed")
        os.replace(tmp,target)
    freeze(root,"backup_receipt.json",dict(sha256=file_sha256(target),manifest=file_sha256(final/"experiment_manifest.json")))
    atomic_bytes(root/"waiting.json",json_bytes(dict(status="complete",published=str(final))))
    print("A-X complete",final,"B/C awaiting approval",flush=True)
