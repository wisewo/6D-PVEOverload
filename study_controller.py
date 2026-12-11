"""Verified stage barriers over the existing restartable ClearML scheduler."""
import argparse
import json
import time
from pathlib import Path

from filelock import FileLock

from collect_results import atomic_bytes, json_bytes, require
from data_pipeline import file_sha256
from dataset_smoke import DATASET_ID
from hpo import canonical, digest, load_config
from orchestrator import checkpoint, git, open_state, transient
from post_controller import Backend, backup_stages, install, payload_for, progress, tick, verify_unit
from post_dag import inventory, placement
from post_review import read_phase
from study_plan import BRANCH, PLAN, PROJECT, SEEDS, add, anchors, ax_graph, manifest, plus_graph

ROOT = Path(__file__).resolve().parent
SOURCES = ({},{},{})
ORDER = ("plus_smoke","plus_baseline","plus_search","plus_confirm","plus_refit",
         "ax_smoke","ax_features","ax_train","ax_predict","ax_analysis")


class StudyBackend(Backend):
    def submit_node(self,attempt,payload,previous,persist):
        params = {"Post/payload":canonical(payload),"Post/identity":digest(payload),"Post/previous":canonical(previous)}
        return self.reconcile_script(attempt,"study_worker.py",params,persist)


def freeze(root,name,value):
    dest = root/name
    if dest.exists():
        require(json.loads(dest.read_bytes())==value,"Frozen artifact changed: "+name)
    else:
        atomic_bytes(dest,json_bytes(value))
    return dest


def stage(root,name,graph,identity,plan,backend,sources=SOURCES):
    folder = root/name
    folder.mkdir(exist_ok=True,parents=True)
    freeze(folder,"graph.json",graph)
    state = open_state(folder,identity)
    install(graph,state)
    for k,e in state["jobs"].items():
        if e["status"]=="verified":
            verify_unit(folder/"units"/k,e["receipt"],payload_for(k,graph,state,plan,sources))
    for label,sha in state.get("backup_hashes",{}).items():
        require(file_sha256(folder/"backups"/(label+".zip"))==sha,"Damaged stage backup")
    priority=tuple(dict.fromkeys((*ORDER,*(n["kind"] for n in graph.values()))))
    check_at = 0
    while any(e["status"]!="verified" for e in state["jobs"].values()):
        require(not state["halt"],str(state["halt"]))
        try:
            if time.monotonic()>=check_at:
                state["preflight"]=backend.preflight()
                check_at=time.monotonic()+300
            status=tick(folder,state,graph,plan,sources,backend,min(18,len(state["preflight"]["workers"])),priority=priority)
        except Exception as exc:
            if not transient(str(exc)) and str(exc)!="No workers listening on the lab queue":
                raise
            print("Retrying",type(exc).__name__,flush=True)
            time.sleep(30)
            continue
        progress(folder,state,graph)
        if name=="evaluation":
            backup_stages(folder,state,graph,{n["kind"]:n["kind"] for n in graph.values()})
        if status=="halted":
            raise RuntimeError(state["halt"])
        if status!="complete":
            time.sleep(load_config()["poll_seconds"])
    checkpoint(folder,state)
    backup_stages(folder,state,graph,{n["kind"]:name for n in graph.values()})
    return {k:json.loads((folder/"units"/k/"result.json").read_bytes()) for k in graph}


def check_cohorts(results):
    sigs = {}
    for r in results.values():
        if "job" not in r:
            continue
        ds = r["job"]["dataset"]
        require(sigs.setdefault(ds,r["audit"])==r["audit"],"Paired HPO cohorts differ")
    for r in results.values():
        if "scores" in r:
            require((r["audit"]==sigs[r["dataset"]]["validation"] if "dataset" in r else any(r["audit"]==s["validation"] for s in sigs.values())),"Day 3 baseline cohort mismatch")


def smoke_graph(original):
    graph={}
    old=anchors(original)
    for ds,m in (("alibaba","lstm"),("borg","lightgbm")):
        base=old[ds,m,SEEDS[0]]["job"]
        j=dict(base,stage="A+smoke",fit_days=[1,2],val_days=[3],train_cap=512,val_cap=128,
               max_steps=1 if m=="lstm" else 2,fixed_steps=None)
        add(graph,"plus_smoke",placement(m),dataset=ds,job=j)
    return graph


def session(root,plan):
    rev = git("rev-parse","HEAD")
    require(not git("status","--porcelain") and git("branch","--show-current")==BRANCH,
            "Launch requires the clean dedicated study branch")
    remote=git("ls-remote","--heads","origin",BRANCH).split()
    require(remote and remote[0]==rev,"Worker branch is not at the controller revision")
    if (root/"run.json").exists():
        pinned=json.loads((root/"run.json").read_bytes())["revision"]
        git("merge-base","--is-ancestor",pinned,rev)
        rev=pinned
    token=digest(dict(revision=rev,plan=plan))
    identity=dict(revision=rev,token=token,dataset_id=DATASET_ID)
    root.mkdir(parents=True,exist_ok=True)
    freeze(root,"run.json",dict(**identity,plan=plan))
    cfg=dict(load_config(),branch=BRANCH,project=PROJECT)
    return identity,StudyBackend(cfg,rev)


def plus(root,source):
    original=read_phase(source,True)
    plan=dict(protocol=PLAN,phase="A+",source=digest(sorted(r["forecast_sha256"] for r in original)))
    identity,backend=session(root,plan)
    stage(root,"smoke",smoke_graph(original),identity,plan,backend)
    previous=[]
    for name in ("A+1","A+2","A+3"):
        graph=plus_graph(name,original,previous)
        result=stage(root,name,graph,identity,plan,backend)
        check_cohorts(result)
        if name=="A+2":
            confirmed=[r for r in result.values() if "job" in r]
        previous=[r for r in result.values() if "job" in r]
    refs=manifest(original,confirmed,previous)
    record=dict(schema="phase-plus-final-v1",**identity,checkpoints=refs,source=str(source),
                plus_jobs=sum(len(json.loads((root/name/"graph.json").read_bytes()))
                              for name in ("A+1","A+2","A+3"))-4)
    freeze(root,"checkpoint_manifest.json",record)
    print("A+ complete",len(refs),"checkpoints",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["dry-run","plus","ax","all"])
    parser.add_argument("--phase-a",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"study_results")
    args=parser.parse_args()
    if args.action=="dry-run":
        refs={(ds,m,s):{} for ds in ("alibaba","borg") for m in load_config()["models"] for s in SEEDS}
        print(json.dumps(dict(plus_training=[288,378],plus_smoke=2,plus_baselines=4,
                              x1_conditions=60,ax=inventory(ax_graph(refs)),ax_smoke=1,parallelism=18),indent=2))
        return
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if args.action in ("plus","all"):
        require(args.phase_a is not None,"Phase A run required")
        with FileLock(output/"plus.lock",timeout=0):
            plus(output/"plus",args.phase_a.resolve())
    if args.action in ("ax","all"):
        from ax_runner import run
        with FileLock(output/"ax.lock",timeout=0):
            run(output)


if __name__=="__main__":
    main()
