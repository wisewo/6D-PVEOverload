"""Durable, dependency-driven post-A scheduler. Heavy inputs move between ClearML workers."""
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

from filelock import FileLock

from collect_results import atomic_bytes, json_bytes, require
from data_pipeline import file_sha256
from dataset_smoke import DATASET_ID
from hpo import canonical, digest, load_config, package_pins
from orchestrator import (ACTIVE, FAILURES, TERMINAL, ClearMLBackend, checkpoint, git, open_state,
                          transient, worker_failure)
from post_artifacts import FILENAMES, download, expected_files, receipt
from post_dag import binding, build_graph, inventory
from post_report import publish
from post_policy import combine_families

STAGES = {"baseline":"Baseline","a4_score":"A4","catalog":"B","b_fit":"B","b_score":"B",
          "c_predict":"C","c_fit":"C","c_replay":"C","probe":"HPO"}
PRIORITY = ["catalog","c_fit","c_replay","b_score","c_predict","b_fit","a4_score","baseline","probe"]


def validate_execution(plan):
    ex = plan["execution"]
    require(ex["backend"]=="clearml" and ex["queue"]=="lab-poc" and ex["branch"]=="post-phase-a"
            and ex["project"]=="6D-PVEOverload/Post-A" and type(ex["parallelism"]) is int
            and 1<=ex["parallelism"]<=18,"Invalid distributed execution plan")


def payload_for(key, graph, state, plan, sources):
    node = graph[key]
    parents = {}
    for dep in node["deps"]:
        e = state["jobs"][dep]
        require(e["status"]=="verified","Unverified parent")
        r = e["receipt"]
        parents[dep] = dict(task_id=r["task_id"],files=r["files"],identity=r["identity"])
    return dict(key=key,node=node,identity={k:state[k] for k in ("token","revision","dataset_id")},
                plan=plan,binding=binding(node,sources),parents=parents)


class Backend(ClearMLBackend):
    def submit_node(self, attempt, payload, previous, persist):
        params = {"Post/payload":canonical(payload),"Post/identity":digest(payload),"Post/previous":canonical(previous)}
        return self.reconcile_script(attempt,"post_worker.py",params,persist)

    def collect_node(self, root, key, task_id, payload):
        t = self.get(task_id)
        r = receipt(t,payload)
        require(r["packages"]==package_pins() and (payload["node"]["device"]=="cpu" or r["gpu"]),
                "Worker environment differs")
        # Only collect compact results and final model archives. Intermediate predictions stay on ClearML.
        dest = root/"units"/key
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp)/"unit"
                stage.mkdir()
                for name,sha in r["files"].items():
                    if name!="predictions":
                        shutil.copyfile(download(t,name,sha),stage/FILENAMES[name])
                atomic_bytes(stage/"receipt.json",json_bytes(r))
                verify_unit(stage,r,payload)
                stage.rename(dest)
        verify_unit(dest,r,payload)
        return r


def verify_unit(path, r, payload):
    kind = payload["node"]["kind"]
    require(r["identity"]==digest(payload) and set(r["files"])==expected_files(kind)
            and json.loads((path/"receipt.json").read_bytes())==r,"Collected unit identity changed")
    for name,sha in r["files"].items():
        if name!="predictions":
            require(file_sha256(path/FILENAMES[name])==sha,"Collected artifact checksum mismatch")
    result = json.loads((path/"result.json").read_bytes())
    a = payload["node"]["args"]
    if kind in ("a4_score","baseline","b_score"):
        rows = result if kind=="baseline" else [result]
        models = ["persistence","moving_average"] if kind=="baseline" else [a["model"]]
        day = 3 if kind=="baseline" and a["stage"]!="A4" else 5
        require([r["model"] for r in rows]==models and all(r["dataset"]==a.get("target",a["dataset"])
                and r["days"]==[day] and r["device"]==payload["node"]["device"]
                and r["study"]==a.get("stage",a.get("study","A4")) for r in rows),"Forecast result scope differs")
        for row in rows:
            require(row["seed"]==a.get("seed"),"Unexpected forecast seed")
            for metrics in row["metrics"].values():
                for metric in ("mae","rmse"):
                    h = metrics[metric+"_by_horizon"]
                    require(len(h)==6 and all(math.isfinite(v) and 0<=v<=1.00001 for v in h),
                            "Invalid horizon errors")
                    aggregate = sum(h)/6 if metric=="mae" else math.sqrt(sum(v*v for v in h)/6)
                    require(math.isclose(metrics[metric],aggregate,abs_tol=1e-7),"Invalid metric aggregation")
            require(row["count"]>=0 and len(row["cohort"])==64 and (row["count"]==0 or
                    set(row["metrics"])==set(row["targets"])),"Incomplete forecast metrics")
    elif kind=="c_predict":
        require(result["day"]==a["day"] and result["model"]==a["model"] and result["profile"]["windows"]>0
                and len(result["cohort"])==64,"Invalid prediction receipt")
    elif kind=="b_fit":
        require(result["trace"] and result["best_steps"] and result["train_count"]>0,"Incomplete Phase B fit")
    elif kind=="catalog":
        require(isinstance(result,list) and result and len(set(result))==len(result),"Invalid server catalog")
    elif kind=="c_fit":
        require(result["train_coverage"]["decision_tasks"]>0 and result["leaf_values"]>0,"Invalid router bundle")
    elif kind=="c_replay":
        require((result["dataset"],result["seed"],result["fit_day"],result["eval_day"])==(a["dataset"],a["seed"],4,5)
                and result["experts"]==payload["plan"]["phase_c"]["experts"] and result["family"]==a["family"]
                and ("oracle-mae" in result["forecast"] if a["family"]=="router" else "allocation-cost-9" in result["allocation"]),"Invalid Day 5 policy report")
    elif kind=="probe":
        require(result["train"]["days"]==[1,2] and result["validation"]["days"]==[3],"Invalid probe split")
    elif kind.startswith(("plus_", "ax_", "bc_")):
        from study_worker import validate_result
        validate_result(kind, result, r, payload)
    elif kind.startswith("bm1_"):
        from bm1_worker import validate_result
        validate_result(kind, result, r, payload)
    return result


def install(graph, state):
    require(state["jobs"].keys()<=graph.keys(),"DAG changed on recovery")
    for key in graph:
        state["jobs"].setdefault(key,dict(status="pending",attempts=[]))


def tick(root, state, graph, plan, sources, backend, limit, now=None, priority=PRIORITY):
    now = time.time() if now is None else now
    jobs = state["jobs"]
    cfg = load_config()
    def persist():
        checkpoint(root,state)
    def submit(key):
        e = jobs[key]
        if e["status"]=="pending":
            n = len(e["attempts"])+1
            legacy = any(a.get("failure")=="pip-wheel-cache-memory" for a in e["attempts"])
            e["attempts"].append(dict(name=f"post-{state['token'][:16]}-{key}-r{n}",id=None,
                    requirements="requirements.txt" if legacy else "requirements_v2.txt"))
            e["status"]="submitting"
            persist()
        attempt = e["attempts"][-1]
        previous = [a["id"] for a in reversed(e["attempts"][:-1])]
        s = backend.submit_node(attempt,payload_for(key,graph,state,plan,sources),previous,persist)
        require(s in ACTIVE|TERMINAL|FAILURES,"Unknown reconciled status")
        e["status"] = s if s in ACTIVE else "in_progress"
        persist()

    tracked = {e["attempts"][-1]["id"]:k for k,e in jobs.items() if e["status"] in ACTIVE and e["attempts"][-1]["id"]}
    for tid,(status,reason) in backend.statuses(list(tracked)).items():
        key = tracked[tid]
        e = jobs[key]
        if status in TERMINAL:
            try:
                e["receipt"] = backend.collect_node(root,key,tid,payload_for(key,graph,state,plan,sources))
            except Exception as err:
                if transient(str(err)):
                    raise
                state["halt"] = f"{key} artifact verification failed: {err}"
                e["status"] = "failed"
            else:
                e["status"] = "verified"
        elif status in FAILURES:
            failure = worker_failure(backend.failure(tid,reason))
            e["attempts"][-1].update(failure=failure,reason=reason,status=status)
            if failure!="permanent" and len(e["attempts"])<=cfg["max_retries"] and not state["halt"]:
                e.update(status="pending",retry_after=now+cfg["retry_delay_seconds"]*len(e["attempts"]))
            else:
                e["status"]="failed"
                state["halt"] = f"{key} {status}: {reason or failure}"
        elif status in ACTIVE:
            if status==e["status"]:
                continue
            e["status"]=status
        else:
            raise ValueError(f"Unknown task status {status}")
        persist()
    if state["halt"]:
        return "halted"
    for key,e in jobs.items():
        if e["status"] in ("created","submitting"):
            submit(key)
    capacity = limit - sum(e["status"] in ACTIVE for e in jobs.values())
    ready = [key for key,n in graph.items() if jobs[key]["status"]=="pending"
             and jobs[key].get("retry_after",0)<=now and all(jobs[p]["status"]=="verified" for p in n["deps"])]
    # Release waiting consumers promptly, ahead of independent roots.
    ready.sort(key=lambda k:(not graph[k]["deps"], priority.index(graph[k]["kind"])))
    for key in ready[:max(0,capacity)]:
        submit(key)
    return "complete" if all(e["status"]=="verified" for e in jobs.values()) else "running"


def progress(root,state,graph):
    counts = {}
    for key,n in graph.items():
        counts.setdefault(n["kind"],Counter())[state["jobs"][key]["status"]]+=1
    snapshot = dict(token=state["token"],updated=time.time(),counts=counts,halt=state["halt"])
    lines = ["# Post-A ClearML progress","",f"Plan `{state['token']}`","",
             "| Work | State | Tasks |","|---|---|---:|"]
    for kind,c in counts.items():
        lines.extend(f"| {kind} | {s} | {v} |" for s,v in sorted(c.items()))
    active = []
    for key,entry in state["jobs"].items():
        if entry["status"] in ACTIVE:
            attempt = entry["attempts"][-1]
            active.append(dict(node=key,task=attempt["id"],attempt=len(entry["attempts"]),status=entry["status"]))
    snapshot["active"] = active
    if active:
        lines += ["","| Active node | ClearML Task | Attempt |","|---|---|---:|"]
        lines.extend(f"| {r['node']} | {r['task'] or 'creating'} | {r['attempt']} |" for r in active)
    if snapshot["halt"]:
        lines += ["",snapshot["halt"]]
    atomic_bytes(root/"progress.json",json_bytes(snapshot))
    atomic_bytes(root/"progress.md",("\n".join(lines)+"\n").encode())


def backup_stages(root,state,graph,stages=STAGES):
    folder = root/"backups"
    folder.mkdir(exist_ok=True)
    for label in sorted({stages[n["kind"]] for n in graph.values()}):
        keys = sorted(k for k,n in graph.items() if stages[n["kind"]]==label)
        if label in state["finished"] or any(state["jobs"][k]["status"]!="verified" for k in keys):
            continue
        name = folder/(label+".zip")
        tmp = name.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as archive:
            for control in ("approval.json","state.json"):
                if (root/control).exists():
                    archive.write(root/control,control)
            archive.writestr("manifest.json",json_bytes(dict(token=state["token"],nodes={k:graph[k] for k in keys})))
            for k in keys:
                for f in (root/"units"/k).iterdir():
                    archive.write(f,f.relative_to(root))
        with zipfile.ZipFile(tmp) as archive:
            require(archive.testzip() is None,"Stage backup failed")
        os.replace(tmp,name)
        state.setdefault("backup_hashes",{})[label]=file_sha256(name)
        state["finished"].append(label)
        checkpoint(root,state)


def run(root, plan, revision, token, analysis, sources):
    from post_dag import DOMAINS
    identity = dict(token=token,revision=revision,dataset_id=DATASET_ID)
    cfg = dict(load_config(),**{k:plan["execution"][k] for k in ("branch","project","queue","parallelism")})
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(root.parent/"distributed-controller.lock",timeout=0):
        state = open_state(root,identity)
        if state["halt"]:
            raise ValueError(state["halt"])
        catalogs = {}
        def graph_now():
            return build_graph(plan,catalogs,sources[2].values())
        graph = graph_now()
        def update_catalogs():
            for ds in DOMAINS:
                for k,n in graph.items():
                    if n["kind"]=="catalog" and n["args"]["dataset"]==ds and ds not in catalogs:
                        e = state["jobs"].get(k,{})
                        if e.get("status")=="verified":
                            catalogs[ds] = verify_unit(root/"units"/k,e["receipt"],payload_for(k,graph,state,plan,sources))
        update_catalogs()
        graph = graph_now()
        install(graph,state)
        for k,e in state["jobs"].items():
            if e["status"]=="verified":
                verify_unit(root/"units"/k,e["receipt"],payload_for(k,graph,state,plan,sources))
        for label,sha in state.get("backup_hashes",{}).items():
            require(file_sha256(root/"backups"/(label+".zip"))==sha,"Stage backup checksum mismatch")
        backend = None
        next_preflight = 0
        failures = 0
        while not all(e["status"]=="verified" for e in state["jobs"].values()):
            try:
                if backend is None:
                    remote = git("ls-remote","--heads",cfg["repository"],cfg["branch"]).split()
                    require(remote,"Remote worker branch missing")
                    if remote[0]!=revision:
                        git("fetch","--quiet",cfg["repository"],cfg["branch"])
                        git("merge-base","--is-ancestor",revision,"FETCH_HEAD")
                    backend = Backend(cfg,revision)
                if time.monotonic()>=next_preflight:
                    try:
                        state["preflight"] = backend.preflight()
                    except ValueError as exc:
                        if str(exc)=="No workers listening on the lab queue":
                            raise ConnectionError("worker lost: no lab workers currently online") from exc
                        raise
                    next_preflight = time.monotonic()+300
                    checkpoint(root,state)
                limit = min(cfg["parallelism"],len(state["preflight"]["workers"]))
                outcome = tick(root,state,graph,plan,sources,backend,limit)
                failures=0
            except Exception as exc:
                if transient(str(exc)):
                    failures+=1
                    print("CONTROLLER_RETRY",failures,type(exc).__name__,flush=True)
                    time.sleep(min(60,2**min(failures,6)))
                    continue
                if isinstance(exc,ValueError):
                    state["halt"]=f"Controller integrity check failed: {exc}"
                    checkpoint(root,state)
                    progress(root,state,graph)
                raise
            before = len(catalogs)
            update_catalogs()
            if len(catalogs)!=before:
                graph = graph_now()
                install(graph,state)
                checkpoint(root,state)
                outcome = "halted" if state["halt"] else "running"
            if outcome=="complete":
                break
            progress(root,state,graph)
            if outcome=="halted":
                raise ValueError(state["halt"])
            backup_stages(root,state,graph)
            time.sleep(cfg["poll_seconds"])
        progress(root,state,graph)
        backup_stages(root,state,graph)
        forecasts,families,probes = [],defaultdict(list),[]
        for k,n in graph.items():
            result = json.loads((root/"units"/k/"result.json").read_bytes())
            kind = n["kind"]
            if kind=="baseline":
                forecasts.extend(result)
            elif kind in ("a4_score","b_score"):
                forecasts.append(result)
            elif kind=="c_replay":
                families[result["dataset"],result["seed"]].append(result)
            elif kind=="probe":
                probes.append(result)
        publish(root,dict(revision=revision,plan=plan,dag=inventory(graph)),
                dict(analysis,paired_probes=probes),forecasts,[combine_families(parts) for parts in families.values()])
        print(root/"published"/"report.md")
