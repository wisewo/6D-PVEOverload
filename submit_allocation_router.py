"""Stage 2 experiment contract, no external dependencies."""
from __future__ import annotations

PROJECT = "6D-PVEOverload/Experiments"
QUEUE = "lab-poc"
REPO = "https://github.com/wisewo/6D-PVEOverload.git"
BRANCH = "model1-initial"
SOURCE_COMMIT = "b107089ba19abc9b293c675f6dc5306f685c27e0"
DATASET_ID = "dc52fbf80e964b7da2097d73d233b757"
TRAIN = {"alibaba": 1217303, "borg": 5280033}
VAL = {"alibaba": 440787, "borg": 1773848}
DATASETS = tuple(TRAIN)
NEURAL = ("lstm", "transformer")
BASELINE = ("persistence", "moving_average")
MODES = ("joint", "cpu", "mem")
FEATURES = ["cpu_mean", "cpu_max", "mem_mean", "mem_max"]
TARGETS = {"cpu": ["cpu_mean"], "mem": ["mem_mean"], "joint": ["cpu_mean", "mem_mean"]}


def jobs():
    def job(kind, model, mode, train, evaluate):
        # A name is an independent runtime assertion, not merely a label.
        name = f"m1-s2-v16-{kind}-{model}-{mode}-{train.replace(',', '+')}-to-{evaluate.replace(',', '+')}"
        return name, dict(kind=kind, model=model, mode=mode, train_datasets=train,
                          eval_datasets=evaluate, use_max=0, ma_window=24,
                          batch_size=4096 if kind=="baseline" else 256,
                          epochs=10, lr=0.001, seed=20261209,
                          device="cpu" if kind=="baseline" else "cuda",
                          smoke=0, train_cap_per_dataset=0)
    for m in BASELINE:
        yield job("baseline", m, "joint", "borg", "borg")
    for train, evaluate in (("alibaba", "borg"), ("borg", "alibaba")):
        for m in NEURAL:
            for mode in MODES:
                yield job("cross", m, mode, train, evaluate)
    for m in NEURAL:
        for mode in MODES:
            yield job("pooled", m, mode, "alibaba,borg", "alibaba,borg")


def source_ok(report, model, mode, dataset):
    """Accept only verified stage-1 full training or full baseline reports."""
    if not isinstance(report, dict):
        return False
    c = report.get("config", {})
    return (report.get("schema") == "model1-v1"
            and report.get("commit") == SOURCE_COMMIT
            and report.get("dataset_id") == DATASET_ID
            and report.get("history") == 24 and report.get("horizon") == 6
            and c.get("model") == model and c.get("mode") == mode
            and c.get("train_datasets") == dataset
            and c.get("eval_datasets") in ("", dataset)
            and c.get("smoke") == 0 and c.get("train_cap_per_dataset") == 0
            and c.get("use_max") == 0 and c.get("ma_window") == 24
            and c.get("seed") == 20261209
            and (model in BASELINE or (c.get("batch_size") == 256 and c.get("lr") == 0.001
                                       and c.get("epochs") == 10 and c.get("device") == "cuda"))
            and report.get("epochs_completed") == (10 if model in NEURAL else 0)
            and report.get("train_samples") == {dataset: TRAIN[dataset]}
            and set(report.get("validation", {})) == {dataset}
            and report["validation"][dataset].get("samples") == VAL[dataset]
            and report.get("targets") == TARGETS[mode]
            and report.get("inputs") == TARGETS[mode]
            and report.get("train_stats", {}).get("features") == FEATURES)


def result_ok(report, spec, revision, source_id):
    if not isinstance(report, dict):
        return False
    c = report.get("config", {})
    kind = spec["kind"]
    return (report.get("schema") == ("model1-cross-v1" if kind=="cross" else "model1-v1")
            and report.get("commit") == revision
            and report.get("dataset_id") == DATASET_ID
            and all(c.get(k) == v for k,v in spec.items())
            and c.get("source_task_id") == source_id
            and report.get("history") == 24 and report.get("horizon") == 6
            and report.get("inputs") == TARGETS[spec["mode"]]
            and report.get("targets") == TARGETS[spec["mode"]]
            and report.get("train_samples") == {d: TRAIN[d] for d in spec["train_datasets"].split(",")}
            and report.get("epochs_completed") == (0 if kind=="baseline" else 10)
            and set(report.get("validation", {})) == set(spec["eval_datasets"].split(","))
            and all(report["validation"][d].get("samples") == VAL[d]
                    for d in spec["eval_datasets"].split(","))
            and (kind != "cross" or report.get("source_task_id") == source_id))


# Standalone Router dispatcher. Reuse only original, verified M1 checkpoints.
import argparse
import json
import math
from pathlib import Path
import re

PILOT_REVISION = "fc492eacb3f9797c32e30d6dd93a8a68abd0df73"
PILOT_SOURCES = {
    "alibaba": {"lstm": "e0df272ef74b44c49bf4ac0b1dae5d8f", "transformer": "58d75522edc24b65a2019cbf584b5079"},
    "borg": {"lstm": "031b1034915e46c5af31bad91d46c374", "transformer": "3a6cf2d07ee64996b06f5ff50d94fddf"},
}
POLICIES = {"rule-persistence", "rule-moving_average", "rule-lstm", "rule-transformer",
            "rule-hybrid", "learned-persistence", "learned-lstm"}
PILOT_MARGINS = [0.0, 0.1, 0.25, 0.5]


def state(t):
    return str(t.get_status()).split(".")[-1]


def artifact_json(t, name):
    artifact = t.artifacts.get(name)
    if artifact is None:
        raise RuntimeError(f"{t.id}: missing artifact {name}")
    path = artifact.get_local_copy()
    if not path:
        raise RuntimeError(f"{t.id}: artifact download failed: {name}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_sources(Task):
    for ds, sources in PILOT_SOURCES.items():
        for model, tid in sources.items():
            t = Task.get_task(task_id=tid)
            if state(t) not in ("completed", "published"):
                raise RuntimeError(f"{tid}: source is not completed")
            r = artifact_json(t, "model1_metrics")
            if not source_ok(r, model, "joint", ds) or "model1_checkpoint" not in t.artifacts:
                raise RuntimeError(f"{tid}: source contract mismatch")
            print(f"SOURCE_VERIFIED {ds} {model} {tid}", flush=True)


def expected_args(ds):
    return dict(dataset=ds, lstm_task=PILOT_SOURCES[ds]["lstm"],
                transformer_task=PILOT_SOURCES[ds]["transformer"])


def verify_task(t, ds):
    t.reload()
    args = t.get_parameters()
    for key, value in expected_args(ds).items():
        if str(args.get("Args/"+key)) != value:
            raise RuntimeError(f"{t.id}: invalid Args/{key}: {args.get('Args/'+key)!r}")
        other = "Args/" + key.replace("_", "-")
        if other != "Args/"+key and other in args and str(args[other]) != value:
            raise RuntimeError(f"{t.id}: stale legacy argument {other}")
    script = t.data.script
    if getattr(script, "version_num", None) != PILOT_REVISION:
        raise RuntimeError(f"{t.id}: wrong script revision {getattr(script, 'version_num', None)}")
    if str(getattr(script, "entry_point", "")).removeprefix("./") != "allocation_router_experiment.py":
        raise RuntimeError(f"{t.id}: wrong entry point")


def verified_report(t, ds):
    verify_task(t, ds)
    r=artifact_json(t,"allocation_router_metrics")
    experts=["persistence","moving_average","lstm","transformer"]
    policies=set(experts+["fixed-day4","history-q90","history-max","rule-trend",
        "classification","regression","learned-persistence","learned-lstm","cost-router-4","cost-router-9"])
    expected={"alibaba":(71206,73997,74187,444722,28060,4750),
              "borg":(271330,274365,277675,1656319,18407,4262)}[ds]
    prior={"alibaba":("1034311c1fd34a1cbc951b63c2cbf334","901b29218c874900ab8137e8f762de80"),
           "borg":("84f7886d4e89414ea94c9e8bb2196af0","aa7c09ccef6e49b3844577f4d2788d18")}[ds]
    if not (r["schema"]=="allocation-router-v1" and r["dataset"]==ds and r["dataset_id"]==DATASET_ID
            and r["commit"]==PILOT_REVISION and r["train_day"]==4 and r["val_day"]==5
            and r["experts"]==experts and r["seed"]==20261209 and r["boost_rounds"]==100
            and len(r["feature_names"])==len(set(r["feature_names"]))==34
            and r["weights"]==[4,9] and r["primary_weight"]==9 and r["margins"]==PILOT_MARGINS
            and r["actions"]==[[m,g] for m in experts for g in PILOT_MARGINS]
            and (r["prior_tasks"]["router"],r["prior_tasks"]["model2"])==prior):
        raise RuntimeError("Allocation router contract mismatch")
    for m,tid in PILOT_SOURCES[ds].items():
        a=r["sources"][m]
        if a["task_id"]!=tid or not re.fullmatch("[a-f0-9]{64}",a["sha256"]):
            raise RuntimeError("Wrong forecast lineage")
    tr,va=r["train"],r["validation"]
    cov=va["coverage"]
    if (tr["complete_samples"],va["complete_samples"],cov["decision_tasks"],
        cov["observed_task_slots"],cov["audited_future_server_slots"],cov["decision_groups"])!=expected:
        raise RuntimeError("Cohort differs from Oracle v1")
    if set(va["policies"])!=policies:
        raise RuntimeError("Missing comparisons")
    for name,rows in va["policies"].items():
        if [s["margin"] for s in rows]!=([None] if name.startswith("cost-router-") else PILOT_MARGINS):
            raise RuntimeError("Invalid margin grid")
        for s in rows:
            if (s["observed_task_slots"],s["audited_future_server_slots"],s["decision_groups"])!=expected[3:]:
                raise RuntimeError("Allocation denominator mismatch")
            for res,z in s["metrics"].items():
                if not all(math.isfinite(z[k]) and z[k]>=0 for k in ("shortage","waste","shortage_rate","demand_sum","allocated_mean")) or z["demand_sum"]<=0:
                    raise RuntimeError("Invalid allocation metrics")
                for w in (4,9):
                    v=(w*z["shortage"]+z["waste"])*s["observed_task_slots"]/z["demand_sum"]
                    if not math.isclose(v,s["weighted_cost"][str(w)][res],rel_tol=1e-9,abs_tol=1e-12):
                        raise RuntimeError("Invalid weighted objective")
    for name in ("cost-router-4","cost-router-9"):
        for res in ("cpu","mem"):
            a=va["action_counts"][name][res]
            if len(a)!=16 or sum(a)!=expected[2] or any(v<0 for v in a):
                raise RuntimeError("Invalid action counts")
    if "allocation_router_models" not in t.artifacts: raise RuntimeError("Missing cost models")
    return r

def configure(Task, ds, draft=None):
    name = "allocation-router-v1-" + ds
    params = expected_args(ds)
    if draft is None:
        t = Task.create(project_name=PROJECT, task_name=name, task_type="training",
                        repo=REPO, branch=BRANCH, commit=PILOT_REVISION,
                        script="allocation_router_experiment.py", working_directory=".",
                        argparse_args=list(params.items()), add_task_init_call=False)
    else:
        t = draft
    t.set_script(repository=REPO, branch=BRANCH, commit=PILOT_REVISION,
                 working_dir=".", entry_point="allocation_router_experiment.py", diff="")
    # Clear stale task-specific package locks: agent installs pinned repo requirements.
    t.set_packages(packages="")
    t.set_parameters({"Args/"+k:v for k,v in params.items()})
    existing = t.get_parameters()
    for k, v in params.items():
        legacy = "Args/" + k.replace("_","-")
        if legacy != "Args/"+k and legacy in existing:
            t.set_parameter(legacy,v)
    t.set_tags(["allocation-router", "v1.6", ds])
    verify_task(t, ds)
    print(f"CONFIG_VERIFIED {name} {t.id}", flush=True)
    return t


def main():
    p = argparse.ArgumentParser(description="Router batch submission / verified status")
    p.add_argument("--phase", choices=("submit","status"), default="submit")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    print(f"ALLOCATION_ROUTER_DISPATCH revision={PILOT_REVISION} queue={QUEUE}", flush=True)
    if args.dry_run:
        for ds in PILOT_SOURCES:
            print("allocation-router-v1-"+ds, json.dumps(expected_args(ds)))
        return
    from clearml import Task
    from clearml.backend_api.session.client import APIClient
    if not any(q.name == QUEUE for q in APIClient().queues.get_all(name="^"+re.escape(QUEUE)+"$")):
        raise RuntimeError(f"Queue {QUEUE} not found")
    verify_sources(Task)
    tasks = Task.get_tasks(project_name=PROJECT, allow_archived=False)
    records, pending, blockers = [], [], []
    for ds in PILOT_SOURCES:
        name = "allocation-router-v1-" + ds
        found = [t for t in tasks if t.name == name]
        done, active, drafts, failed, invalid = [], [], [], [], []
        for t in found:
            s = state(t)
            if s in ("completed","published"):
                try:
                    done.append((t, verified_report(t,ds)))
                except Exception as exc:
                    invalid.append((t,str(exc)))
            elif s in ("queued","in_progress"):
                verify_task(t,ds)
                active.append(t)
            elif s == "created":
                drafts.append(t)
            else:
                failed.append(t)
        row = dict(name=name,dataset=ds,status="not_submitted",task_id=None)
        records.append(row)
        if done:
            t, r = done[0]
            row.update(status="verified",task_id=t.id,report=r)
        elif active:
            row.update(status=state(active[0]),task_id=active[0].id)
        elif invalid:
            row.update(status="invalid",task_id=invalid[0][0].id,error=invalid[0][1])
            blockers.append(f"{name}: invalid completed report: {invalid[0][1]}")
        elif failed and not args.retry_failed and not drafts:
            row.update(status=state(failed[0]),task_id=failed[0].id)
            blockers.append(f"{name}: previous failure; inspect log before --retry-failed")
        else:
            draft = drafts[0] if drafts else None
            if draft:
                row.update(status="created",task_id=draft.id)
            pending.append((ds,draft,row))
        print(name,row["status"],row["task_id"],flush=True)
    out = Path.home() / "allocation_router_results.json"
    def save():
        out.write_text(json.dumps(dict(revision=PILOT_REVISION,dataset_id=DATASET_ID,
                                       experiments=records),indent=2),encoding="utf-8")
    save()
    if args.phase == "status":
        for msg in blockers:
            print("WARNING",msg)
        print("RESULTS_SAVED",out,flush=True)
        return
    if blockers:
        raise RuntimeError("\n".join(blockers)+"\nNo new tasks submitted.")
    ready = []
    for ds,draft,row in pending:
        t = configure(Task,ds,draft)
        row.update(status="created",task_id=t.id)
        save()
        ready.append((t,row))
    for t,row in ready:
        Task.enqueue(t,queue_name=QUEUE)
        row["status"]="queued"
        save()
        print("QUEUED",row["name"],t.id,flush=True)
    print(f"ALLOCATION_ROUTER_SUBMIT_PASS planned=2 newly_queued={len(ready)} results={out}",flush=True)


if __name__ == "__main__":
    main()
