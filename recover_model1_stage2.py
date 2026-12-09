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


# Dispatcher below uses the embedded runtime contract; no repository clone required.
import argparse
import json
from pathlib import Path
import re
import time

ORIGINAL_REVISION = "c805daa1fa6030d827de59d75ce8b8d496f456ee"
CROSS_REVISION = "9808a9d44e042c573b2d8ae4b3bb19464a7b24f9"
REVISION = CROSS_REVISION


def revision_for(spec):
    return CROSS_REVISION if spec["kind"] == "cross" else ORIGINAL_REVISION


def script_revision(task):
    return getattr(getattr(task.data, "script", None), "version_num", None)


def wait_old_cross(Task):
    """Wait only for old cross attempts, never for pooled training.
    Do not stop, delete, or duplicate any running task.
    """
    cross_names = {name for name,spec in jobs() if spec["kind"] == "cross"}
    deadline = time.monotonic() + 1800
    while True:
        tasks = Task.get_tasks(project_name=PROJECT, allow_archived=False)
        old = [t for t in tasks if t.name in cross_names
               and state(t) in ("queued", "in_progress")
               and script_revision(t) != CROSS_REVISION]
        if not old:
            return tasks
        if time.monotonic() >= deadline:
            raise RuntimeError("Original cross tasks still running; no new tasks submitted. Run this command again later.")
        print(f"WAIT_OLD_CROSS {len(old)}: " + ", ".join(t.name for t in old), flush=True)
        time.sleep(15)


def state(task):
    return str(task.get_status()).split(".")[-1]


def read_report(task):
    artifact = task.artifacts.get("model1_metrics")
    if artifact is None:
        raise RuntimeError(f"Missing metrics artifact: {task.id}")
    path = artifact.get_local_copy()
    if not path:
        raise RuntimeError(f"Metrics download failed: {task.id}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_sources(Task, path):
    local = json.loads(Path(path).read_text(encoding="utf-8"))
    if local.get("commit") != SOURCE_COMMIT or local.get("dataset_id") != DATASET_ID:
        raise RuntimeError("Stage-1 result file is from a different experiment")
    selected = {}
    for row in local["experiments"]:
        report = row.get("report", {})
        cfg = report.get("config", {})
        model, mode, ds = [cfg.get(k) for k in ("model", "mode", "train_datasets")]
        if ds not in TRAIN or not source_ok(report, model, mode, ds):
            continue
        if model in BASELINE and ds != "alibaba":
            continue
        if model not in NEURAL + BASELINE:
            continue
        key = (model,mode,ds)
        if key in selected:
            raise RuntimeError(f"Duplicate source {key}")
        source = Task.get_task(task_id=row["task_id"])
        if state(source) not in ("completed","published") or read_report(source) != report:
            raise RuntimeError(f"Source report/status differs from local summary: {source.id}")
        if model in NEURAL and "model1_checkpoint" not in source.artifacts:
            raise RuntimeError(f"Missing checkpoint: {source.id}")
        selected[key] = source
    expected = {(m,mode,ds) for m in NEURAL for mode in MODES for ds in DATASETS}
    expected |= {(m,"joint","alibaba") for m in BASELINE}
    if set(selected) != expected:
        raise RuntimeError(f"Stage-1 sources incomplete: {sorted(expected-set(selected))}")
    print(f"SOURCE_VERIFIED {len(selected)} stage-1 tasks", flush=True)
    return selected


def template_for(spec, sources):
    dataset = spec["train_datasets"] if spec["kind"] == "cross" else "alibaba"
    return sources[(spec["model"],spec["mode"],dataset)]


def parameters(spec, source):
    return {**spec,"source_task_id":source.id}


def check_parameters(t, spec, source):
    actual = t.get_parameters()
    expected = parameters(spec,source)
    wrong = {}
    for key,value in expected.items():
        dest = "Args/" + key
        if str(actual.get(dest,"")) != str(value):
            wrong[dest] = (value,actual.get(dest))
        legacy = "Args/" + key.replace("_","-")
        if legacy != dest and legacy in actual and str(actual[legacy]) != str(value):
            wrong[legacy] = (value,actual[legacy])
    if wrong:
        raise RuntimeError(f"Parameter mismatch for {t.id}: {wrong}")


def configure(t,spec,source):
    t.set_script(repository=REPO,branch=BRANCH,commit=revision_for(spec),
                 working_dir=".",entry_point="model1_stage2.py",diff="")
    existing = t.get_parameters()
    for key,value in parameters(spec,source).items():
        t.set_parameter("Args/"+key,str(value))
        legacy = "Args/" + key.replace("_","-")
        if legacy != "Args/"+key and legacy in existing:
            t.set_parameter(legacy,str(value))
    t.set_tags(["model1","v1.6","stage2",spec["kind"]])
    check_parameters(t,spec,source)


def inspect(tasks, name, spec, source):
    active, done, drafts, failed, invalid = [], [], [], [], []
    for t in tasks:
        if t.name != name:
            continue
        s = state(t)
        if s in ("completed","published"):
            try:
                report = read_report(t)
                if not result_ok(report,spec,revision_for(spec),source.id):
                    raise RuntimeError("Report contract mismatch")
                if spec["kind"] == "pooled" and "model1_checkpoint" not in t.artifacts:
                    raise RuntimeError("Missing pooled checkpoint")
                done.append((t,report))
            except Exception as exc:
                invalid.append((t,str(exc)))
        elif s in ("queued","in_progress"):
            check_parameters(t,spec,source)
            active.append(t)
        elif s == "created":
            drafts.append(t)
        else:
            failed.append(t)
    return done,active,drafts,failed,invalid


def main():
    p = argparse.ArgumentParser(description="Model 1 stage 2 dispatcher")
    p.add_argument("--phase",choices=("submit","status","recover-cross"),default="recover-cross")
    p.add_argument("--stage1-results",default=str(Path.home()/"model1_results.json"))
    p.add_argument("--retry-failed",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    plan=list(jobs())
    print(f"STAGE2_DISPATCH revision={REVISION} queue={QUEUE} tasks={len(plan)}",flush=True)
    if args.dry_run:
        for name,spec in plan:
            print(name,json.dumps(spec))
        return
    from clearml import Task
    from clearml.backend_api.session.client import APIClient
    if not any(q.name==QUEUE for q in APIClient().queues.get_all(name="^"+re.escape(QUEUE)+"$")):
        raise RuntimeError(f"Queue {QUEUE} not found")
    sources=load_sources(Task,args.stage1_results)
    tasks=wait_old_cross(Task) if args.phase=="recover-cross" else Task.get_tasks(project_name=PROJECT,allow_archived=False)
    records=[]
    blockers=[]
    pending=[]
    for name,spec in plan:
        source=template_for(spec,sources)
        done,active,drafts,failed,invalid=inspect(tasks,name,spec,source)
        if done:
            t,report=done[0]
            records.append(dict(name=name,status="verified",task_id=t.id,report=report))
            print(f"VERIFIED {name} {t.id}",flush=True)
        elif active:
            t=active[0]
            records.append(dict(name=name,status=state(t),task_id=t.id))
            print(f"REUSE_ACTIVE {name} {t.id}",flush=True)
        elif invalid:
            msg=f"Completed task with invalid report: {name} {invalid[0][0].id} {invalid[0][1]}"
            records.append(dict(name=name,status="invalid",task_id=invalid[0][0].id,error=msg))
            if args.phase != "recover-cross" or spec["kind"] == "cross":
                blockers.append(msg)
        elif failed and not (args.retry_failed or (args.phase=="recover-cross" and spec["kind"]=="cross")) and not drafts:
            records.append(dict(name=name,status=state(failed[0]),task_id=failed[0].id))
            if args.phase != "recover-cross" or spec["kind"] == "cross":
                blockers.append(f"{name} failed; inspect log before --retry-failed")
        else:
            t=drafts[0] if drafts else None
            row=dict(name=name,status="created" if t else "not_submitted",task_id=t.id if t else None)
            records.append(row)
            if args.phase != "recover-cross" or spec["kind"] == "cross":
                pending.append((name,spec,source,t,row))
    path=Path.home()/"model1_stage2_results.json"
    def save():
        path.write_text(json.dumps(dict(revision=REVISION,original_revision=ORIGINAL_REVISION,cross_revision=CROSS_REVISION,dataset_id=DATASET_ID,experiments=records),
                                   indent=2),encoding="utf-8")
    save()
    if args.phase=="status":
        for row in records:
            print(row["name"],row["status"],row.get("task_id"))
        for msg in blockers:
            print("WARNING",msg)
        print(f"RESULTS_SAVED {path}")
        return
    if blockers:
        raise RuntimeError("\n".join(blockers)+"\nNo new tasks submitted.")
    # Configure and verify the entire batch before enqueueing ANY new task.
    ready=[]
    for name,spec,source,t,row in pending:
        if t is None:
            t=Task.clone(source_task=source,name=name)
        row.update(status="created",task_id=t.id)
        save()
        configure(t,spec,source)
        ready.append((t,row))
        print(f"CONFIG_VERIFIED {name} {t.id}",flush=True)
    for t,row in ready:
        Task.enqueue(t,queue_name=QUEUE)
        row["status"]="queued"
        save()
        print(f"QUEUED {row['name']} {t.id}",flush=True)
    print(f"STAGE2_RECOVERY_PASS phase={args.phase} planned={len(plan)} newly_queued={len(ready)} results={path}",flush=True)


if __name__ == "__main__":
    main()
