"""Client-side Model 1 experiment dispatcher; no GPU or data needed here."""
import argparse
import json
import re
from pathlib import Path

PROJECT = "6D-PVEOverload/Experiments"
REPO = "https://github.com/wisewo/6D-PVEOverload.git"
COMMIT = "b107089ba19abc9b293c675f6dc5306f685c27e0"
QUEUE = "lab-poc"
PREFIX = "m1-v16-" + COMMIT[:8]


def jobs(phase):
    def job(model, dataset, mode="joint", smoke=0):
        baseline = model in ("persistence", "moving_average")
        name = f"{PREFIX}-{model}-{dataset}-{mode}" + ("-smoke" if smoke else "")
        args = {"model": model, "mode": mode, "train-datasets": dataset,
                "smoke": str(smoke), "batch-size": "4096" if baseline else "256",
                "device": "cpu" if baseline else "cuda", "epochs": "10",
                "lr": "0.001", "seed": "20261209", "use-max": "0", "ma-window": "24"}
        return name, args
    if phase == "pilot":
        return [job("transformer", "alibaba", smoke=1)] + [
            job(m, d) for d in ("alibaba", "borg")
            for m in ("persistence", "moving_average")]
    if phase == "full":
        return [job(m, d, mode) for d in ("alibaba", "borg")
                for m in ("lstm", "transformer") for mode in ("joint", "cpu", "mem")]
    raise ValueError(phase)


def status(task):
    return str(task.get_status()).split(".")[-1]


def legacy_name(name, args):
    m, d = args["model"], args["train-datasets"]
    if args["smoke"] == "1":
        return f"m1-{m}-{d}-smoke"
    return f"m1-{m}-{d}-{args['mode']}"


def find(Task, name, args):
    names = {name, legacy_name(name, args)}
    tasks = Task.get_tasks(project_name=PROJECT, task_name="m1-", allow_archived=False)
    return [t for t in tasks if t.name in names]


def read_report(task):
    artifact = task.artifacts.get("model1_metrics")
    if artifact is None:
        return None
    path = artifact.get_local_copy()
    if not path:
        raise RuntimeError(f"Missing report file for {task.id}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def matches(report, args):
    if not report or report.get("commit") != COMMIT:
        return False
    config = report.get("config", {})
    fields = ["model", "mode", "train-datasets", "smoke", "use-max"]
    if args["model"] == "moving_average":
        fields += ["ma-window"]
    if args["model"] in ("lstm", "transformer"):
        fields += ["batch-size", "epochs", "lr", "seed", "device"]
    return (all(str(config.get(k.replace("-", "_"))) == args[k] for k in fields)
            and not config.get("train_cap_per_dataset")
            and config.get("eval_datasets") in ("", args["train-datasets"])
            and args["train-datasets"] in report.get("validation", {}))


def completed_reports(Task):
    """Recognize already completed manual jobs even if their names differ."""
    tasks = Task.get_tasks(project_name=PROJECT, allow_archived=False,
                           task_filter={"status": ["completed", "published"]})
    reports = []
    for t in tasks:
        if "model1_metrics" not in t.artifacts:
            continue
        try:
            reports.append((t, read_report(t)))
        except Exception as exc:
            print(f"REPORT_UNREADABLE {t.id}: {exc}", flush=True)
    return reports


def verified(reports, args):
    return [(t, r) for t, r in reports if matches(r, args)]


def ensure(Task, name, args, retry, reports):
    done = verified(reports, args)
    if done:
        t, _ = done[0]
        print(f"REUSE {name}: {t.name} {t.id}", flush=True)
        return t
    existing = find(Task, name, args)
    active = [t for t in existing if status(t) in
              ("queued", "in_progress")]
    if active:
        t = active[0]
        print(f"SKIP {name}: {status(t)} {t.id}", flush=True)
        return t
    if any(status(t) in ("completed", "published") for t in existing):
        raise RuntimeError(f"{name}: completed job exists but its report/config could not be verified; refusing duplicate")
    drafts = [t for t in existing if status(t) == "created" and t.name == name]
    if drafts:
        t = drafts[0]
    elif existing and not retry:
        t = existing[0]
        raise RuntimeError(f"{name}: existing {status(t)} task {t.id}; use --retry-failed after inspection")
    else:
        t = Task.create(project_name=PROJECT, task_name=name,
                        task_type=Task.TaskTypes.training, repo=REPO,
                        commit=COMMIT, script="train_model1.py", working_directory=".",
                        argparse_args=list(args.items()), add_task_init_call=False)
        print(f"CREATED {name}: {t.id}", flush=True)
    Task.enqueue(t, queue_name=QUEUE)
    print(f"QUEUED {name}: {t.id}", flush=True)
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("pilot", "full", "status"), default="status")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    plan = jobs("pilot") + jobs("full") if a.phase == "status" else jobs(a.phase)
    print(f"Repository: {REPO}\nCommit: {COMMIT}\nQueue: {QUEUE}\nPhase: {a.phase}\nTasks: {len(plan)}")
    for name, args in plan:
        print(name, " ".join(f"{k}={v}" for k,v in args.items()))
    if a.dry_run:
        return
    from clearml import Task
    from clearml.backend_api.session.client import APIClient
    queues = APIClient().queues.get_all(name="^" + re.escape(QUEUE) + "$")
    if not any(q.name == QUEUE for q in queues):
        raise RuntimeError(f"Existing queue {QUEUE!r} not found; refusing to create a new queue")
    reports = completed_reports(Task)
    if a.phase == "status":
        for name, args in plan:
            done = verified(reports, args)
            if done:
                t, report = done[0]
                print(f"VERIFIED {name}: {t.name} {t.id}")
                for dataset, result in report["validation"].items():
                    for resource, metrics in result["metrics"].items():
                        print(f"  {dataset}/{resource} MAE={metrics['mae']:.8f} RMSE={metrics['rmse']:.8f}")
            else:
                existing = find(Task, name, args)
                print(name, " | ".join(f"{status(t)} {t.id}" for t in existing) or "NOT FOUND")
        return
    if a.phase == "full":
        missing = []
        for name, args in jobs("pilot"):
            done = verified(reports, args)
            if not done:
                missing.append(name)
            else:
                print(f"REUSE PILOT {name}: {done[0][0].name} {done[0][0].id}", flush=True)
        if missing:
            raise RuntimeError("Unverified pilot jobs: " + ", ".join(missing) +
                               ". No new tasks submitted. Existing manual jobs are preserved.")
    errors = []
    for name, args in plan:
        try:
            ensure(Task, name, args, a.retry_failed, reports)
        except Exception as exc:
            errors.append(name)
            print(f"ERROR {name}: {exc}", flush=True)
    if errors:
        raise SystemExit(f"Submission incomplete ({len(errors)} errors). Existing tasks were not deleted.")
    print(f"BATCH_SUBMIT_PASS phase={a.phase} tasks={len(plan)}. Workers now run independently.", flush=True)


if __name__ == "__main__":
    main()
