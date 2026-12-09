"""Client-side Model 1 experiment dispatcher; no GPU or data needed here."""
import argparse
import re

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


def find(Task, name):
    return Task.get_tasks(project_name=PROJECT,
                          task_name="^" + re.escape(name) + "$",
                          allow_archived=False)


def ensure(Task, name, args, retry):
    existing = find(Task, name)
    active = [t for t in existing if status(t) in
              ("queued", "in_progress", "completed", "published")]
    if active:
        t = active[0]
        print(f"SKIP {name}: {status(t)} {t.id}", flush=True)
        return t
    drafts = [t for t in existing if status(t) == "created"]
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
    p.add_argument("--phase", choices=("pilot", "full", "status"), default="pilot")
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
    if a.phase == "status":
        for name, _ in plan:
            existing = find(Task, name)
            print(name, " | ".join(f"{status(t)} {t.id}" for t in existing) or "NOT SUBMITTED")
        return
    if a.phase == "full":
        for name, _ in jobs("pilot"):
            if not any(status(t) in ("completed", "published") and "model1_metrics" in t.artifacts
                       for t in find(Task, name)):
                raise RuntimeError(f"Pilot not completed with metrics: {name}. Check status first.")
    errors = []
    for name, args in plan:
        try:
            ensure(Task, name, args, a.retry_failed)
        except Exception as exc:
            errors.append(name)
            print(f"ERROR {name}: {exc}", flush=True)
    if errors:
        raise SystemExit(f"Submission incomplete ({len(errors)} errors). Existing tasks were not deleted.")
    print(f"BATCH_SUBMIT_PASS phase={a.phase} tasks={len(plan)}. Workers now run independently.", flush=True)


if __name__ == "__main__":
    main()
