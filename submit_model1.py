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
DATASET_ID = "dc52fbf80e964b7da2097d73d233b757"
TRAIN_COUNTS = {"alibaba": 1217303, "borg": 5280033}
VAL_COUNTS = {"alibaba": 440787, "borg": 1773848}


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
        return [job(m, "alibaba", smoke=1) for m in ("lstm", "transformer")] + [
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
    if (not report or report.get("commit") != COMMIT
            or report.get("dataset_id") != DATASET_ID or report.get("schema") != "model1-v1"):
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
            and args["train-datasets"] in report.get("validation", {})
            and report.get("train_samples", {}).get(args["train-datasets"]) ==
                (8192 if args["smoke"] == "1" else TRAIN_COUNTS[args["train-datasets"]])
            and report["validation"][args["train-datasets"]].get("samples") ==
                (2048 if args["smoke"] == "1" else VAL_COUNTS[args["train-datasets"]])
            and report.get("epochs_completed") ==
                (0 if args["model"] in ("persistence", "moving_average")
                 else 1 if args["smoke"] == "1" else int(args["epochs"])))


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


def write_summary(Task, reports):
    rows = []
    for phase in ("pilot", "full"):
        for name, args in jobs(phase):
            done = verified(reports, args)
            if done:
                t, report = done[0]
                rows.append({"phase": phase, "name": name, "task_id": t.id,
                             "task_name": t.name, "status": status(t), "report": report})
            else:
                found = find(Task, name, args)
                rows.append({"phase": phase, "name": name, "args": args,
                             "status": status(found[0]) if found else "not_submitted",
                             "task_id": found[0].id if found else None})
    path = Path("model1_results.json")
    # Preserve actual reports, including manual tasks that failed strict matching.
    # This is diagnostic evidence, not acceptance of an unverified experiment.
    observed = [{"task_id": t.id, "task_name": t.name, "status": status(t), "report": report}
                for t, report in reports
                if report and report.get("schema") == "model1-v1"]
    path.write_text(json.dumps({"commit": COMMIT, "dataset_id": DATASET_ID,
                                "experiments": rows, "observed_reports": observed},
                               indent=2), encoding="utf-8")
    print(f"RESULTS_SAVED {path.resolve()}", flush=True)


def configure_clone(t, args):
    # ClearML's argparse integration uses parser destination names.
    # Also update any existing hyphenated legacy keys to prevent ambiguity.
    current = t.get_parameters()
    values = {**args, "eval-datasets": "", "train-cap-per-dataset": "0"}
    for key, value in values.items():
        dest = "Args/" + key.replace("-", "_")
        t.set_parameter(dest, value)
        legacy = "Args/" + key
        if legacy != dest and legacy in current:
            t.set_parameter(legacy, value)
    t.set_tags(["model1", "v1.6", "full-training"])
    actual = t.get_parameters()
    wrong = {key: (value, actual.get("Args/" + key.replace("-", "_")))
             for key, value in values.items()
             if str(actual.get("Args/" + key.replace("-", "_"), "")) != value}
    if wrong:
        raise RuntimeError(f"Parameter verification failed: {wrong}")


def ensure(Task, name, args, retry, reports, templates=None):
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
        if templates is not None:
            t = Task.clone(source_task=templates[args["model"]], name=name)
        else:
            t = Task.create(project_name=PROJECT, task_name=name,
                            task_type=Task.TaskTypes.training, repo=REPO,
                            branch="model1-initial", commit=COMMIT, script="train_model1.py",
                            working_directory=".", argparse_args=list(args.items()),
                            add_task_init_call=False)
        print(f"CREATED {name}: {t.id}", flush=True)
    if templates is not None:
        # Pin the source again even for a previously created draft.
        t.set_script(repository=REPO, branch="model1-initial", commit=COMMIT,
                     working_dir=".", entry_point="train_model1.py", diff="")
        configure_clone(t, args)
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
    write_summary(Task, reports)
    templates = None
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
        templates = {}
        for name, args in jobs("pilot"):
            done = verified(reports, args)
            if not done:
                if args["smoke"] == "1":
                    missing.append(name)
                else:
                    # Baseline metrics are independent of neural training.
                    # Never resubmit an unverified manual baseline here.
                    print(f"BASELINE_UNVERIFIED {name}: review observed_reports in model1_results.json; continuing full training", flush=True)
                    for t, report in reports:
                        cfg = (report or {}).get("config", {})
                        if cfg.get("model") == args["model"]:
                            print(f"  candidate {t.name} {t.id}: train={cfg.get('train_datasets')} "
                                  f"mode={cfg.get('mode')} commit={(report or {}).get('commit')} "
                                  f"train_samples={(report or {}).get('train_samples')} "
                                  f"val_samples={ {d: v.get('samples') for d, v in (report or {}).get('validation', {}).items()} }",
                                  flush=True)
            else:
                print(f"REUSE PILOT {name}: {done[0][0].name} {done[0][0].id}", flush=True)
                if args["smoke"] == "1":
                    source = done[0][0]
                    if "model1_checkpoint" not in source.artifacts:
                        missing.append(name + " (checkpoint missing)")
                    else:
                        templates[args["model"]] = source
        if missing:
            raise RuntimeError("Unverified neural smoke jobs: " + ", ".join(missing) +
                               ". No new tasks submitted. Existing manual jobs are preserved.")
    errors = []
    for name, args in plan:
        try:
            ensure(Task, name, args, a.retry_failed, reports, templates)
        except Exception as exc:
            errors.append(name)
            print(f"ERROR {name}: {exc}", flush=True)
    write_summary(Task, completed_reports(Task))
    if errors:
        raise SystemExit(f"Submission incomplete ({len(errors)} errors). Existing tasks were not deleted.")
    print(f"BATCH_SUBMIT_PASS phase={a.phase} tasks={len(plan)}. Workers now run independently.", flush=True)


if __name__ == "__main__":
    main()
