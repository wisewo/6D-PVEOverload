"""One durable local controller for the Phase A run, sized to the live lab queue."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock, Timeout
from collect_results import atomic_bytes, collect, json_bytes, require, validate, same_cohort
from data_pipeline import file_sha256
from dataset_smoke import DATASET_ID
from generate_report import generate, backup
from hpo import CONFIG, COUNTS, STAGES, canonical, digest, job_key, load_config, make_stage

ROOT = Path(__file__).resolve().parent
ACTIVE = {"submitting", "created", "queued", "in_progress", "publishing"}
TERMINAL = {"completed", "published", "closed"}
FAILURES = {"failed", "stopped"}
TRANSPORT = ("connection reset", "connection aborted", "connection refused", "connectionerror",
             "connecttimeout", "read timed out", "readtimeout", "temporary failure in name resolution",
             "could not resolve host", "failed to establish a new connection", "bad gateway",
             "service unavailable", "gateway timeout", "worker lost", "worker shutdown",
             "worker was terminated", "worker stopped reporting", "worker is not responding",
             "worker was preempted", "stopped by watchdog", "artifact upload failed")
PERMANENT = ("modulenotfounderror", "importerror", "no matching distribution", "out of memory",
             "checksum mismatch", "valueerror", "assertionerror", "syntaxerror", "unauthorized",
             "permission denied", "authentication failed", "access denied")


def transient(message):
    message = message.lower()
    return any(s in message for s in TRANSPORT) and not any(s in message for s in PERMANENT)


def worker_failure(details):
    """Distinguish pip 22's Windows cache decoder failure from a model or package error."""
    text = details.lower().replace("\\", "/")
    if ("memoryerror" in text and "pip/_vendor/msgpack" in text
            and "installing pip requirements failed" in text and "no matching distribution" not in text):
        return "pip-wheel-cache-memory"
    return "transport" if transient(details) else "permanent"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, timeout=90).strip()


def checkpoint(root, state):
    dest = root / "state.json"
    if dest.exists():
        raw = dest.read_bytes()
        try:
            json.loads(raw)
        except (ValueError, UnicodeError):
            pass
        else:
            atomic_bytes(root / "state.previous.json", raw)
    atomic_bytes(dest, json_bytes(state))


def open_state(root, identity):
    for name in ("state.json", "state.previous.json"):
        path = root / name
        if not path.exists():
            continue
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            if name == "state.json" and (root / "state.previous.json").exists():
                continue
            raise
        require(all(state[k] == v for k, v in identity.items()), "Run identity changed")
        return state
    return dict(identity, jobs={}, stages=[], cohorts={}, finished=[], halt=None)


class ClearMLBackend:
    def __init__(self, cfg, commit):
        from clearml import Task
        from clearml.backend_api.session.client import APIClient
        self.cfg, self.commit, self.Task, self.api = cfg, commit, Task, APIClient()

    def preflight(self):
        from clearml import Dataset
        cfg = self.cfg
        q = [q for q in self.api.queues.get_all() if q.name == cfg["queue"]]
        require(len(q) == 1, "Training queue missing or ambiguous")
        workers = self.api.workers.get_all(last_seen=300)
        def members(queue):
            return [w for w in workers if queue in {a.name for a in (w.queues or [])}]
        lab = members(cfg["queue"])
        require(lab, "No workers listening on the lab queue")
        ds = Dataset.get(dataset_id=cfg["dataset_id"], only_completed=True)
        require(ds.id == DATASET_ID, "Dataset ID mismatch")
        self.queue_id = q[0].id
        return dict(queue=cfg["queue"], queue_id=self.queue_id, controller="local",
                    workers=sorted(w.id for w in lab), idle=sum(not w.task for w in lab),
                    queued=len(q[0].entries or []), services_workers=sorted(w.id for w in members("services")))

    def get(self, task_id):
        return self.Task.get_task(task_id=task_id)

    def reconcile(self, attempt, job, state, previous, persist):
        params = {"V2/config_hash": state["config_hash"], "V2/commit": self.commit,
                  "V2/job": canonical(job), "V2/resume_from": canonical(list(reversed(previous)))}
        return self.reconcile_script(attempt, "train_model1_v2.py", params, persist)

    def reconcile_script(self, attempt, script, params, persist):
        name = attempt["name"]
        if attempt["id"]:
            t = self.get(attempt["id"])
        else:
            matches = self.Task.get_tasks(project_name=self.cfg["project"], task_name="^" + re.escape(name) + "$")
            require(len(matches) <= 1, "Duplicate ClearML task " + name)
            t = matches[0] if matches else self.Task.create(
                project_name=self.cfg["project"], task_name=name, task_type=self.Task.TaskTypes.training,
                repo=self.cfg["repository"], branch=self.cfg["branch"], commit=self.commit,
                script=script, working_directory=".", requirements_file=str(ROOT / attempt["requirements"]),
                add_task_init_call=False)
            attempt["id"] = t.id
            persist()  # durable before enqueue; a crash during create is reconciled by the exact name
        s = t.data.script
        require(t.name == name and s.repository == self.cfg["repository"] and s.version_num == self.commit
                and s.entry_point == script and not s.diff, "Remote script provenance mismatch")
        status = str(t.get_status()).split(".")[-1]
        if status == "created":
            t.set_parameters(params)
            self.Task.enqueue(t, queue_id=self.queue_id)
            status = "queued"
        else:
            active = t.get_parameters()
            require(all(active.get(k) == v for k, v in params.items()), "Existing task parameter mismatch")
        return status

    def statuses(self, ids):
        if not ids:
            return {}
        records = self.api.tasks.get_all(id=ids, only_fields=["id", "status", "status_reason", "status_message"])
        result = {t.id: (str(t.status).split(".")[-1], f"{t.status_reason or ''} {t.status_message or ''}")
                  for t in records}
        require(set(result) == set(ids), "ClearML lost a tracked task")
        return result

    def failure(self, task_id, reason):
        t = self.get(task_id)
        output = t.get_reported_console_output(number_of_reports=8) or []
        return reason + "\n" + "\n".join(output)[-10000:]


def verify_local(root, state, entry):
    job, task_id = entry["job"], entry["attempts"][-1]["id"]
    directory = root / "jobs" / job_key(job)
    path = directory / "metrics.json"
    require(file_sha256(path) == entry["metrics_sha256"], "Collected report changed")
    r = json.loads(path.read_text(encoding="utf-8"))
    require(file_sha256(directory / "forecast.pt") == r["forecast_sha256"], "Collected model changed")
    validate(r, job, state, task_id)
    same_cohort(state, r)
    return r


def advance(cfg, root, state):
    """Only a complete, locally reverified stage may unlock its successor."""
    previous = []
    if state["stages"]:
        current = state["stages"][-1]
        entries = [e for e in state["jobs"].values() if e["job"]["stage"] == current]
        if len(entries) != COUNTS[current] or any(e["status"] != "verified" for e in entries):
            return False
        previous = [verify_local(root, state, e) for e in entries]
        if current not in state["finished"]:
            state["finished"].append(current)
        generate(root, state)
        backup(root, current, state)
        if current == "A4":
            checkpoint(root, state)
            return True
    stage = STAGES[len(state["stages"])]
    for job in make_stage(cfg, stage, previous):
        key = job_key(job)
        require(key not in state["jobs"], "Duplicate logical job " + key)
        state["jobs"][key] = dict(job=job, status="pending", attempts=[])
    state["stages"].append(stage)
    checkpoint(root, state)
    generate(root, state)
    print("STAGE_OPEN", stage, COUNTS[stage], flush=True)
    return False


def submit(entry, backend, state, persist):
    key = job_key(entry["job"])
    if entry["status"] == "pending":
        number = len(entry["attempts"]) + 1
        name = f"v2-{state['commit'][:12]}-{state['config_hash'][:8]}-{key}-r{number}"
        legacy_cache = any(a.get("failure") == "pip-wheel-cache-memory" for a in entry["attempts"])
        requirements = "requirements.txt" if legacy_cache else "requirements_v2.txt"
        entry["attempts"].append(dict(name=name, id=None, requirements=requirements))
        entry["status"] = "submitting"
        persist()
    attempt = entry["attempts"][-1]
    previous = [a["id"] for a in entry["attempts"][:-1]]
    status = backend.reconcile(attempt, entry["job"], state, previous, persist)
    # Terminal tasks found on restart still go through collection on the next poll.
    entry["status"] = status if status in ACTIVE else "in_progress"
    persist()
    print("TRACK", key, attempt["id"], status, flush=True)


def tick(cfg, root, state, backend):
    def persist():
        checkpoint(root, state)

    entries = list(state["jobs"].values())
    tracked = {e["attempts"][-1]["id"]: e for e in entries if e["status"] in ACTIVE
               and e["attempts"] and e["attempts"][-1]["id"]}
    statuses = backend.statuses(list(tracked))
    changed = False
    for task_id, (status, reason) in statuses.items():
        e = tracked[task_id]
        before = e["status"]
        key = job_key(e["job"])
        if status in TERMINAL:
            try:
                e["metrics_sha256"] = collect(backend.get(task_id), e["job"], state, root / "jobs" / key)
            except Exception as exc:
                if transient(str(exc)):
                    raise
                e["status"] = "failed"
                state["halt"] = f"{key} artifact verification failed: {exc}"
            else:
                e["status"] = "verified"
                print("VERIFIED", key, task_id, flush=True)
            changed = True
        elif status in FAILURES:
            details = backend.failure(task_id, reason)
            failure = worker_failure(details)
            retry = failure != "permanent" and len(e["attempts"]) <= cfg["max_retries"] and not state["halt"]
            e["attempts"][-1].update(terminal=status, failure=failure, reason=reason.strip())
            e["status"] = "pending" if retry else "failed"
            if retry:
                e["retry_after"] = time.time() + cfg["retry_delay_seconds"] * len(e["attempts"])
            else:
                state["halt"] = f"{key} {status} ({task_id}). {reason.strip() or 'See ClearML console.'}"
            print("RETRY" if retry else "HALT", key, task_id, flush=True)
            changed = True
        elif status in ACTIVE:
            if e["status"] != status:
                e["status"] = status
                changed = True
        else:
            raise ValueError(f"Unknown task status {status} for {key}")
        if before != e["status"]:
            persist()
    if changed:
        generate(root, state)
    if state["halt"]:
        if not any(e["status"] in {"queued", "in_progress", "publishing"} for e in entries):
            return "halted"
        return "draining"
    # An interrupted create/enqueue is recovered before any additional capacity is allocated.
    for e in entries:
        if e["status"] in ("created", "submitting"):
            submit(e, backend, state, persist)
    if not entries or all(e["status"] == "verified" for e in entries):
        if advance(cfg, root, state):
            return "complete"
        entries = list(state["jobs"].values())
    slots = min(cfg["parallelism"], len(state["preflight"]["workers"])) - sum(e["status"] in ACTIVE for e in entries)
    for e in (e for e in entries if e["status"] == "pending" and e.get("retry_after", 0) <= time.time()):
        if slots <= 0:
            break
        submit(e, backend, state, persist)
        slots -= 1
    return "running"


def main():
    os.chdir(ROOT)
    cfg = load_config()
    commit = git("rev-parse", "HEAD")
    require(git("branch", "--show-current") == cfg["branch"], "Wrong experiment checkout")
    require(not git("status", "--porcelain"), "Commit the experiment source before launch")
    git("merge-base", "--is-ancestor", cfg["base_commit"], commit)
    remote = git("ls-remote", "--heads", cfg["repository"], cfg["branch"]).split()
    require(remote, "Worker branch is missing on origin")
    if remote[0] != commit:
        git("fetch", "--quiet", cfg["repository"], cfg["branch"])
        git("merge-base", "--is-ancestor", commit, "FETCH_HEAD")
    identity = dict(commit=commit, config_hash=digest(cfg), dataset_id=cfg["dataset_id"])
    root = ROOT / "results_v2" / f"{commit}-{identity['config_hash'][:12]}"
    root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(root / "controller.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("This run already has an active controller.", flush=True)
        return 0
    try:
        state = open_state(root, identity)
        atomic_bytes(root / "experiment_config.yaml", CONFIG.read_bytes())
        backend = ClearMLBackend(cfg, commit)
        for e in state["jobs"].values():
            if e["status"] == "verified":
                verify_local(root, state, e)
        state["preflight"] = backend.preflight()
        print("PREFLIGHT", json.dumps(state["preflight"]), flush=True)
        checkpoint(root, state)
        failures = 0
        while True:
            try:
                result = tick(cfg, root, state, backend)
                failures = 0
            except Exception as exc:
                if transient(str(exc)) and failures < 10:
                    failures += 1
                    print("CONTROLLER_RETRY", failures, type(exc).__name__, flush=True)
                    time.sleep(min(60, 2**failures))
                    continue
                state["halt"] = state["halt"] or f"Controller stopped: {type(exc).__name__}: {exc}"
                checkpoint(root, state)
                generate(root, state)
                raise
            if result in ("complete", "halted"):
                generate(root, state)
                print(result.upper(), state["halt"] or root, flush=True)
                return int(result == "halted")
            time.sleep(cfg["poll_seconds"])
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
