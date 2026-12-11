"""Validate a completed task and atomically collect a portable model plus its report."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import zipfile
from pathlib import Path

from data_pipeline import EXPECTED, FEATURES, file_sha256
from hpo import digest, package_pins


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def json_bytes(value):
    return json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False).encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(report, job, run, task_id):
    require(report["schema"] == "phase-a-metrics-v2" and report["job"] == job
            and report["task_id"] == task_id, "Task or specification mismatch")
    for key in ("commit", "config_hash", "dataset_id"):
        require(report[key] == run[key], f"Wrong {key}")
    audit, stats = report["audit"], report["stats"]
    require(report["identity"] == digest(dict(commit=run["commit"], config_hash=run["config_hash"],
                                              job=job, audit=audit)), "Wrong checkpoint identity")
    require(stats["days"] == job["fit_days"] and audit["stats_sha256"] == digest(stats)
            and stats["rows"] > 0 and stats["features"] == list(FEATURES), "Invalid fit scope")
    require(len(stats["mean"]) == len(stats["scale"]) == len(FEATURES)
            and all(math.isfinite(v) and 0 <= v <= 1.00001 for v in stats["mean"])
            and all(math.isfinite(v) and v > 0 for v in stats["scale"]), "Invalid normalization")
    daily = EXPECTED[job["dataset"]]["task_days"]
    for role, days, cap in (("train", job["fit_days"], job["train_cap"]),
                            ("validation", job["val_days"], job["val_cap"])):
        cohort = audit[role]
        if not days:
            require(cohort is None, "A4 has validation data")
            continue
        total = sum(daily[d-1] for d in days)
        require(cohort["days"] == days and cohort["count"] == min(cap or total, total)
                and re.fullmatch("[0-9a-f]{64}", cohort["sha256"]), f"Wrong {role} cohort")
    h, t = job["horizon"], len(job["targets"])
    steps = report["best_steps"]
    tree = job["model"] == "lightgbm"
    require(len(steps) == (h*t if tree else 1) and all(type(s) is int and s >= 1 for s in steps),
            "Invalid checkpoint selection")
    trace = report["trace"]
    require(isinstance(trace, list) and trace, "Missing optimization trace")
    require(report["replay_shape"] == [min(8, audit["train"]["count"]), h, t], "Missing checkpoint replay")
    runtime = report["runtime"]
    require(report["packages"] == package_pins(), "Worker package versions differ from the pinned environment")
    require(runtime["worker"] and (runtime["device"] == "cpu" if tree else
            runtime["device"].startswith("cuda") and runtime["gpu"]), "Wrong training device")
    require(re.fullmatch("[0-9a-f]{64}", report["forecast_sha256"]), "Missing forecast checksum")
    if tree:
        require([r["head"] for r in trace] == list(range(h*t))
                and [r["best_round"] for r in trace] == steps, "Incomplete direct boosters")
    else:
        require([r["step"] for r in trace] == list(range(1, len(trace)+1))
                and all(math.isfinite(r["train_mse"]) for r in trace), "Invalid epoch trace")
    if not job["val_days"]:
        require(report["score"] is None and report["metrics"] is None and steps == job["fixed_steps"]
                and all(r["day3_mae"] is None for r in trace), "A4 must use frozen lengths")
        if not tree:
            require(len(trace) == steps[0], "Incomplete A4 retraining")
        return
    require(max(steps) <= job["max_steps"] and all(math.isfinite(r["day3_mae"]) for r in trace),
            "Incomplete validation")
    if not tree:
        require(len(trace) <= job["max_steps"] and steps == [1 + min(range(len(trace)), key=lambda i: trace[i]["day3_mae"])],
                "Wrong best epoch")
    metrics = report["metrics"]
    require(set(metrics) == set(job["targets"]), "Missing targets")
    for row in metrics.values():
        for metric in ("mae", "rmse"):
            values = row[metric + "_by_horizon"]
            require(len(values) == h and all(math.isfinite(v) and 0 <= v <= 1.00001 for v in values),
                    "Invalid horizon metrics")
            aggregate = statistics.mean(values) if metric == "mae" else math.sqrt(statistics.mean(v*v for v in values))
            require(math.isclose(row[metric], aggregate, abs_tol=1e-7), "Invalid metric aggregation")
    score = statistics.mean(r["mae"] for r in metrics.values())
    expected = statistics.mean(r["day3_mae"] for r in trace) if tree else trace[steps[0]-1]["day3_mae"]
    require(math.isclose(score, report["score"], abs_tol=1e-9)
            and math.isclose(score, expected, rel_tol=1e-4, abs_tol=1e-6), "Invalid selection score")


def same_cohort(run, report):
    job = report["job"]
    ds, stage = job["dataset"], job["stage"]
    signatures = {f"{ds}/{stage}/cohort": digest(report["audit"]),
                  f"{ds}/{job['fit_days']}/stats": digest(report["stats"])}
    for key, value in signatures.items():
        require(run["cohorts"].get(key, value) == value, f"Cohort changed across trials: {key}")
    run["cohorts"].update(signatures)


def collect(task, job, run, directory):
    artifacts = task.artifacts
    require({"metrics", "forecast"} <= set(artifacts), "Missing required artifact")
    raw = Path(artifacts["metrics"].get_local_copy()).read_bytes()
    report = json.loads(raw)
    validate(report, job, run, task.id)
    model = Path(artifacts["forecast"].get_local_copy())
    require(file_sha256(model) == report["forecast_sha256"], "Forecast checksum mismatch")
    with zipfile.ZipFile(model) as archive:
        require(archive.testzip() is None and any(n.endswith("/data.pkl") for n in archive.namelist()),
                "Invalid torch checkpoint container")
    same_cohort(run, report)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "forecast.pt"
    if target.exists():
        require(file_sha256(target) == report["forecast_sha256"], "Conflicting collected checkpoint")
    else:
        tmp = directory / "forecast.pt.tmp"
        shutil.copyfile(model, tmp)
        os.replace(tmp, target)
    if (directory / "metrics.json").exists():
        require((directory / "metrics.json").read_bytes() == raw, "Conflicting collected report")
    else:
        atomic_bytes(directory / "metrics.json", raw)
    return hashlib.sha256(raw).hexdigest()
