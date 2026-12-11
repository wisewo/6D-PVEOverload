"""Frozen Phase A design. No worker, filesystem state or ClearML calls during ranking."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import yaml

CONFIG = Path(__file__).with_name("experiment_config.yaml")
STAGES = ("A1", "A2", "A3", "A4")
COUNTS = dict(zip(STAGES, (18, 216, 72, 54)))
LEARNED = ("lstm", "transformer", "dlinear", "nlinear", "lightgbm", "tcn",
           "tsmixer", "itransformer", "patchtst")
METRIC = "mean_resource_horizon_mae_clipped_capacity"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def package_pins():
    lines = CONFIG.with_name("requirements_v2.txt").read_text(encoding="utf-8").splitlines()
    return dict(line.split("==", 1) for line in lines if "==" in line)


def load_config():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if (set(cfg["models"]) != set(LEARNED) or cfg["datasets"] != ["alibaba", "borg"]
            or cfg["metric"] != METRIC or list(cfg["stages"]) != list(STAGES)):
        raise ValueError("Invalid Phase A protocol")
    for stage, n in zip(STAGES, (1, 1, 2, 3)):
        seeds = cfg["stages"][stage]["seeds"]
        if len(seeds) != n or len(set(seeds)) != n:
            raise ValueError(f"Invalid seeds in {stage}")
    for model in LEARNED:
        candidates(cfg, model)
    return cfg


def candidates(cfg, model):
    table = cfg["models"][model]
    grid = [dict(p, lr=lr) for p in table["presets"] for lr in table["rates"]]
    if len(grid) != 12 or len({canonical(p) for p in grid}) != 12:
        raise ValueError(f"{model} needs exactly twelve distinct settings")
    return dict(zip((f"c{i:02}" for i in range(12)), grid))


def job_key(job):
    return "-".join(str(job[k]) for k in ("stage", "model", "dataset", "candidate", "seed"))


def rank(rows, expected_seeds):
    """Rank independent configurations by equal-weight seed mean and stable ID."""
    grouped = {}
    for r in rows:
        s = r["job"]
        seed = s["seed"]
        by_seed = grouped.setdefault(s["candidate"], {})
        if seed in by_seed or not math.isfinite(r["score"]):
            raise ValueError("Duplicate or invalid selection evidence")
        by_seed[seed] = r
    for by_seed in grouped.values():
        if set(by_seed) != set(expected_seeds):
            raise ValueError("Incomplete seed group")
    return sorted(grouped, key=lambda k: (statistics.mean(r["score"] for r in grouped[k].values()), k))


def make_stage(cfg, stage, previous=()):
    """previous contains verified reports from the entire immediate prerequisite."""
    idx = STAGES.index(stage)
    if idx and (len(previous) != COUNTS[STAGES[idx-1]] or
                len({job_key(r["job"]) for r in previous}) != len(previous) or
                any(r["job"]["stage"] != STAGES[idx-1] for r in previous)):
        raise ValueError("Prerequisite stage is incomplete")
    limits = cfg["stages"][stage]
    jobs = []
    for model in LEARNED:
        for ds in cfg["datasets"]:
            grid = candidates(cfg, model)
            rows = [r for r in previous if (r["job"]["model"], r["job"]["dataset"]) == (model, ds)]
            schedule = None
            if stage == "A1":
                chosen = ["c00"]
            elif stage == "A2":
                if len(rows) != 1:
                    raise ValueError("Missing smoke evidence")
                chosen = list(grid)
            else:
                prior = STAGES[idx-1]
                ordered = rank(rows, cfg["stages"][prior]["seeds"])
                if len(ordered) != (12 if stage == "A3" else 2):
                    raise ValueError("Incomplete candidate group")
                chosen = ordered[:2] if stage == "A3" else ordered[:1]
                if stage == "A4":
                    winners = [r for r in rows if r["job"]["candidate"] == chosen[0]]
                    schedule = [math.floor(statistics.median(v) + 0.5)
                                for v in zip(*(r["best_steps"] for r in winners), strict=True)]
            for cid in chosen:
                parents = sorted(r["task_id"] for r in rows if stage == "A2" or r["job"]["candidate"] == cid)
                for seed in limits["seeds"]:
                    jobs.append(dict(stage=stage, model=model, dataset=ds, candidate=cid, seed=seed,
                                     params=grid[cid], history=cfg["history"], horizon=cfg["horizon"],
                                     inputs=cfg["inputs"], targets=cfg["targets"], parents=parents,
                                     fit_days=[1, 2, 3] if stage == "A4" else [1, 2],
                                     val_days=[] if stage == "A4" else [3],
                                     train_cap=limits["train_cap"], val_cap=limits["val_cap"],
                                     sample_seed=cfg["sample_seed"], fixed_steps=schedule,
                                     max_steps=limits.get("rounds" if model == "lightgbm" else "epochs"),
                                     patience=cfg["tree_patience" if model == "lightgbm" else "patience"],
                                     tree_threads=cfg["tree_threads"]))
    if len(jobs) != COUNTS[stage]:
        raise ValueError("Wrong phase size")
    return jobs
