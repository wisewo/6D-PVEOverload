"""Regenerate human- and machine-readable status from verified local artifacts."""
from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from pathlib import Path

from collect_results import atomic_bytes, json_bytes
from hpo import STAGES, COUNTS


def generate(root, state):
    rows = []
    for key, entry in state["jobs"].items():
        if entry["status"] != "verified":
            continue
        r = json.loads((root / "jobs" / key / "metrics.json").read_text(encoding="utf-8"))
        j = r["job"]
        rows.append([j["stage"], j["dataset"], j["model"], j["candidate"], j["seed"],
                     r["score"], json.dumps(r["best_steps"]), r["audit"]["train"]["count"],
                     (r["audit"]["validation"] or {}).get("count", 0), r["task_id"], key])
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["stage", "dataset", "model", "config", "seed", "day3_mae", "steps",
                     "train_windows", "validation_windows", "clearml_task", "job"])
    writer.writerows(rows)
    atomic_bytes(root / "results.csv", output.getvalue().encode("utf-8-sig"))
    lines = ["# Phase A", "", f"Commit `{state['commit']}`  ", f"Dataset `{state['dataset_id']}`", "",
             "| Stage | Verified | Planned |", "|---|---:|---:|"]
    lines.extend(f"| {stage} | {sum(r[0] == stage for r in rows)} | {COUNTS[stage]} |" for stage in STAGES)
    lines.extend(["", "Day 3 MAE uses physical capacity fractions, with equal weight per resource and horizon.",
                  "A4 fits Days 1–3 for the frozen epoch or boosting-round counts.",
                  "Day 4 is reserved for router fitting and Day 5 for policy validation. Day 6 is a previously used test set."])
    if state.get("halt"):
        lines.extend(["", "## Halted", "", state["halt"]])
    lines.extend(["", "## Selected settings", "", "| Stage | Dataset | Model | Candidate | Steps |",
                  "|---|---|---|---|---|"])
    choices = sorted({(e["job"]["stage"], e["job"]["dataset"], e["job"]["model"], e["job"]["candidate"],
                       json.dumps(e["job"]["fixed_steps"]) if e["job"]["fixed_steps"] else "")
                      for e in state["jobs"].values() if e["job"]["stage"] in ("A3", "A4")})
    for choice in choices:
        lines.append("| " + " | ".join(choice) + " |")
    lines.extend(["", "[Trial metrics](results.csv)"])
    atomic_bytes(root / "report.md", ("\n".join(lines) + "\n").encode("utf-8"))


def backup(root, stage, state):
    folder = root / "backups"
    folder.mkdir(exist_ok=True)
    target = folder / (stage + ".zip")
    if target.exists():
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError("Corrupt stage backup")
        return
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("state.json", json_bytes(state))
        for path in (root / "experiment_config.yaml", root / "report.md", root / "results.csv",
                     *sorted((root / "jobs").glob("*/metrics.json"))):
            archive.write(path, path.relative_to(root))
    os.replace(tmp, target)
