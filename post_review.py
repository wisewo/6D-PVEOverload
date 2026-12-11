"""Read the immutable Phase A contract, reconstruct promotion, and inspect Day 3 evidence."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json
import zipfile

from collect_results import require
from dataset_smoke import DATASET_ID
from hpo import STAGES, COUNTS, digest, load_config, make_stage, job_key
from orchestrator import verify_local

SOURCE = "97c2c61032050418bdbaee0d0273adeb33df7d17"
CONFIG_HASH = "bfedaedd5db882bcf41e293e1bc0351d52743d588453e93b0c0081cdb6c232a7"


def read_phase(root, complete):
    cfg = load_config()
    s = json.loads((root / "state.json").read_bytes())
    require((s["commit"], s["config_hash"], s["dataset_id"]) == (SOURCE, CONFIG_HASH, DATASET_ID)
            and digest(cfg) == CONFIG_HASH, "Unexpected Phase A source")
    if complete:
        require(not s["halt"] and s["finished"] == list(STAGES)
                and len(s["jobs"]) == sum(COUNTS.values()), "Phase A is incomplete or halted")
        with zipfile.ZipFile(root / "backups" / "A4.zip") as z:
            require(z.testzip() is None, "Invalid Phase A completion archive")
    if not complete and "A2" not in s["finished"]:
        return []
    previous, reports = [], []
    for stage in STAGES:
        if stage not in s["finished"]:
            break
        expected = make_stage(cfg, stage, previous)
        previous = []
        for job in expected:
            entry = s["jobs"][job_key(job)]
            require(entry["status"] == "verified" and entry["job"] == job, "Incomplete promotion lineage")
            previous.append(verify_local(root, s, entry))
        reports.extend(previous)
    return reports


def review(reports, budget):
    by = defaultdict(lambda: defaultdict(list))
    curves, groups = [], []
    for r in reports:
        j = r["job"]
        if j["stage"] not in ("A2", "A3"):
            continue
        by[j["dataset"], j["model"]][j["stage"]].append(r)
        for point in r["trace"]:
            curves.append(dict(dataset=j["dataset"], model=j["model"], stage=j["stage"],
                               candidate=j["candidate"], seed=j["seed"], **point))
    for (ds, model), stages in sorted(by.items()):
        def scores(rows):
            bins = defaultdict(list)
            for r in rows:
                bins[r["job"]["candidate"]].append(r["score"])
            return {k: mean(v) for k, v in bins.items()}
        a2, a3 = (scores(stages[k]) for k in ("A2", "A3"))
        ranks = [sorted(a, key=lambda k: (a[k], k)) for a in (a2, a3)]
        reasons, trials = [], []
        if a3 and ranks[0][0] != ranks[1][0]:
            reasons.append("promoted candidates reversed order")
        seed_winners = {}
        for seed in sorted({r["job"]["seed"] for r in stages["A3"]}):
            seed_scores = scores([r for r in stages["A3"] if r["job"]["seed"] == seed])
            seed_winners[str(seed)] = min(seed_scores, key=lambda k: (seed_scores[k], k))
        if len(set(seed_winners.values())) > 1:
            reasons.append("A3 seeds disagree on the winning candidate")
        for r in stages["A2"] + stages["A3"]:
            j = r["job"]
            limit = j["max_steps"]
            best_at_limit = sum(s == limit for s in r["best_steps"])
            tree = model == "lightgbm"
            trace = r["trace"]
            ran_to_limit = None if tree else len(trace) == limit
            tail_delta = None if tree or len(trace) < 2 else trace[-1]["day3_mae"] - trace[-2]["day3_mae"]
            trials.append(dict(stage=j["stage"], candidate=j["candidate"], seed=j["seed"], limit=limit,
                               ran_to_limit=ran_to_limit, best_at_limit=best_at_limit,
                               outputs=len(r["best_steps"]), final_mae_change=tail_delta))
            if j["stage"] == "A3" and (best_at_limit or (ran_to_limit and tail_delta is not None and tail_delta < 0)):
                reasons.append("validation optimum or improving curve at budget boundary")
        groups.append(dict(dataset=ds, model=model, ranks=[
            dict(candidate=k, a2_rank=i+1, a2_mae=a2[k],
                 a3_rank=ranks[1].index(k)+1 if k in a3 else None, a3_mean_mae=a3.get(k))
            for i,k in enumerate(ranks[0])], trials=trials, seed_winners=seed_winners, reasons=sorted(set(reasons)),
            decision=("await A3" if not a3 else "review additional HPO" if reasons else "retain budget"),
            proposal=(dict(budget) if reasons else None)))
    # Across architectures compare each stage's best setting on its own validation cohort.
    for ds in {g["dataset"] for g in groups}:
        subset = [g for g in groups if g["dataset"] == ds]
        for stage, field in (("a2","a2_mae"), ("a3","a3_mean_mae")):
            available = [(min(v[field] for v in g["ranks"] if v[field] is not None),g["model"],g)
                         for g in subset if any(v[field] is not None for v in g["ranks"])]
            for i, (_, _, g) in enumerate(sorted(available), 1):
                g[stage+"_model_rank"] = i
    return {"status": "await complete A2" if not groups else "await complete A3" if not any(g["seed_winners"] for g in groups) else "review ready",
            "groups": groups, "curves": curves,
            "tree_trace_scope": "Phase A records best iteration and MAE per head. Actual last iteration and per-round curves are unavailable.",
            "basis": "A2 fixed sample vs A3 full validation; only two promoted candidates have A3 ranks."}
