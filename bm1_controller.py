"""Approval-gated distributed ClearML controller for Phase B-M1.

Refuses any remote ClearML task submission unless --approved-plan matches the exact
frozen Phase B-M1 approval digest for the clean phase-b-m1 revision.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

from filelock import FileLock

from bm1_plan import (
    BM1_PROTOCOL,
    BRANCH,
    PROJECT,
    build_approval_package,
    build_bm1_graph,
    build_smoke_graph,
    default_options,
    load_prior_assets,
)
from bm1_report import create_verified_backup, publish_bm1
from collect_results import atomic_bytes, json_bytes, require
from data_pipeline import file_sha256
from dataset_smoke import DATASET_ID
from hpo import canonical, digest, load_config
from orchestrator import checkpoint, git, open_state, transient
from post_controller import Backend, backup_stages, install, payload_for, progress, tick, verify_unit
from post_report import write_csv
from study_controller import ROOT, SOURCES, freeze

BM1_PRIORITY = (
    "bm1_smoke",
    "bm1_mlr",
    "bm1_local_mlr",
    "bm1_local_neural",
    "bm1_train_eval",
    "bm1_cross",
    "bm1_m2_export",
    "bm1_peak_analysis",
)


class BM1Backend(Backend):
    def submit_node(self, attempt, payload, previous, persist):
        params = {
            "Post/payload": canonical(payload),
            "Post/identity": digest(payload),
            "Post/previous": canonical(previous),
        }
        return self.reconcile_script(attempt, "bm1_worker.py", params, persist)


def bm1_session(root: Path, plan: dict):
    rev = git("rev-parse", "HEAD")
    require(
        not git("status", "--porcelain") and git("branch", "--show-current") == BRANCH,
        f"Phase B-M1 launch requires clean branch {BRANCH}",
    )
    remote = git("ls-remote", "--heads", "origin", BRANCH).split()
    require(remote and remote[0] == rev, f"Remote origin/{BRANCH} is not at controller revision")
    if (root / "run.json").exists():
        pinned = json.loads((root / "run.json").read_bytes())["revision"]
        git("merge-base", "--is-ancestor", pinned, rev)
        rev = pinned
    token = digest(dict(revision=rev, plan=plan))
    identity = dict(revision=rev, token=token, dataset_id=DATASET_ID)
    root.mkdir(parents=True, exist_ok=True)
    freeze(root, "run.json", dict(**identity, plan=plan))
    cfg = dict(load_config(), branch=BRANCH, project=PROJECT, queue=BM1_PROTOCOL["queue"])
    return identity, BM1Backend(cfg, rev)


def bm1_stage(root: Path, name: str, graph: dict, identity: dict, plan: dict, backend: BM1Backend, parallelism: int):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder, "graph.json", graph)
    state = open_state(folder, identity)
    install(graph, state)
    for k, e in state["jobs"].items():
        if e["status"] == "verified":
            verify_unit(folder / "units" / k, e["receipt"], payload_for(k, graph, state, plan, SOURCES))
    for label, sha in state.get("backup_hashes", {}).items():
        require(file_sha256(folder / "backups" / (label + ".zip")) == sha, "Damaged Phase B-M1 stage backup")
    priority = tuple(dict.fromkeys((*BM1_PRIORITY, *(n["kind"] for n in graph.values()))))
    check_at = 0.0
    while any(e["status"] != "verified" for e in state["jobs"].values()):
        require(not state["halt"], str(state["halt"]))
        try:
            if time.monotonic() >= check_at:
                state["preflight"] = backend.preflight()
                check_at = time.monotonic() + 300.0
            limit = min(parallelism, len(state["preflight"]["workers"]))
            status = tick(folder, state, graph, plan, SOURCES, backend, limit, priority=priority)
        except Exception as exc:
            if not transient(str(exc)) and str(exc) != "No workers listening on the lab queue":
                raise
            print("Retrying", type(exc).__name__, flush=True)
            time.sleep(30)
            continue
        progress(folder, state, graph)
        if name == "evaluation":
            backup_stages(folder, state, graph, {n["kind"]: n["kind"] for n in graph.values()})
        if status == "halted":
            raise RuntimeError(state["halt"])
        if status != "complete":
            time.sleep(load_config()["poll_seconds"])
    checkpoint(folder, state)
    backup_stages(folder, state, graph, {n["kind"]: name for n in graph.values()})
    return {k: json.loads((folder / "units" / k / "result.json").read_bytes()) for k in graph}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Approval-gated Phase B-M1 ClearML Controller")
    parser.add_argument("action", choices=["dry-run", "plan", "run", "republish"])
    parser.add_argument("--plus-root", type=Path, required=True, help="Verified Phase A+ study_results/plus directory")
    parser.add_argument("--ax-root", type=Path, required=True, help="Verified Phase A-X study_results/ax directory")
    parser.add_argument("--output", type=Path, default=ROOT / "bm1_results")
    parser.add_argument("--approved-plan", help="Exact approval_digest required for action=run")
    parser.add_argument("--parallelism", type=int, default=18, help="Max concurrent ClearML tasks (1-18)")
    parser.add_argument("--write-matrix", type=Path, help="Optional CSV path to write MODEL1_EXPERIMENT_MATRIX.csv")
    parser.add_argument("--opt-b1-exact-matched-neural", action="store_true")
    parser.add_argument("--opt-b3-pooled-matched-borg", action="store_true")
    parser.add_argument("--opt-b5-day6-export", action="store_true")
    args = parser.parse_args(argv)

    require(1 <= args.parallelism <= 18, "Parallelism must be between 1 and 18")
    opts = default_options(
        opt_b1_exact_matched_neural=args.opt_b1_exact_matched_neural,
        opt_b3_pooled_matched_borg=args.opt_b3_pooled_matched_borg,
        opt_b5_day6_export=args.opt_b5_day6_export,
    )
    rev = git("rev-parse", "HEAD")
    pkg = build_approval_package(args.plus_root.resolve(), args.ax_root.resolve(), rev, options=opts)

    if args.write_matrix:
        write_csv(args.write_matrix.resolve(), pkg["matrix"])

    if args.action in ("dry-run", "plan"):
        printable = {k: v for k, v in pkg.items() if k != "matrix"}
        printable["matrix_rows"] = len(pkg["matrix"])
        print(json.dumps(printable, indent=2, ensure_ascii=False))
        return 0

    if args.action == "republish":
        require(bool(args.approved_plan), "republish requires --approved-plan <digest>")
        root = args.output.resolve() / args.approved_plan
        run_meta = json.loads((root / "run.json").read_bytes())
        eval_folder = root / "evaluation"
        eval_state = json.loads((eval_folder / "state.json").read_bytes())
        graph = json.loads((eval_folder / "graph.json").read_bytes())
        require(
            all(e["status"] == "verified" for e in eval_state["jobs"].values())
            and set(eval_state["jobs"]) == set(graph),
            "Cannot republish: not all evaluation jobs are verified",
        )
        refs, ax_preds, ax_features, servers, provenance = load_prior_assets(args.plus_root.resolve(), args.ax_root.resolve())
        _, matrix, _ = build_bm1_graph(refs, ax_preds, ax_features, servers, options=run_meta["plan"]["options"])
        results = {k: json.loads((eval_folder / "units" / k / "result.json").read_bytes()) for k in graph}
        plus_ckpts = json.loads((args.plus_root.resolve() / "checkpoint_manifest.json").read_bytes())["checkpoints"]
        meta = dict(
            revision=run_meta["revision"],
            token=run_meta["token"],
            dataset_id=run_meta["dataset_id"],
            protocol=run_meta["plan"]["protocol"],
            options=run_meta["plan"]["options"],
            approval_digest=args.approved_plan,
            provenance=provenance,
            plus_checkpoints=[c for c in plus_ckpts if c["job"]["model"] in ("lstm", "patchtst", "itransformer")],
            tasks=eval_state["jobs"],
        )
        final = root / "published"
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp) / "published"
            publish_bm1(
                dest, eval_folder, graph, results, meta,
                ax_published_dir=args.ax_root.resolve() / "published",
                matrix_rows=matrix,
                plus_root=args.plus_root.resolve(),
                ax_root=args.ax_root.resolve(),
            )
            old_final = root / "published_prev"
            if old_final.exists():
                import shutil
                shutil.rmtree(old_final)
            if final.exists():
                final.rename(old_final)
            dest.rename(final)
            if old_final.exists():
                import shutil
                shutil.rmtree(old_final)
        receipt = create_verified_backup(root, final, overwrite=True)
        print("Phase B-M1 republished", final, "manifest", receipt["manifest"], "backup", receipt["sha256"], flush=True)
        return 0

    # Strict approval gate before ANY ClearML submission or output creation
    require(
        bool(args.approved_plan) and args.approved_plan == pkg["approval_digest"],
        "Phase B-M1 execution blocked: --approved-plan must match the exact frozen approval_digest",
    )
    refs, ax_preds, ax_features, servers, provenance = load_prior_assets(args.plus_root.resolve(), args.ax_root.resolve())
    smoke = build_smoke_graph(refs)
    graph, matrix, _ = build_bm1_graph(refs, ax_preds, ax_features, servers, options=opts)

    root = args.output.resolve() / args.approved_plan
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output.resolve() / "bm1.lock", timeout=0):
        freeze(root, "approval.json", {k: v for k, v in pkg.items() if k != "matrix"})
        identity, backend = bm1_session(root, pkg["plan"])
        bm1_stage(root, "smoke", smoke, identity, pkg["plan"], backend, min(2, args.parallelism))
        results = bm1_stage(root, "evaluation", graph, identity, pkg["plan"], backend, args.parallelism)

        eval_folder = root / "evaluation"
        plus_ckpts = json.loads((args.plus_root.resolve() / "checkpoint_manifest.json").read_bytes())["checkpoints"]
        meta = dict(
            **identity,
            protocol=BM1_PROTOCOL,
            options=opts,
            approval_digest=pkg["approval_digest"],
            provenance=provenance,
            plus_checkpoints=[c for c in plus_ckpts if c["job"]["model"] in ("lstm", "patchtst", "itransformer")],
            tasks=json.loads((eval_folder / "state.json").read_bytes())["jobs"],
        )
        final = root / "published"
        if not final.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                dest = Path(tmp) / "published"
                publish_bm1(
                    dest, eval_folder, graph, results, meta,
                    ax_published_dir=args.ax_root.resolve() / "published",
                    matrix_rows=matrix,
                    plus_root=args.plus_root.resolve(),
                    ax_root=args.ax_root.resolve(),
                )
                dest.rename(final)
        receipt = create_verified_backup(root, final)
        print("Phase B-M1 complete", final, "backup", receipt["sha256"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
