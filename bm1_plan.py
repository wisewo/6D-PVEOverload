"""Frozen Phase B-M1 research plan, zero-redundancy DAG, experiment matrix, and runtime estimator.

Fixed final 5 models: persistence, mlr (OLS), lstm, patchtst, itransformer.
Excludes Model 2 implementation, Oracle/Router/Allocation/Phase C, and dropped Phase A candidates.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from collect_results import require
from dataset_smoke import DATASET_ID
from hpo import digest
from post_dag import DOMAINS, validate_graph
from post_forecast import PAIR
from post_review import CONFIG_HASH, SOURCE

BRANCH = "phase-b-m1"
PROJECT = "6D-PVEOverload/Phase-B-M1"
QUEUE = "lab-poc"
SEEDS = (20261209, 20261210, 20261211)
SAMPLE_SEED = 162412

FINAL_MODELS = ("persistence", "mlr", "lstm", "patchtst", "itransformer")
DETERMINISTIC_MODELS = ("persistence", "mlr")
NEURAL_MODELS = ("lstm", "patchtst", "itransformer")
HISTORIES = (6, 12, 24, 48)
AUX_INPUT_SETS = (
    ("cpu_mean", "mem_mean", "cpu_max"),
    ("cpu_mean", "mem_mean", "mem_max"),
    ("cpu_mean", "mem_mean", "cpu_max", "mem_max"),
)
UM_CONDITIONS = (
    ("U-CPU", ("cpu_mean",), ("cpu_mean",)),
    ("U-MEM", ("mem_mean",), ("mem_mean",)),
    ("M-CPU", ("cpu_mean", "mem_mean"), ("cpu_mean",)),
    ("M-MEM", ("cpu_mean", "mem_mean"), ("mem_mean",)),
    ("M-Joint", ("cpu_mean", "mem_mean"), ("cpu_mean", "mem_mean")),
)

BM1_PROTOCOL = dict(
    schema="phase-bm1-v1",
    dataset_id=DATASET_ID,
    source_commit=SOURCE,
    source_config=CONFIG_HASH,
    queue=QUEUE,
    parallelism=18,
    project=PROJECT,
    branch=BRANCH,
    models=list(FINAL_MODELS),
    seeds=list(SEEDS),
    sample_seed=SAMPLE_SEED,
    inference_batch=512,
    servers_per_local_job=20,
    bootstrap=4999,
    minimum_servers=8,
    minimum_windows=100,
    ols_rcond=1e-12,
    histories=list(HISTORIES),
    aux_input_sets=[list(s) for s in AUX_INPUT_SETS],
    disk_io_excluded_reason="Absent in preprocessed-v1.6 Parquet files for both Alibaba and Borg",
)

# Real measured ClearML wall-clock seconds (incl. ~246s agent overhead) from Phase A+3 & A-X.
ESTIMATED_WALL_SECONDS = {
    ("bm1_smoke", "cpu", "alibaba", "mlr"): 255.0,
    ("bm1_smoke", "cuda", "borg", "lstm"): 265.0,
    ("bm1_mlr", "cpu", "alibaba", "mlr"): 255.0,
    ("bm1_mlr", "cpu", "borg", "mlr"): 370.0,
    ("bm1_local_mlr", "cpu", "alibaba", "mlr"): 270.0,
    ("bm1_local_mlr", "cpu", "borg", "mlr"): 330.0,
    ("bm1_local_neural", "cuda", "alibaba", "lstm"): 340.0,
    ("bm1_local_neural", "cuda", "alibaba", "patchtst"): 390.0,
    ("bm1_local_neural", "cuda", "alibaba", "itransformer"): 390.0,
    ("bm1_local_neural", "cuda", "borg", "lstm"): 520.0,
    ("bm1_local_neural", "cuda", "borg", "patchtst"): 460.0,
    ("bm1_local_neural", "cuda", "borg", "itransformer"): 440.0,
    ("bm1_cross", "cpu", "alibaba", "mlr"): 255.0,
    ("bm1_cross", "cpu", "borg", "mlr"): 270.0,
    ("bm1_cross", "cuda", "alibaba", "lstm"): 250.0,
    ("bm1_cross", "cuda", "alibaba", "patchtst"): 255.0,
    ("bm1_cross", "cuda", "alibaba", "itransformer"): 255.0,
    ("bm1_cross", "cuda", "borg", "lstm"): 270.0,
    ("bm1_cross", "cuda", "borg", "patchtst"): 270.0,
    ("bm1_cross", "cuda", "borg", "itransformer"): 270.0,
    ("bm1_m2_export", "cpu", "alibaba", "persistence"): 250.0,
    ("bm1_m2_export", "cpu", "borg", "persistence"): 365.0,
    ("bm1_m2_export", "cpu", "alibaba", "mlr"): 255.0,
    ("bm1_m2_export", "cpu", "borg", "mlr"): 375.0,
    ("bm1_m2_export", "cuda", "alibaba", "lstm"): 250.0,
    ("bm1_m2_export", "cuda", "alibaba", "patchtst"): 255.0,
    ("bm1_m2_export", "cuda", "alibaba", "itransformer"): 255.0,
    ("bm1_m2_export", "cuda", "borg", "lstm"): 450.0,
    ("bm1_m2_export", "cuda", "borg", "patchtst"): 445.0,
    ("bm1_m2_export", "cuda", "borg", "itransformer"): 460.0,
    ("bm1_peak_analysis", "cpu", "alibaba", "all"): 520.0,
    ("bm1_peak_analysis", "cpu", "borg", "all"): 960.0,
}


def device_for(model: str) -> str:
    return "cpu" if model in DETERMINISTIC_MODELS else "cuda"


def add_node(graph: dict, kind: str, device: str, deps=(), **args) -> str:
    node = dict(kind=kind, device=device, deps=list(deps), args=args)
    key = kind + "-" + digest(node)[:24]
    require(graph.setdefault(key, node) == node, "Phase B-M1 node identity collision")
    return key


def load_prior_assets(plus_root: Path, ax_root: Path):
    """Read-only load of verified A+3 checkpoints, A-X Day 5 predictions, features, and server lists."""
    plus_root, ax_root = Path(plus_root), Path(ax_root)
    plus_manifest_path = plus_root / "checkpoint_manifest.json"
    ax_manifest_path = ax_root / "published" / "experiment_manifest.json"
    ax_graph_path = ax_root / "evaluation" / "graph.json"
    ax_state_path = ax_root / "evaluation" / "state.json"
    bc_plan_path = ax_root / "published" / "phase_bc_plan.json"

    cm = json.loads(plus_manifest_path.read_bytes())
    em = json.loads(ax_manifest_path.read_bytes())
    ax_graph = json.loads(ax_graph_path.read_bytes())
    ax_state = json.loads(ax_state_path.read_bytes())
    bc_plan = json.loads(bc_plan_path.read_bytes())

    from data_pipeline import file_sha256

    require(cm["schema"] == "phase-plus-final-v1" and len(cm["checkpoints"]) == 54, "Invalid A+ manifest")
    require(em["checkpoint_manifest_sha256"] == file_sha256(plus_manifest_path), "A+/A-X manifest mismatch")

    refs = {}
    for c in cm["checkpoints"]:
        j = c["job"]
        if j["model"] in NEURAL_MODELS:
            refs[j["dataset"], j["model"], j["seed"]] = c
    require(len(refs) == len(DOMAINS) * len(NEURAL_MODELS) * len(SEEDS), "Missing A+3 neural checkpoints")

    ax_preds = {}
    ax_features = {}
    for k, node in ax_graph.items():
        r = ax_state["jobs"][k]["receipt"]
        require(ax_state["jobs"][k]["status"] == "verified", "Incomplete A-X evaluation")
        if node["kind"] == "ax_predict":
            a = node["args"]
            if a["model"] in ("persistence", *NEURAL_MODELS) and a["variant"] == "native":
                ax_preds[a["dataset"], a["model"], a["seed"]] = dict(
                    node=k,
                    task_id=r["task_id"],
                    predictions_sha256=r["files"]["predictions"],
                    result_sha256=r["files"]["result"],
                    identity=r["identity"],
                )
        elif node["kind"] == "ax_features":
            ds = node["args"]["dataset"]
            ax_features[ds] = dict(
                node=k,
                task_id=r["task_id"],
                features_sha256=r["files"]["features"],
                result_sha256=r["files"]["result"],
                identity=r["identity"],
            )
    require(len(ax_preds) == 20, f"Expected 20 reusable A-X Day 5 native predictions, got {len(ax_preds)}")
    require(set(ax_features) == set(DOMAINS), "Missing A-X features")

    servers = bc_plan["plan"]["eligible"]
    require(set(servers) == set(DOMAINS) and all(len(servers[ds]) > 0 for ds in DOMAINS), "Invalid eligible server list")

    provenance = dict(
        plus_revision=cm["revision"],
        plus_token=cm["token"],
        plus_manifest_sha256=file_sha256(plus_manifest_path),
        ax_revision=em["revision"],
        ax_token=em["token"],
        ax_manifest_sha256=file_sha256(ax_manifest_path),
    )
    return refs, ax_preds, ax_features, servers, provenance


def build_smoke_graph(refs: dict) -> dict:
    """Two-node preflight smoke: 1 CPU OLS MLR (Alibaba) + 1 GPU LSTM (Borg) small-sample verification."""
    graph = {}
    add_node(graph, "bm1_smoke", "cpu", dataset="alibaba", model="mlr", train_cap=512, eval_cap=128)
    add_node(
        graph,
        "bm1_smoke",
        "cuda",
        dataset="borg",
        model="lstm",
        seed=SEEDS[0],
        anchor=refs["borg", "lstm", SEEDS[0]],
        train_cap=512,
        eval_cap=128,
    )
    validate_graph(graph)
    return graph


def default_options(**overrides) -> dict:
    opts = dict(
        opt_b1_exact_matched_neural=False,
        opt_b3_pooled_matched_borg=False,
        opt_b5_day6_export=False,
    )
    opts.update(overrides)
    return opts


def build_bm1_graph(
    refs: dict,
    ax_preds: dict,
    ax_features: dict,
    servers: Dict[str, Sequence[str]],
    *,
    options: Optional[dict] = None,
    servers_per_local_job: int = BM1_PROTOCOL["servers_per_local_job"],
) -> Tuple[dict, List[dict], List[dict]]:
    """Build the verified, zero-redundancy Phase B-M1 DAG plus experiment matrix and deduplication log."""
    opts = default_options(**(options or {}))
    graph = {}
    matrix: List[dict] = []
    dedup: List[dict] = []

    def record(phase, rq, study, dataset, model, seed, history, inputs, targets, status, device, node_key, note=""):
        matrix.append(
            dict(
                phase=phase,
                rq=rq,
                study=study,
                dataset=dataset,
                model=model,
                seed="" if seed is None else seed,
                history=history,
                inputs=",".join(inputs),
                targets=",".join(targets),
                execution=status,
                device=device,
                node_key=node_key or "",
                note=note,
            )
        )

    def log_dedup(phase, rq, study, model, count, reason):
        dedup.append(dict(phase=phase, rq=rq, study=study, model=model, avoided_tasks=count, reason=reason))

    # --- Reused RQ6 & RQ7 from Phase A-X ---
    record("A-X", "RQ6", "normalization_and_architecture_ablation", "alibaba+borg",
           "lstm,patchtst,itransformer", "3-seed", 24, PAIR, PAIR, "reused_ax", "none", None,
           "Verified A-X H1-H5 & ablation tables reused without retraining")
    record("A-X", "RQ7", "workload_stratified_performance", "alibaba+borg",
           "persistence,lstm,patchtst,itransformer", "3-seed/det", 24, PAIR, PAIR, "reused_ax", "none", None,
           "Verified A-X Day 5 workload strata reused; MLR added inside B5 peak/strata node")

    # --- Phase B0: Final 5-Model Baseline (RQ4, Day 5 h=24) ---
    b0_mlr = {}
    for ds in DOMAINS:
        # Reused persistence & 3 neural models from A+3 / A-X
        record("B0", "RQ4", "baseline_global", ds, "persistence", None, 24, PAIR, PAIR,
               "reused_ax", "none", ax_preds[ds, "persistence", None]["node"],
               "Reuses verified A-X Day 5 predictions.npy")
        for m in NEURAL_MODELS:
            for s in SEEDS:
                record("B0", "RQ4", "baseline_global", ds, m, s, 24, PAIR, PAIR,
                       "reused_ax", "none", ax_preds[ds, m, s]["node"],
                       "Reuses verified A+3 checkpoint and A-X Day 5 predictions.npy")
        # New OLS MLR global fit + Day 5 predictions
        k = add_node(
            graph, "bm1_mlr", "cpu",
            phase="B0", rq="RQ4", study="baseline_global",
            dataset=ds, model="mlr", seed=None, history=24, horizon=6,
            inputs=list(PAIR), targets=list(PAIR),
        )
        b0_mlr[ds] = k
        record("B0", "RQ4", "baseline_global", ds, "mlr", None, 24, PAIR, PAIR,
               "required_new", "cpu", k, "OLS MLR Day 1-3 fit + Day 5 h=24 & h=48-common eval + predictions.npy")

    log_dedup("B0", "RQ4", "baseline_global", "lstm,patchtst,itransformer", 18,
              "Reused 18 verified A+3 checkpoints (0 neural retraining)")
    log_dedup("B0", "RQ4", "baseline_global", "persistence,lstm,patchtst,itransformer", 20,
              "Reused 20 verified A-X Day 5 predictions.npy arrays")
    log_dedup("B0", "RQ4", "baseline_global", "persistence,mlr", 4,
              "Deterministic models: no meaningless 3-seed repetition")

    # --- Phase B1: Local vs Global (RQ2 — Top Priority, all 100 Alibaba + 100 Borg servers) ---
    for ds in DOMAINS:
        srv_list = list(servers[ds])
        # Persistence is parameter-free: no local/global duplication
        record("B1", "RQ2", "local_vs_global", ds, "persistence", None, 24, PAIR, PAIR,
               "excluded_invariant", "none", None, "Parameter-free baseline; identical under Local and Global")
        # MLR: all 100 local + 100 exact matched global + median matched global in 1 CPU task per dataset
        k_mlr_loc = add_node(
            graph, "bm1_local_mlr", "cpu", [b0_mlr[ds]],
            phase="B1", rq="RQ2", study="local_vs_global",
            dataset=ds, model="mlr", seed=None, history=24, horizon=6,
            inputs=list(PAIR), targets=list(PAIR), servers=srv_list,
        )
        record("B1", "RQ2", "local_vs_global", ds, "mlr", None, 24, PAIR, PAIR,
               "required_new", "cpu", k_mlr_loc,
               f"All {len(srv_list)} local OLS MLR + exact & median sample-size-matched global MLR")

        for m in NEURAL_MODELS:
            for s in SEEDS:
                ref = refs[ds, m, s]
                # 5 batches of 20 servers covering all 100 servers
                for batch_idx, start in enumerate(range(0, len(srv_list), servers_per_local_job)):
                    batch_srvs = srv_list[start:start + servers_per_local_job]
                    k_loc = add_node(
                        graph, "bm1_local_neural", "cuda",
                        phase="B1", rq="RQ2", study="local",
                        dataset=ds, model=m, seed=s, history=24, horizon=6,
                        inputs=list(PAIR), targets=list(PAIR),
                        servers=batch_srvs, batch_index=batch_idx, mode="local", anchor=ref,
                    )
                    record("B1", "RQ2", f"local_batch_{batch_idx}", ds, m, s, 24, PAIR, PAIR,
                           "required_new", "cuda", k_loc,
                           f"Server-local training & Day 5 eval for {len(batch_srvs)} servers (per-server recovery)")

                # Required: Median-budget sample-size-controlled Global neural
                k_gm = add_node(
                    graph, "bm1_train_eval", "cuda",
                    phase="B1", rq="RQ2", study="global_matched_median",
                    dataset=ds, model=m, seed=s, history=24, horizon=6,
                    inputs=list(PAIR), targets=list(PAIR),
                    sources=[ds], eval_targets=[ds], sample_budget="median_server",
                    eval_common_history=24, anchor=ref,
                )
                record("B1", "RQ2", "global_matched_median", ds, m, s, 24, PAIR, PAIR,
                       "required_new", "cuda", k_gm,
                       "Global model subsampled to per-server median Day 1-3 window count across all servers")

                # Optional: Exact per-server N_s matched Global neural (100 models/seed)
                if opts["opt_b1_exact_matched_neural"]:
                    for batch_idx, start in enumerate(range(0, len(srv_list), servers_per_local_job)):
                        batch_srvs = srv_list[start:start + servers_per_local_job]
                        k_opt = add_node(
                            graph, "bm1_local_neural", "cuda",
                            phase="B1", rq="RQ2", study="global_matched_exact",
                            dataset=ds, model=m, seed=s, history=24, horizon=6,
                            inputs=list(PAIR), targets=list(PAIR),
                            servers=batch_srvs, batch_index=batch_idx, mode="global_matched_exact", anchor=ref,
                        )
                        record("B1", "RQ2", f"global_matched_exact_batch_{batch_idx}", ds, m, s, 24, PAIR, PAIR,
                               "optional_enabled", "cuda", k_opt,
                               f"Exact per-server N_s matched Global control for {len(batch_srvs)} servers")

    log_dedup("B1", "RQ2", "local_vs_global", "persistence", 2,
              "Parameter-free baseline has no Local/Global training difference")
    log_dedup("B1", "RQ2", "global_on_local", "lstm,patchtst,itransformer", 18,
              "Global per-server scores sliced directly from existing A-X Day 5 predictions.npy")

    # --- Phase B2: Univariate vs Multivariate (RQ1, Day 5 h=24) ---
    for ds in DOMAINS:
        for cond, inp, tgt in UM_CONDITIONS:
            if cond == "M-Joint":
                for m in FINAL_MODELS:
                    record("B2", "RQ1", cond, ds, m, None if m in DETERMINISTIC_MODELS else "3-seed",
                           24, inp, tgt, "reused_b0_ax", "none", None, "Identical to B0/A-X joint model")
                continue
            # Persistence: invariant
            record("B2", "RQ1", cond, ds, "persistence", None, 24, inp, tgt,
                   "excluded_invariant", "none", None, "Persistence uses only last value of target channel")
            # MLR: M-CPU and M-MEM are mathematically identical to M-Joint columns by OLS decoupling!
            if cond in ("U-CPU", "U-MEM"):
                k_umlr = add_node(
                    graph, "bm1_train_eval", "cpu",
                    phase="B2", rq="RQ1", study=cond,
                    dataset=ds, model="mlr", seed=None, history=24, horizon=6,
                    inputs=list(inp), targets=list(tgt),
                    sources=[ds], eval_targets=[ds], sample_budget="full", eval_common_history=24,
                )
                record("B2", "RQ1", cond, ds, "mlr", None, 24, inp, tgt,
                       "required_new", "cpu", k_umlr, "Univariate OLS MLR")
            else:
                record("B2", "RQ1", cond, ds, "mlr", None, 24, inp, tgt,
                       "excluded_equivalent", "none", b0_mlr[ds],
                       "OLS normal equations decouple exactly by output column: M-CPU==M-Joint[cpu], M-MEM==M-Joint[mem]")

            for m in NEURAL_MODELS:
                if m == "patchtst" and cond in ("M-CPU", "M-MEM"):
                    record("B2", "RQ1", cond, ds, m, "3-seed", 24, inp, tgt,
                           "excluded_equivalent", "none", None,
                           "PatchTST is strictly channel-independent (reads target channel only): M-CPU==U-CPU, M-MEM==U-MEM")
                    continue
                for s in SEEDS:
                    k_um = add_node(
                        graph, "bm1_train_eval", "cuda",
                        phase="B2", rq="RQ1", study=cond,
                        dataset=ds, model=m, seed=s, history=24, horizon=6,
                        inputs=list(inp), targets=list(tgt),
                        sources=[ds], eval_targets=[ds], sample_budget="full",
                        eval_common_history=24, anchor=refs[ds, m, s],
                    )
                    record("B2", "RQ1", cond, ds, m, s, 24, inp, tgt,
                           "required_new", "cuda", k_um, f"Phase B2 {cond} unified train+Day5 eval")

    log_dedup("B2", "RQ1", "M-Joint", "all_5_models", 20, "Reused from B0/A-X native joint forecasts")
    log_dedup("B2", "RQ1", "M-CPU,M-MEM", "mlr", 4, "OLS column decoupling: identical to M-Joint output slices")
    log_dedup("B2", "RQ1", "M-CPU,M-MEM", "patchtst", 12, "Channel-independent PatchTST: M-CPU==U-CPU, M-MEM==U-MEM")
    log_dedup("B2", "RQ1", "U/M", "persistence", 8, "Parameter-free baseline depends only on target channel")

    # --- Phase B3: Cross-domain & Pooled Learning (RQ3, Day 5 h=24) ---
    for src in DOMAINS:
        tgt = next(d for d in DOMAINS if d != src)
        # In-domain reused
        record("B3", "RQ3", f"in_domain_{src}", src, "all_5_models", "3-seed/det", 24, PAIR, PAIR,
               "reused_b0_ax", "none", None, "Reused from B0/A-X in-domain Day 5 evaluation")
        # Cross-domain: persistence invariant
        record("B3", "RQ3", f"cross_{src}_to_{tgt}", tgt, "persistence", None, 24, PAIR, PAIR,
               "excluded_invariant", "none", None, "Parameter-free baseline has no source-domain weights or stats")
        # Cross-domain MLR (uses source B0 checkpoint + source stats strictly!)
        k_cmlr = add_node(
            graph, "bm1_cross", "cpu", [b0_mlr[src]],
            phase="B3", rq="RQ3", study="cross_domain",
            dataset=src, source_domain=src, target_domain=tgt,
            model="mlr", seed=None, history=24, horizon=6,
            inputs=list(PAIR), targets=list(PAIR),
        )
        record("B3", "RQ3", f"cross_{src}_to_{tgt}", tgt, "mlr", None, 24, PAIR, PAIR,
               "required_new", "cpu", k_cmlr, "Cross-domain eval using source checkpoint & source stats only")
        for m in NEURAL_MODELS:
            for s in SEEDS:
                k_cn = add_node(
                    graph, "bm1_cross", "cuda",
                    phase="B3", rq="RQ3", study="cross_domain",
                    dataset=src, source_domain=src, target_domain=tgt,
                    model=m, seed=s, history=24, horizon=6,
                    inputs=list(PAIR), targets=list(PAIR),
                    anchor=refs[src, m, s],
                )
                record("B3", "RQ3", f"cross_{src}_to_{tgt}", tgt, m, s, 24, PAIR, PAIR,
                       "required_new", "cuda", k_cn, "Cross-domain eval using A+3 source checkpoint & stats only")

    # Pooled Learning (each trains once and evaluates on BOTH Alibaba & Borg Day 5!)
    pooled_arms = [
        ("pooled_full", "full", "borg", "required_new",
         "Full Alibaba (1.22M) + Full Borg (5.28M) = 6.50M windows; Borg-scale A+3 config"),
        ("pooled_balanced", "balanced_min", "alibaba", "required_new",
         "Balanced 50:50 (1.22M Alibaba + 1.22M Borg = 2.43M windows); Alibaba A+3 config"),
        ("pooled_matched_alibaba", "matched_alibaba", "alibaba", "required_new",
         "50:50 matched to exact Alibaba single-domain count (608.6k+608.6k = 1.22M); Alibaba A+3 config"),
    ]
    if opts["opt_b3_pooled_matched_borg"]:
        pooled_arms.append(
            ("pooled_matched_borg", "matched_borg", "borg", "optional_enabled",
             "Matched to exact Borg single-domain count (1.22M Ali + 4.06M Borg = 5.28M, no oversampling); Borg A+3 config")
        )
    for arm_name, budget_mode, ref_ds, status_label, note in pooled_arms:
        k_pmlr = add_node(
            graph, "bm1_train_eval", "cpu",
            phase="B3", rq="RQ3", study=arm_name,
            dataset=ref_ds, model="mlr", seed=None, history=24, horizon=6,
            inputs=list(PAIR), targets=list(PAIR),
            sources=list(DOMAINS), eval_targets=list(DOMAINS),
            sample_budget=budget_mode, eval_common_history=24,
        )
        record("B3", "RQ3", arm_name, "alibaba+borg", "mlr", None, 24, PAIR, PAIR,
               status_label, "cpu", k_pmlr, note)
        for m in NEURAL_MODELS:
            for s in SEEDS:
                k_pn = add_node(
                    graph, "bm1_train_eval", "cuda",
                    phase="B3", rq="RQ3", study=arm_name,
                    dataset=ref_ds, model=m, seed=s, history=24, horizon=6,
                    inputs=list(PAIR), targets=list(PAIR),
                    sources=list(DOMAINS), eval_targets=list(DOMAINS),
                    sample_budget=budget_mode, eval_common_history=24,
                    anchor=refs[ref_ds, m, s],
                )
                record("B3", "RQ3", arm_name, "alibaba+borg", m, s, 24, PAIR, PAIR,
                       status_label, "cuda", k_pn, note)

    log_dedup("B3", "RQ3", "in_domain", "all_5_models", 20, "Reused in-domain Day 5 evaluations from B0/A-X")
    log_dedup("B3", "RQ3", "pooled_dual_target_score", "mlr,lstm,patchtst,itransformer", 60,
              "Unified train+dual-target eval avoids 2 separate b_score tasks per pooled checkpoint")

    # --- Phase B4: Input History (h=6,12,24,48) & Input Features Ablations (RQ5, independent one-axis) ---
    for ds in DOMAINS:
        # B4-a: History ablation on exact common Day 5 h=48 cohort
        record("B4-history", "RQ5", "history_ablation", ds, "persistence", None, "6,12,24,48", PAIR, PAIR,
               "excluded_invariant", "none", None, "Persistence depends only on t; invariant to history length on common cohort")
        record("B4-history", "RQ5", "history_24", ds, "mlr,lstm,patchtst,itransformer", "3-seed/det", 24, PAIR, PAIR,
               "reused_sliced_h48", "none", None, "h=24 anchor sliced onto exact h=48 Day 5 common origins without re-inference")
        for h in HISTORIES:
            if h == 24:
                continue
            k_hmlr = add_node(
                graph, "bm1_train_eval", "cpu",
                phase="B4", rq="RQ5", study=f"history_{h}",
                dataset=ds, model="mlr", seed=None, history=h, horizon=6,
                inputs=list(PAIR), targets=list(PAIR),
                sources=[ds], eval_targets=[ds], sample_budget="full", eval_common_history=48,
            )
            record("B4-history", "RQ5", f"history_{h}", ds, "mlr", None, h, PAIR, PAIR,
                   "required_new", "cpu", k_hmlr, f"OLS MLR h={h} evaluated on common Day 5 h=48 cohort")
            for m in NEURAL_MODELS:
                for s in SEEDS:
                    k_hn = add_node(
                        graph, "bm1_train_eval", "cuda",
                        phase="B4", rq="RQ5", study=f"history_{h}",
                        dataset=ds, model=m, seed=s, history=h, horizon=6,
                        inputs=list(PAIR), targets=list(PAIR),
                        sources=[ds], eval_targets=[ds], sample_budget="full",
                        eval_common_history=48, anchor=refs[ds, m, s],
                    )
                    record("B4-history", "RQ5", f"history_{h}", ds, m, s, h, PAIR, PAIR,
                           "required_new", "cuda", k_hn, f"{m} h={h} evaluated on common Day 5 h=48 cohort")

        # B4-b: Feature ablation on Day 5 h=24 cohort
        record("B4-features", "RQ5", "features_base", ds, "all_5_models", "3-seed/det", 24, PAIR, PAIR,
               "reused_b0_ax", "none", None, "Base [cpu_mean, mem_mean] reused from B0/A-X")
        record("B4-features", "RQ5", "features_disk_io", ds, "all_5_models", "all", 24,
               ("cpu_mean", "mem_mean", "disk_io"), PAIR, "excluded_unavailable", "none", None,
               BM1_PROTOCOL["disk_io_excluded_reason"])
        for feat_set in AUX_INPUT_SETS:
            tag = "feat_" + "+".join(c for c in feat_set if c not in PAIR)
            record("B4-features", "RQ5", tag, ds, "persistence", None, 24, feat_set, PAIR,
                   "excluded_invariant", "none", None, "Persistence ignores auxiliary inputs")
            record("B4-features", "RQ5", tag, ds, "patchtst", "3-seed", 24, feat_set, PAIR,
                   "excluded_architectural", "none", None,
                   "Channel-independent PatchTST reads target channels only; auxiliary features unused without altering architecture")
            k_fmlr = add_node(
                graph, "bm1_train_eval", "cpu",
                phase="B4", rq="RQ5", study=tag,
                dataset=ds, model="mlr", seed=None, history=24, horizon=6,
                inputs=list(feat_set), targets=list(PAIR),
                sources=[ds], eval_targets=[ds], sample_budget="full", eval_common_history=24,
            )
            record("B4-features", "RQ5", tag, ds, "mlr", None, 24, feat_set, PAIR,
                   "required_new", "cpu", k_fmlr, f"OLS MLR with {list(feat_set)}")
            for m in ("lstm", "itransformer"):
                for s in SEEDS:
                    k_fn = add_node(
                        graph, "bm1_train_eval", "cuda",
                        phase="B4", rq="RQ5", study=tag,
                        dataset=ds, model=m, seed=s, history=24, horizon=6,
                        inputs=list(feat_set), targets=list(PAIR),
                        sources=[ds], eval_targets=[ds], sample_budget="full",
                        eval_common_history=24, anchor=refs[ds, m, s],
                    )
                    record("B4-features", "RQ5", tag, ds, m, s, 24, feat_set, PAIR,
                           "required_new", "cuda", k_fn, f"{m} with {list(feat_set)}")

    log_dedup("B4", "RQ5", "history_24_common", "all_5_models", 22,
              "h=24 predictions sliced directly onto common h=48 origins (0 re-inference)")
    log_dedup("B4", "RQ5", "input_features", "patchtst", 18,
              "Channel-independent PatchTST ignores auxiliary features; architecture preserved")
    log_dedup("B4", "RQ5", "input_features_disk_io", "all_5_models", 20,
              "Disk I/O absent from v1.6 Parquet files in both Alibaba and Borg")

    # --- Phase B5: Model 2 Interface (Day 4 m2_train) & Day 5 Peak 30-min Analysis ---
    export_splits = ["m2_train"] + (["test"] if opts["opt_b5_day6_export"] else [])
    for ds in DOMAINS:
        for split in export_splits:
            status_label = "required_new" if split == "m2_train" else "optional_enabled"
            k_p = add_node(
                graph, "bm1_m2_export", "cpu",
                phase="B5", rq="Model2", study=f"m2_export_{split}",
                dataset=ds, split=split, model="persistence", seed=None,
                history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
            )
            record("B5", "Model2", f"m2_export_{split}", ds, "persistence", None, 24, PAIR, PAIR,
                   status_label, "cpu", k_p, f"Standardized Model 2 forecast export on {split}")
            k_m = add_node(
                graph, "bm1_m2_export", "cpu", [b0_mlr[ds]],
                phase="B5", rq="Model2", study=f"m2_export_{split}",
                dataset=ds, split=split, model="mlr", seed=None,
                history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
            )
            record("B5", "Model2", f"m2_export_{split}", ds, "mlr", None, 24, PAIR, PAIR,
                   status_label, "cpu", k_m, f"Standardized Model 2 OLS MLR forecast export on {split}")
            for m in NEURAL_MODELS:
                for s in SEEDS:
                    k_n = add_node(
                        graph, "bm1_m2_export", "cuda",
                        phase="B5", rq="Model2", study=f"m2_export_{split}",
                        dataset=ds, split=split, model=m, seed=s,
                        history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
                        anchor=refs[ds, m, s],
                    )
                    record("B5", "Model2", f"m2_export_{split}", ds, m, s, 24, PAIR, PAIR,
                           status_label, "cuda", k_n, f"Standardized Model 2 {m} forecast export on {split}")

        # Day 5 Peak 30-min analysis + B0/B1-global/B4-h24-common server stats + MLR RQ7 workload strata!
        ax_ds_preds = {
            f"{m}|{'' if s is None else s}": ax_preds[ds, m, s]
            for (d0, m, s) in ax_preds if d0 == ds
        }
        k_pk = add_node(
            graph, "bm1_peak_analysis", "cpu", [b0_mlr[ds]],
            phase="B5", rq="Model2+RQ4+RQ7", study="day5_peak_and_anchor_stats",
            dataset=ds, model="all", seed=None, history=24, horizon=6,
            inputs=list(PAIR), targets=list(PAIR),
            ax_predictions=ax_ds_preds, ax_features=ax_features[ds],
        )
        record("B5", "Model2+RQ4+RQ7", "day5_peak_and_anchor_stats", ds, "all_5_models", "3-seed/det", 24, PAIR, PAIR,
               "required_new", "cpu", k_pk,
               "Reuses 10 A-X Day 5 predictions.npy + B0 MLR + A-X features.npz for Peak 30-min, h=48 slice, & MLR strata")

    log_dedup("B5", "Model2", "day5_val_export", "all_5_models", 22,
              "Day 5 Model 2 bundle directly reuses 20 A-X + 2 B0 predictions.npy (0 re-inference)")

    validate_graph(graph)
    return graph, matrix, dedup


def node_estimated_seconds(node: dict) -> float:
    kind, dev, a = node["kind"], node["device"], node["args"]
    ds, m = a.get("dataset", ""), a.get("model", "")
    direct = ESTIMATED_WALL_SECONDS.get((kind, dev, ds, m))
    if direct is not None:
        return direct
    if kind == "bm1_train_eval":
        study = a.get("study", "")
        if m == "mlr":
            if study == "pooled_full":
                return 310.0
            if study.startswith("pooled_"):
                return 275.0
            return 260.0
        # Neural base wall seconds from real A+3 / A-X measurements
        ali_base = {"lstm": 250.0, "patchtst": 385.0, "itransformer": 390.0}[m]
        borg_base = {"lstm": 1280.0, "patchtst": 875.0, "itransformer": 855.0}[m]
        if study == "global_matched_median":
            return 255.0 if ds == "alibaba" else 275.0
        if study == "pooled_full":
            return borg_base * 1.18
        if study == "pooled_balanced":
            return {"lstm": 450.0, "patchtst": 560.0, "itransformer": 530.0}[m]
        if study == "pooled_matched_alibaba":
            return ali_base * 1.05
        if study == "pooled_matched_borg":
            return borg_base * 1.05
        base = ali_base if ds == "alibaba" else borg_base
        if study in ("U-CPU", "U-MEM") and m == "patchtst":
            return 246.0 + 0.55 * (base - 246.0)
        if study == "history_6":
            return 246.0 + 0.65 * (base - 246.0)
        if study == "history_12":
            return 246.0 + 0.80 * (base - 246.0)
        if study == "history_48":
            return 246.0 + 1.45 * (base - 246.0)
        if study.startswith("feat_"):
            return 246.0 + 1.10 * (base - 246.0)
        return base
    return 300.0


def summarize_plan(graph: dict, smoke: dict, dedup: List[dict]) -> dict:
    by_phase = defaultdict(lambda: Counter())
    by_kind = defaultdict(lambda: Counter())
    by_device = Counter()
    worker_sec_by_phase = defaultdict(float)

    for n in smoke.values():
        by_phase["Smoke"][n["device"]] += 1
        by_kind[n["kind"]][n["device"]] += 1
        by_device[n["device"]] += 1
        worker_sec_by_phase["Smoke"] += node_estimated_seconds(n)

    for n in graph.values():
        ph = n["args"].get("phase", "Other")
        by_phase[ph][n["device"]] += 1
        by_kind[n["kind"]][n["device"]] += 1
        by_device[n["device"]] += 1
        worker_sec_by_phase[ph] += node_estimated_seconds(n)

    total_worker_sec = sum(worker_sec_by_phase.values())
    smoke_wall = max((node_estimated_seconds(n) for n in smoke.values()), default=0.0)
    main_worker_sec = total_worker_sec - sum(node_estimated_seconds(n) for n in smoke.values())

    def wall_hours(n_workers: int) -> dict:
        # Include ~12% tail/synchronization + 10 min local report/backup margin
        est_sec = smoke_wall + (main_worker_sec / n_workers) * 1.12 + 600.0
        return dict(
            workers=n_workers,
            optimistic_hours=round((smoke_wall + main_worker_sec / n_workers + 300.0) / 3600.0, 2),
            expected_hours=round(est_sec / 3600.0, 2),
            conservative_hours=round((smoke_wall + (main_worker_sec / n_workers) * 1.28 + 900.0) / 3600.0, 2),
        )

    return dict(
        total_tasks=len(smoke) + len(graph),
        smoke_tasks=len(smoke),
        main_tasks=len(graph),
        by_device=dict(by_device),
        by_phase={k: dict(v) for k, v in sorted(by_phase.items())},
        by_kind={k: dict(v) for k, v in sorted(by_kind.items())},
        initially_ready=sum(not n["deps"] for n in graph.values()),
        deduplicated_tasks_total=sum(d["avoided_tasks"] for d in dedup),
        deduplication_breakdown=dedup,
        worker_hours_by_phase={k: round(v / 3600.0, 2) for k, v in sorted(worker_sec_by_phase.items())},
        total_worker_hours=round(total_worker_sec / 3600.0, 2),
        eta_by_workers={
            "18_workers_full_cluster": wall_hours(18),
            "13_workers_shared_with_model2": wall_hours(13),
            "8_workers_minimum_recommended": wall_hours(8),
        },
    )


def build_approval_package(
    plus_root: Path,
    ax_root: Path,
    revision: str,
    *,
    options: Optional[dict] = None,
) -> dict:
    refs, ax_preds, ax_features, servers, provenance = load_prior_assets(plus_root, ax_root)
    opts = default_options(**(options or {}))
    smoke = build_smoke_graph(refs)
    graph, matrix, dedup = build_bm1_graph(refs, ax_preds, ax_features, servers, options=opts)
    plan_spec = dict(
        protocol=BM1_PROTOCOL,
        options=opts,
        provenance=provenance,
        servers={ds: len(v) for ds, v in servers.items()},
        smoke_nodes=sorted(smoke),
        main_nodes=sorted(graph),
    )
    approval_digest = digest(dict(revision=revision, plan=plan_spec))
    summary = summarize_plan(graph, smoke, dedup)
    return dict(
        schema="phase-bm1-approval-v1",
        status="awaiting user approval",
        revision=revision,
        approval_digest=approval_digest,
        plan=plan_spec,
        summary=summary,
        matrix=matrix,
    )
