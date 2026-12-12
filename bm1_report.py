"""Assemble all verified Phase B-M1 worker results, run server-paired bootstrap & Holm correction,
reuse verified Phase A-X RQ6/RQ7 results, and publish final tables, figures, report, and backup.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Sequence

import numpy as np

from bm1_metrics import (
    apply_holm_by_family,
    load_server_stats,
    paired_server_bootstrap,
)
from bm1_plan import BM1_PROTOCOL, DOMAINS, FINAL_MODELS, NEURAL_MODELS, SEEDS
from collect_results import atomic_bytes, json_bytes, require
from data_pipeline import file_sha256
from post_report import write_csv


def _merge_server_blocks(blocks: List[dict]) -> dict:
    """Sum disjoint per-server stat blocks (e.g., 5 batches of 20 servers -> 100-server block)."""
    require(len(blocks) >= 1, "No server stat blocks to merge")
    first = blocks[0]
    merged = {k: np.array(v, copy=True) for k, v in first.items()}
    for b in blocks[1:]:
        require(np.array_equal(b["server_ids"], first["server_ids"]), "Server IDs differ across batches")
        require(np.array_equal(b["cohort"], first["cohort"]), "Cohort differs across batches")
        for field in ("counts", "abs_hc", "sq_hc", "peak_abs", "peak_sq",
                      "peak_under_cnt", "peak_under_sum", "peak_over_sum"):
            merged[field] += b[field]
    return merged


def _agg_seed(values: List[Optional[float]]):
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None, None
    return float(mean(clean)), (float(stdev(clean)) if len(clean) > 1 else None)


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    from scipy.stats import spearmanr
    rho, _ = spearmanr(x, y)
    return float(rho) if np.isfinite(rho) else None


def _make_figures(fig_dir: Path, tables: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. RQ4: 5-Model Comparison (Day 5 Micro MAE)
    mc = [r for r in tables["model_comparison"] if r.get("seed") == "mean" or r.get("n_seeds") == 1]
    if mc:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, ds in zip(axes, DOMAINS):
            rows = [r for r in mc if r["dataset"] == ds]
            order = [m for m in FINAL_MODELS if any(r["model"] == m for r in rows)]
            vals = [next(r["micro_mae"] for r in rows if r["model"] == m) for m in order]
            errs = [next((r.get("micro_mae_sd") or 0.0) for r in rows if r["model"] == m) for m in order]
            ax.bar(order, vals, yerr=errs, capsize=3, color="#2c6fbb")
            ax.set_title(f"{ds.capitalize()} — Day 5 Micro MAE")
            ax.set_ylabel("MAE (capacity fraction)")
            ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(fig_dir / "rq4_model_comparison.png", dpi=180)
        plt.close(fig)

    # 2. RQ2: Local vs Global per-server improvement distribution
    lg_srv = tables.get("local_global_per_server", [])
    if lg_srv:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, ds in zip(axes, DOMAINS):
            models = [m for m in ("mlr", *NEURAL_MODELS) if any(r["dataset"] == ds and r["model"] == m for r in lg_srv)]
            data = [
                [r["global_minus_local_mae"] for r in lg_srv if r["dataset"] == ds and r["model"] == m]
                for m in models
            ]
            if data:
                ax.boxplot(data, tick_labels=models, showfliers=False)
                ax.axhline(0.0, color="crimson", lw=1, ls="--")
                ax.set_title(f"{ds.capitalize()} — Global minus Local MAE (per server)")
                ax.set_ylabel("ΔMAE (< 0 favors Global)")
        fig.tight_layout()
        fig.savefig(fig_dir / "rq2_local_vs_global.png", dpi=180)
        plt.close(fig)

    # 3. RQ1: Univariate vs Multivariate
    um = tables["univariate_multivariate"]
    if um:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, ds in zip(axes, DOMAINS):
            conds = ["U-CPU", "M-CPU", "M-Joint-CPU", "U-MEM", "M-MEM", "M-Joint-MEM"]
            for m in ("mlr", *NEURAL_MODELS):
                sub = {r["condition_target"]: r["mae"] for r in um if r["dataset"] == ds and r["model"] == m}
                xs = [c for c in conds if c in sub]
                if xs:
                    ax.plot(xs, [sub[c] for c in xs], "o-", label=m)
            ax.set_title(f"{ds.capitalize()} — Univariate vs Multivariate")
            ax.set_ylabel("MAE (capacity fraction)")
            ax.tick_params(axis="x", rotation=25)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "rq1_univariate_multivariate.png", dpi=180)
        plt.close(fig)

    # 4. RQ3: Cross-domain & Pooled
    cd = tables["cross_domain"]
    pl = tables["pooled_learning"]
    if cd or pl:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, ds in zip(axes, DOMAINS):
            regimes = ["in_domain", "cross_domain", "pooled_matched_alibaba", "pooled_balanced", "pooled_full"]
            for m in ("mlr", *NEURAL_MODELS):
                vals = {}
                for r in cd:
                    if r["target_domain"] == ds and r["model"] == m:
                        vals[r["regime"]] = r["micro_mae"]
                for r in pl:
                    if r["target_domain"] == ds and r["model"] == m:
                        vals[r["regime"]] = r["micro_mae"]
                xs = [rg for rg in regimes if rg in vals]
                if xs:
                    ax.plot(xs, [vals[rg] for rg in xs], "o-", label=m)
            ax.set_title(f"Target: {ds.capitalize()} — Transfer & Pooled Learning")
            ax.set_ylabel("MAE (capacity fraction)")
            ax.tick_params(axis="x", rotation=25)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "rq3_cross_and_pooled.png", dpi=180)
        plt.close(fig)

    # 5. RQ5: Input History Ablation
    ih = tables["input_history"]
    if ih:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, ds in zip(axes, DOMAINS):
            for m in ("mlr", *NEURAL_MODELS):
                rows = sorted((r for r in ih if r["dataset"] == ds and r["model"] == m), key=lambda r: r["history"])
                if rows:
                    ax.plot([r["history"] for r in rows], [r["micro_mae"] for r in rows], "o-", label=m)
            ax.set_title(f"{ds.capitalize()} — Input History Length (common h=48 cohort)")
            ax.set_xlabel("Input history steps (5-min intervals)")
            ax.set_ylabel("MAE (capacity fraction)")
            ax.set_xticks([6, 12, 24, 48])
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "rq5_input_history.png", dpi=180)
        plt.close(fig)

    # 6. B5: Peak 30-min Under-Prediction Rate & Peak MAE
    pk = tables["peak_analysis"]
    if pk:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, ds in zip(axes, DOMAINS):
            rows = [r for r in pk if r["dataset"] == ds and r["resource"] == "cpu_mean"]
            order = [m for m in FINAL_MODELS if any(r["model"] == m for r in rows)]
            if order:
                rates = [next(r["under_prediction_rate"] * 100.0 for r in rows if r["model"] == m) for m in order]
                ax.bar(order, rates, color="#d95f02")
                ax.set_title(f"{ds.capitalize()} — CPU 30-min Peak Under-Prediction Rate")
                ax.set_ylabel("Under-prediction rate (%)")
                ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(fig_dir / "b5_peak_underprediction.png", dpi=180)
        plt.close(fig)


def publish_bm1(
    out: Path,
    eval_root: Path,
    graph: dict,
    results: dict,
    meta: dict,
    *,
    ax_published_dir: Optional[Path] = None,
    matrix_rows: Optional[List[dict]] = None,
):
    """Build all final Phase B-M1 CSVs, figures, MODEL1_FINAL_RESULTS.md, and experiment_manifest.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eval_root = Path(eval_root)

    # Load all server_stats.npz blocks keyed by node key
    stats_by_node = {}
    for k, n in graph.items():
        sp = eval_root / "units" / k / "server_stats.npz"
        if sp.exists():
            stats_by_node[k] = load_server_stats(sp)

    # Collect B5 anchor server stats (20 A-X + 2 B0 MLR) for h=24 and h=48-common
    anchor_h24_stats = defaultdict(list)  # (ds, model) -> list of server_stat blocks across seeds
    anchor_h48_stats = defaultdict(list)
    anchor_h24_evals = defaultdict(list)
    anchor_h48_evals = defaultdict(list)
    mlr_strata_rows = []
    b0_costs = {}

    for k, n in graph.items():
        kind, a = n["kind"], n["args"]
        r = results[k]
        if kind == "bm1_mlr":
            b0_costs[a["dataset"], "mlr", None] = dict(
                training_seconds=r["training_seconds"],
                training_peak_gpu_bytes=None,
                inference_seconds=r["day5_h24"]["inference_seconds"],
                inference_peak_gpu_bytes=None,
                torch_parameters=r["torch_parameters"],
                checkpoint_bytes=r["checkpoint_bytes"],
            )
        elif kind == "bm1_peak_analysis":
            ds = a["dataset"]
            mlr_strata_rows.extend(r["mlr_strata"])
            sb = stats_by_node[k]
            for tag, ev in r["models_h24"].items():
                anchor_h24_evals[ds, ev["model"]].append(ev)
                anchor_h24_stats[ds, ev["model"]].append(sb[f"h24__{tag}"])
            for tag, ev in r["models_h48_common"].items():
                anchor_h48_evals[ds, ev["model"]].append(ev)
                anchor_h48_stats[ds, ev["model"]].append(sb[f"h48__{tag}"])

    # Lookup A+3 training costs from meta["plus_checkpoints"]
    ckpt_meta = {}
    for c in meta.get("plus_checkpoints", []):
        j = c["job"]
        ckpt_meta[j["dataset"], j["model"], j["seed"]] = c

    # 1. model_comparison.csv (B0 / RQ4)
    model_comparison = []
    for ds in DOMAINS:
        for m in FINAL_MODELS:
            evs = anchor_h24_evals[ds, m]
            if not evs:
                continue
            mae_m, mae_sd = _agg_seed([e["micro_mae"] for e in evs])
            rmse_m, rmse_sd = _agg_seed([e["micro_rmse"] for e in evs])
            cpu_mae, cpu_mae_sd = _agg_seed([e["metrics"]["cpu_mean"]["mae"] for e in evs])
            cpu_rmse, _ = _agg_seed([e["metrics"]["cpu_mean"]["rmse"] for e in evs])
            mem_mae, mem_mae_sd = _agg_seed([e["metrics"]["mem_mean"]["mae"] for e in evs])
            mem_rmse, _ = _agg_seed([e["metrics"]["mem_mean"]["rmse"] for e in evs])
            wm_mae, _ = _agg_seed([e["workload_macro_mae"] for e in evs])
            wm_rmse, _ = _agg_seed([e["workload_macro_rmse"] for e in evs])
            sm_mae, _ = _agg_seed([e["server_macro_mae"] for e in evs])
            sm_rmse, _ = _agg_seed([e["server_macro_rmse"] for e in evs])

            train_secs, peak_gpu, params_list, ckpt_bytes = [], [], [], []
            if m == "mlr":
                c0 = b0_costs.get((ds, "mlr", None), {})
                train_secs.append(c0.get("training_seconds"))
                params_list.append(c0.get("torch_parameters"))
                ckpt_bytes.append(c0.get("checkpoint_bytes"))
            elif m == "persistence":
                train_secs.append(0.0)
                params_list.append(0)
                ckpt_bytes.append(0)
            else:
                for s in SEEDS:
                    cm = ckpt_meta.get((ds, m, s), {})
                    train_secs.append(cm.get("training_seconds"))
                    peak_gpu.append(cm.get("training_peak_gpu_bytes"))
            tr_m, _ = _agg_seed(train_secs)
            pg_m, _ = _agg_seed(peak_gpu)
            pr_m, _ = _agg_seed(params_list)
            cb_m, _ = _agg_seed(ckpt_bytes)

            model_comparison.append(dict(
                dataset=ds, model=m, n_seeds=len(evs), seed="mean" if len(evs) > 1 else "det",
                windows=evs[0]["count"], tasks=evs[0]["tasks"], servers=evs[0]["servers"],
                micro_mae=mae_m, micro_mae_sd=mae_sd, micro_rmse=rmse_m, micro_rmse_sd=rmse_sd,
                cpu_mae=cpu_mae, cpu_mae_sd=cpu_mae_sd, cpu_rmse=cpu_rmse,
                mem_mae=mem_mae, mem_mae_sd=mem_mae_sd, mem_rmse=mem_rmse,
                workload_macro_mae=wm_mae, workload_macro_rmse=wm_rmse,
                server_macro_mae=sm_mae, server_macro_rmse=sm_rmse,
                training_seconds_mean=tr_m, training_peak_gpu_bytes_mean=pg_m,
                torch_parameters=pr_m, checkpoint_bytes=cb_m,
                cohort=evs[0]["cohort"],
            ))

    # 2. local_global_comparison.csv (B1 / RQ2) + per-server details
    local_global_rows = []
    local_global_per_server = []
    stat_rows = []

    # Group neural local batches by (ds, model, mode, seed)
    neural_local_batches = defaultdict(list)
    neural_local_stats = defaultdict(list)
    global_matched_med_stats = defaultdict(list)
    global_matched_med_res = defaultdict(list)

    for k, n in graph.items():
        kind, a = n["kind"], n["args"]
        r = results[k]
        if kind == "bm1_local_neural":
            key = (a["dataset"], a["model"], a.get("mode", "local"), a["seed"])
            neural_local_batches[key].extend(r["per_server"])
            neural_local_stats[key].append(stats_by_node[k][a.get("mode", "local")])
        elif kind == "bm1_train_eval" and a["study"] == "global_matched_median":
            global_matched_med_stats[a["dataset"], a["model"]].append(stats_by_node[k][a["dataset"]])
            global_matched_med_res[a["dataset"], a["model"]].append(r)

    # Process MLR B1
    for k, n in graph.items():
        if n["kind"] != "bm1_local_mlr":
            continue
        ds = n["args"]["dataset"]
        r = results[k]
        sb = stats_by_node[k]
        ps = r["per_server"]
        n_srv = len(ps)
        gl_better = sum(1 for row in ps if row["global_mae"] < row["local_mae"])
        diffs = [row["global_mae"] - row["local_mae"] for row in ps]
        train_sizes = [row["train_count"] for row in ps]
        for row in ps:
            local_global_per_server.append(dict(
                dataset=ds, model="mlr", server=row["server"],
                train_count=row["train_count"], eval_count=row["eval_count"],
                local_mae=row["local_mae"], global_mae=row["global_mae"],
                global_minus_local_mae=row["global_mae"] - row["local_mae"],
                global_matched_exact_mae=row["global_matched_exact_mae"],
            ))
        local_global_rows.append(dict(
            dataset=ds, model="mlr", n_seeds=1, servers=n_srv,
            total_local_models=n_srv, total_global_models=1,
            local_micro_mae=float(sb["local"]["abs_hc"].mean(axis=(1, 2)).sum() / sb["local"]["counts"].sum()),
            global_micro_mae=float(sb["global_full"]["abs_hc"].mean(axis=(1, 2)).sum() / sb["global_full"]["counts"].sum()),
            global_matched_median_mae=r["global_matched_median"]["micro_mae"],
            global_matched_exact_mae=float(sb["global_matched_exact"]["abs_hc"].mean(axis=(1, 2)).sum() / sb["global_matched_exact"]["counts"].sum()),
            global_better_server_ratio=gl_better / n_srv,
            mean_global_minus_local_mae=float(np.mean(diffs)),
            median_global_minus_local_mae=float(np.median(diffs)),
            spearman_train_size_vs_gain=_spearman_corr(train_sizes, diffs),
            local_total_train_seconds=float(sum(x["local_train_seconds"] for x in ps)),
            local_total_checkpoint_bytes=int(sum(x["local_checkpoint_bytes"] for x in ps)),
            local_total_inference_seconds=float(sum(x["local_inference_seconds"] for x in ps)),
        ))
        for label, ctrl, trt in (
            ("global_vs_local", [sb["local"]], [sb["global_full"]]),
            ("global_matched_median_vs_local", [sb["local"]], [sb["global_matched_median"]]),
            ("global_matched_exact_vs_local", [sb["local"]], [sb["global_matched_exact"]]),
            ("global_full_vs_matched_median", [sb["global_matched_median"]], [sb["global_full"]]),
        ):
            for met in ("mae", "rmse"):
                res_b = paired_server_bootstrap(ctrl, trt, metric=met, target="both",
                                                n_boot=BM1_PROTOCOL["bootstrap"],
                                                min_servers=BM1_PROTOCOL["minimum_servers"],
                                                min_windows=BM1_PROTOCOL["minimum_windows"])
                stat_rows.append(dict(family="RQ2_local_global", dataset=ds, model="mlr", comparison=label, **res_b))

    # Process Neural B1 (merge 5×20 batches per seed)
    for ds in DOMAINS:
        for m in NEURAL_MODELS:
            seed_merged_local = []
            per_srv_local = defaultdict(list)
            total_loc_tr_s, total_loc_inf_s, total_loc_bytes = [], [], []
            for s in SEEDS:
                key = (ds, m, "local", s)
                if key not in neural_local_stats:
                    continue
                merged = _merge_server_blocks(neural_local_stats[key])
                seed_merged_local.append(merged)
                rows_s = neural_local_batches[key]
                total_loc_tr_s.append(sum(x["training_seconds"] for x in rows_s))
                total_loc_inf_s.append(sum(x["inference_seconds"] for x in rows_s))
                total_loc_bytes.append(sum(x["checkpoint_bytes"] for x in rows_s))
                for x in rows_s:
                    per_srv_local[x["server"]].append(x)
            if not seed_merged_local or not anchor_h24_stats[ds, m]:
                continue
            gl_blocks = anchor_h24_stats[ds, m]
            gm_blocks = global_matched_med_stats.get((ds, m), [])

            # Per-server seed-mean Local vs Global comparison
            sids_ref = [str(x) for x in gl_blocks[0]["server_ids"].tolist()]
            gl_srv_mae = {}
            for si, srv in enumerate(sids_ref):
                cnt = int(gl_blocks[0]["counts"][si])
                if cnt > 0:
                    gl_srv_mae[srv] = float(np.mean([b["abs_hc"][si].mean() / cnt for b in gl_blocks]))

            diffs, sizes = [], []
            gl_better = 0
            for srv, recs in sorted(per_srv_local.items()):
                loc_m = float(np.mean([x["micro_mae"] for x in recs]))
                gl_m = gl_srv_mae[srv]
                diff = gl_m - loc_m
                diffs.append(diff)
                sizes.append(recs[0]["train_count"])
                if gl_m < loc_m:
                    gl_better += 1
                local_global_per_server.append(dict(
                    dataset=ds, model=m, server=srv,
                    train_count=recs[0]["train_count"], eval_count=recs[0]["eval_count"],
                    local_mae=loc_m, global_mae=gl_m, global_minus_local_mae=diff,
                    global_matched_exact_mae=None,
                ))

            loc_micro = float(np.mean([b["abs_hc"].mean(axis=(1, 2)).sum() / b["counts"].sum() for b in seed_merged_local]))
            gl_micro = float(np.mean([b["abs_hc"].mean(axis=(1, 2)).sum() / b["counts"].sum() for b in gl_blocks]))
            gm_micro = float(np.mean([b["abs_hc"].mean(axis=(1, 2)).sum() / b["counts"].sum() for b in gm_blocks])) if gm_blocks else None

            local_global_rows.append(dict(
                dataset=ds, model=m, n_seeds=len(seed_merged_local), servers=len(per_srv_local),
                total_local_models=len(per_srv_local), total_global_models=1,
                local_micro_mae=loc_micro, global_micro_mae=gl_micro,
                global_matched_median_mae=gm_micro, global_matched_exact_mae=None,
                global_better_server_ratio=gl_better / len(per_srv_local),
                mean_global_minus_local_mae=float(np.mean(diffs)),
                median_global_minus_local_mae=float(np.median(diffs)),
                spearman_train_size_vs_gain=_spearman_corr(sizes, diffs),
                local_total_train_seconds=float(np.mean(total_loc_tr_s)),
                local_total_checkpoint_bytes=int(round(float(np.mean(total_loc_bytes)))),
                local_total_inference_seconds=float(np.mean(total_loc_inf_s)),
            ))
            pairs_b1 = [("global_vs_local", seed_merged_local, gl_blocks)]
            if gm_blocks:
                pairs_b1.append(("global_matched_median_vs_local", seed_merged_local, gm_blocks))
                pairs_b1.append(("global_full_vs_matched_median", gm_blocks, gl_blocks))
            for label, ctrl, trt in pairs_b1:
                for met in ("mae", "rmse"):
                    res_b = paired_server_bootstrap(ctrl, trt, metric=met, target="both",
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ2_local_global", dataset=ds, model=m, comparison=label, **res_b))

    # 3. univariate_multivariate_comparison.csv (B2 / RQ1)
    um_rows = []
    um_blocks = defaultdict(list)  # (ds, model, study) -> list of server stat blocks
    um_evals = defaultdict(list)
    for k, n in graph.items():
        if n["kind"] == "bm1_train_eval" and n["args"]["phase"] == "B2":
            a = n["args"]
            ds, m, st = a["dataset"], a["model"], a["study"]
            um_blocks[ds, m, st].append(stats_by_node[k][ds])
            um_evals[ds, m, st].append(results[k]["evaluations"][ds])

    for ds in DOMAINS:
        for m in ("mlr", *NEURAL_MODELS):
            joint_blocks = anchor_h24_stats.get((ds, m), [])
            joint_evs = anchor_h24_evals.get((ds, m), [])
            for tgt, prefix in (("cpu_mean", "CPU"), ("mem_mean", "MEM")):
                # Joint arm
                if joint_evs:
                    jm, jsd = _agg_seed([e["metrics"][tgt]["mae"] for e in joint_evs])
                    jr, _ = _agg_seed([e["metrics"][tgt]["rmse"] for e in joint_evs])
                    um_rows.append(dict(dataset=ds, model=m, condition="M-Joint", target=tgt,
                                        condition_target=f"M-Joint-{prefix}", n_seeds=len(joint_evs),
                                        mae=jm, mae_sd=jsd, rmse=jr, equivalence_note=""))
                for cond in (f"U-{prefix}", f"M-{prefix}"):
                    if (ds, m, cond) in um_evals:
                        evs = um_evals[ds, m, cond]
                        mm, msd = _agg_seed([e["metrics"][tgt]["mae"] for e in evs])
                        mr, _ = _agg_seed([e["metrics"][tgt]["rmse"] for e in evs])
                        um_rows.append(dict(dataset=ds, model=m, condition=cond, target=tgt,
                                            condition_target=cond, n_seeds=len(evs),
                                            mae=mm, mae_sd=msd, rmse=mr, equivalence_note=""))
                # Statistical contrasts for RQ1
                u_b = um_blocks.get((ds, m, f"U-{prefix}"), [])
                m_b = um_blocks.get((ds, m, f"M-{prefix}"), [])
                if u_b and m_b:
                    res_b = paired_server_bootstrap(u_b, m_b, metric="mae", target=tgt,
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ1_univariate_multivariate", dataset=ds, model=m,
                                          comparison=f"M-{prefix}_vs_U-{prefix}", **res_b))
                if m_b and joint_blocks:
                    res_b = paired_server_bootstrap(m_b, joint_blocks, metric="mae", target=tgt,
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ1_univariate_multivariate", dataset=ds, model=m,
                                          comparison=f"M-Joint_vs_M-{prefix}", **res_b))
                if u_b and joint_blocks:
                    res_b = paired_server_bootstrap(u_b, joint_blocks, metric="mae", target=tgt,
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ1_univariate_multivariate", dataset=ds, model=m,
                                          comparison=f"M-Joint_vs_U-{prefix}", **res_b))

    # 4. cross_domain_comparison.csv & pooled_learning_comparison.csv (B3 / RQ3)
    cross_rows = []
    pooled_rows = []
    cross_blocks = defaultdict(list)
    cross_evals = defaultdict(list)
    pooled_blocks = defaultdict(list)
    pooled_evals = defaultdict(list)

    for k, n in graph.items():
        kind, a = n["kind"], n["args"]
        r = results[k]
        if kind == "bm1_cross":
            src, tgt, m = a["source_domain"], a["target_domain"], a["model"]
            cross_blocks[src, tgt, m].append(stats_by_node[k][tgt])
            cross_evals[src, tgt, m].append(r["evaluation"])
        elif kind == "bm1_train_eval" and a["phase"] == "B3":
            arm, m = a["study"], a["model"]
            for tgt in a["eval_targets"]:
                pooled_blocks[arm, tgt, m].append(stats_by_node[k][tgt])
                pooled_evals[arm, tgt, m].append(r["evaluations"][tgt])

    for ds in DOMAINS:
        other = next(d for d in DOMAINS if d != ds)
        for m in ("mlr", *NEURAL_MODELS):
            in_evs = anchor_h24_evals.get((ds, m), [])
            in_blk = anchor_h24_stats.get((ds, m), [])
            if in_evs:
                im, isd = _agg_seed([e["micro_mae"] for e in in_evs])
                ir, _ = _agg_seed([e["micro_rmse"] for e in in_evs])
                cross_rows.append(dict(source_domain=ds, target_domain=ds, regime="in_domain", model=m,
                                       n_seeds=len(in_evs), micro_mae=im, micro_mae_sd=isd, micro_rmse=ir))
            c_evs = cross_evals.get((other, ds, m), [])
            c_blk = cross_blocks.get((other, ds, m), [])
            if c_evs:
                cm, csd = _agg_seed([e["micro_mae"] for e in c_evs])
                cr, _ = _agg_seed([e["micro_rmse"] for e in c_evs])
                cross_rows.append(dict(source_domain=other, target_domain=ds, regime="cross_domain", model=m,
                                       n_seeds=len(c_evs), micro_mae=cm, micro_mae_sd=csd, micro_rmse=cr))
                if in_blk:
                    res_b = paired_server_bootstrap(in_blk, c_blk, metric="mae", target="both",
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ3_cross_pooled", dataset=ds, model=m,
                                          comparison=f"cross_{other}_to_{ds}_vs_in_domain", **res_b))

            for arm in ("pooled_full", "pooled_balanced", "pooled_matched_alibaba", "pooled_matched_borg"):
                p_evs = pooled_evals.get((arm, ds, m), [])
                p_blk = pooled_blocks.get((arm, ds, m), [])
                if not p_evs:
                    continue
                pm, psd = _agg_seed([e["micro_mae"] for e in p_evs])
                pr, _ = _agg_seed([e["micro_rmse"] for e in p_evs])
                pooled_rows.append(dict(source_domain="alibaba+borg", target_domain=ds, regime=arm, model=m,
                                        n_seeds=len(p_evs), micro_mae=pm, micro_mae_sd=psd, micro_rmse=pr))
                if in_blk:
                    res_b = paired_server_bootstrap(in_blk, p_blk, metric="mae", target="both",
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ3_cross_pooled", dataset=ds, model=m,
                                          comparison=f"{arm}_vs_in_domain", **res_b))

    # 5. input_history_ablation.csv & input_feature_ablation.csv (B4 / RQ5)
    hist_rows = []
    feat_rows = []
    hist_blocks = defaultdict(list)
    hist_evals = defaultdict(list)
    feat_blocks = defaultdict(list)
    feat_evals = defaultdict(list)

    for k, n in graph.items():
        if n["kind"] == "bm1_train_eval" and n["args"]["phase"] == "B4":
            a = n["args"]
            ds, m, st = a["dataset"], a["model"], a["study"]
            if st.startswith("history_"):
                hist_blocks[ds, m, a["history"]].append(stats_by_node[k][ds])
                hist_evals[ds, m, a["history"]].append(results[k]["evaluations"][ds])
            elif st.startswith("feat_"):
                feat_blocks[ds, m, st].append(stats_by_node[k][ds])
                feat_evals[ds, m, st].append(results[k]["evaluations"][ds])

    for ds in DOMAINS:
        for m in ("mlr", *NEURAL_MODELS):
            h24_evs = anchor_h48_evals.get((ds, m), [])
            h24_blk = anchor_h48_stats.get((ds, m), [])
            if h24_evs:
                mm, msd = _agg_seed([e["micro_mae"] for e in h24_evs])
                mr, _ = _agg_seed([e["micro_rmse"] for e in h24_evs])
                hist_rows.append(dict(dataset=ds, model=m, history=24, n_seeds=len(h24_evs),
                                      windows=h24_evs[0]["count"], micro_mae=mm, micro_mae_sd=msd, micro_rmse=mr))
            for h in (6, 12, 48):
                evs = hist_evals.get((ds, m, h), [])
                blk = hist_blocks.get((ds, m, h), [])
                if not evs:
                    continue
                mm, msd = _agg_seed([e["micro_mae"] for e in evs])
                mr, _ = _agg_seed([e["micro_rmse"] for e in evs])
                hist_rows.append(dict(dataset=ds, model=m, history=h, n_seeds=len(evs),
                                      windows=evs[0]["count"], micro_mae=mm, micro_mae_sd=msd, micro_rmse=mr))
                if h24_blk:
                    res_b = paired_server_bootstrap(h24_blk, blk, metric="mae", target="both",
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ5_history", dataset=ds, model=m,
                                          comparison=f"history_{h}_vs_history_24", **res_b))

            # Feature ablation
            base_evs = anchor_h24_evals.get((ds, m), [])
            base_blk = anchor_h24_stats.get((ds, m), [])
            if base_evs and m != "patchtst":
                bm, bsd = _agg_seed([e["micro_mae"] for e in base_evs])
                br, _ = _agg_seed([e["micro_rmse"] for e in base_evs])
                feat_rows.append(dict(dataset=ds, model=m, feature_set="cpu_mean,mem_mean", n_seeds=len(base_evs),
                                      micro_mae=bm, micro_mae_sd=bsd, micro_rmse=br))
            for tag in ("feat_cpu_max", "feat_mem_max", "feat_cpu_max+mem_max"):
                evs = feat_evals.get((ds, m, tag), [])
                blk = feat_blocks.get((ds, m, tag), [])
                if not evs:
                    continue
                fm, fsd = _agg_seed([e["micro_mae"] for e in evs])
                fr, _ = _agg_seed([e["micro_rmse"] for e in evs])
                feat_rows.append(dict(dataset=ds, model=m, feature_set=tag, n_seeds=len(evs),
                                      micro_mae=fm, micro_mae_sd=fsd, micro_rmse=fr))
                if base_blk:
                    res_b = paired_server_bootstrap(base_blk, blk, metric="mae", target="both",
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ5_features", dataset=ds, model=m,
                                          comparison=f"{tag}_vs_base", **res_b))

    # 6. peak_forecast_analysis.csv (B5 / Model 2 suitability) + RQ4 pairwise bootstrap vs Persistence & MLR
    peak_rows = []
    for ds in DOMAINS:
        pers_blk = anchor_h24_stats.get((ds, "persistence"), [])
        mlr_blk = anchor_h24_stats.get((ds, "mlr"), [])
        for m in FINAL_MODELS:
            evs = anchor_h24_evals.get((ds, m), [])
            blk = anchor_h24_stats.get((ds, m), [])
            if not evs:
                continue
            for res in ("cpu_mean", "mem_mean"):
                pk_mae, pk_mae_sd = _agg_seed([e["peak"][res]["peak_mae"] for e in evs])
                pk_rmse, _ = _agg_seed([e["peak"][res]["peak_rmse"] for e in evs])
                u_rate, _ = _agg_seed([e["peak"][res]["under_prediction_rate"] for e in evs])
                u_all, _ = _agg_seed([e["peak"][res]["under_prediction_mean_all"] for e in evs])
                u_cond, _ = _agg_seed([e["peak"][res]["under_prediction_mean_conditional"] for e in evs])
                o_all, _ = _agg_seed([e["peak"][res]["over_prediction_mean_all"] for e in evs])
                o_cond, _ = _agg_seed([e["peak"][res]["over_prediction_mean_conditional"] for e in evs])
                p50, _ = _agg_seed([e["peak"][res]["under_error_quantiles_conditional"]["p50"] for e in evs])
                p90, _ = _agg_seed([e["peak"][res]["under_error_quantiles_conditional"]["p90"] for e in evs])
                p95, _ = _agg_seed([e["peak"][res]["under_error_quantiles_conditional"]["p95"] for e in evs])
                p99, _ = _agg_seed([e["peak"][res]["under_error_quantiles_conditional"]["p99"] for e in evs])
                h_maes = [_agg_seed([e["metrics"][res]["mae_by_horizon"][h] for e in evs])[0] for h in range(6)]
                peak_rows.append(dict(
                    dataset=ds, model=m, resource=res, n_seeds=len(evs),
                    peak_mae=pk_mae, peak_mae_sd=pk_mae_sd, peak_rmse=pk_rmse,
                    under_prediction_rate=u_rate,
                    under_mean_all=u_all, under_mean_conditional=u_cond,
                    over_mean_all=o_all, over_mean_conditional=o_cond,
                    under_cond_p50=p50, under_cond_p90=p90, under_cond_p95=p95, under_cond_p99=p99,
                    h1_mae=h_maes[0], h2_mae=h_maes[1], h3_mae=h_maes[2],
                    h4_mae=h_maes[3], h5_mae=h_maes[4], h6_mae=h_maes[5],
                ))
            if pers_blk and m != "persistence":
                for met in ("mae", "peak_mae"):
                    res_b = paired_server_bootstrap(pers_blk, blk, metric=met, target="both",
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ4_model_comparison", dataset=ds, model=m,
                                          comparison=f"{m}_vs_persistence", **res_b))
            if mlr_blk and m in NEURAL_MODELS:
                for met in ("mae", "peak_mae"):
                    res_b = paired_server_bootstrap(mlr_blk, blk, metric=met, target="both",
                                                    n_boot=BM1_PROTOCOL["bootstrap"],
                                                    min_servers=BM1_PROTOCOL["minimum_servers"],
                                                    min_windows=BM1_PROTOCOL["minimum_windows"])
                    stat_rows.append(dict(family="RQ4_model_comparison", dataset=ds, model=m,
                                          comparison=f"{m}_vs_mlr", **res_b))

    apply_holm_by_family(stat_rows, "family")

    # Write all required CSVs
    tables = dict(
        model_comparison=model_comparison,
        local_global_comparison=local_global_rows,
        local_global_per_server=local_global_per_server,
        univariate_multivariate=um_rows,
        cross_domain=cross_rows,
        pooled_learning=pooled_rows,
        input_history=hist_rows,
        input_feature=feat_rows,
        peak_analysis=peak_rows,
        statistical_comparison=stat_rows,
    )
    csv_map = [
        ("model_comparison.csv", model_comparison),
        ("local_global_comparison.csv", local_global_rows),
        ("local_global_per_server.csv", local_global_per_server),
        ("univariate_multivariate_comparison.csv", um_rows),
        ("cross_domain_comparison.csv", cross_rows),
        ("pooled_learning_comparison.csv", pooled_rows),
        ("input_history_ablation.csv", hist_rows),
        ("input_feature_ablation.csv", feat_rows),
        ("peak_forecast_analysis.csv", peak_rows),
        ("statistical_comparison.csv", stat_rows),
        ("mlr_workload_strata.csv", mlr_strata_rows),
    ]
    for fname, rows in csv_map:
        if rows:
            write_csv(out / fname, rows)
    if matrix_rows:
        write_csv(out / "MODEL1_EXPERIMENT_MATRIX.csv", matrix_rows)

    # Copy verified Phase A-X RQ6/RQ7 references if provided
    if ax_published_dir and Path(ax_published_dir).is_dir():
        ax_ref = out / "reused_ax"
        ax_ref.mkdir(exist_ok=True)
        for name in ("HYPOTHESIS_RESULTS.md", "ABLATION_REPORT.md", "WORKLOAD_ANALYSIS.md",
                     "normalization_ablation.csv", "architecture_ablation.csv",
                     "workload_model_performance.csv", "statistical_comparison.csv"):
            src = Path(ax_published_dir) / name
            if src.is_file():
                shutil.copyfile(src, ax_ref / name)

    _make_figures(out / "figures", tables)

    # Generate MODEL1_FINAL_RESULTS.md organized by RQ1-RQ7
    def fmt(x):
        return "—" if x is None else f"{x:.5g}"

    lines = [
        "# Model 1 최종 연구 결과 보고서 (Phase B-M1)",
        "",
        f"- **실행 SHA**: `{meta.get('revision')}` / **Token**: `{meta.get('token')}`",
        f"- **Dataset ID**: `{BM1_PROTOCOL['dataset_id']}` (`preprocessed-v1.6`, 6일 분할: Day 1–3 학습, Day 4 Model 2 학습용, Day 5 검증, Day 6 테스트)",
        "- **최종 5개 모델**: Persistence, OLS MLR, LSTM, PatchTST, iTransformer (신경망 3종은 3-seed 평균±표준편차, 결정론적 2종은 단일 실행)",
        "- **타당성 한계 명시**: Day 5는 v1 검증 및 Phase A-X에서, Day 6은 v1 테스트에서 이미 사용된 평가 구간이며 신규 미사용 Day 7+는 존재하지 않으므로 본 결과는 확정 모델의 후속 재평가로 해석한다.",
        "- **통계 검정**: 모든 주요 비교는 동일 평가 표본에서 3-seed 평균 후 서버 단위 paired bootstrap 4,999회, 95% 신뢰구간, 연구질문 family별 Holm 보정을 적용한다.",
        "",
        "## RQ4. 최종 5개 모델 기본 성능 및 계산 비용 (Phase B0, Day 5)",
        "",
        "| Dataset | Model | Micro MAE | Seed SD | Micro RMSE | CPU MAE | MEM MAE | Workload Macro MAE | Server Macro MAE | Train (s) | Params |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in model_comparison:
        lines.append(
            f"| {r['dataset']} | {r['model']} | {fmt(r['micro_mae'])} | {fmt(r['micro_mae_sd'])} | "
            f"{fmt(r['micro_rmse'])} | {fmt(r['cpu_mae'])} | {fmt(r['mem_mae'])} | "
            f"{fmt(r['workload_macro_mae'])} | {fmt(r['server_macro_mae'])} | "
            f"{fmt(r['training_seconds_mean'])} | {fmt(r['torch_parameters'])} |"
        )
    lines += [
        "",
        "## RQ2. 서버별 Local vs Global 학습 비교 (Phase B1 — 최우선 연구질문)",
        "",
        "학습 단위는 서버 집계 시계열이 아닌 물리 서버에 속한 **개별 워크로드(Task) 창**이다. Alibaba 100대·Borg 100대 전체 학습 적격 서버를 대상으로 평가한다.",
        "",
        "| Dataset | Model | Servers | Local MAE | Global MAE | Global Matched-Median MAE | Global 우세 서버 비율 | ΔMAE 평균(G−L) | Spearman(규모, 이득) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in local_global_rows:
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['servers']} | {fmt(r['local_micro_mae'])} | "
            f"{fmt(r['global_micro_mae'])} | {fmt(r['global_matched_median_mae'])} | "
            f"{r['global_better_server_ratio']:.1%} | {fmt(r['mean_global_minus_local_mae'])} | "
            f"{fmt(r['spearman_train_size_vs_gain'])} |"
        )
    lines += [
        "",
        "## RQ1. 단변량 vs 다변량 예측 (Phase B2)",
        "",
        "MLR의 `M-CPU`/`M-MEM`은 OLS 열 분리에 의해 `M-Joint` 출력과 수학적으로 동일하며, PatchTST의 `M-CPU`/`M-MEM`은 채널 독립 구조에 의해 `U-CPU`/`U-MEM`과 구조적으로 동일하므로 중복 실행하지 않았다.",
        "세부 표: `univariate_multivariate_comparison.csv`, 통계 검정: `statistical_comparison.csv`.",
        "",
        "## RQ3. Cross-domain 및 Pooled Learning (Phase B3)",
        "",
        "Cross-domain은 원본 도메인 체크포인트와 정규화 통계를 그대로 사용했다. Pooled Learning은 전체 통합(`pooled_full`), 50:50 도메인 균형(`pooled_balanced`), Alibaba 동일 표본 통제(`pooled_matched_alibaba`)를 구분해 규모 효과와 도메인 다양성 효과를 분리했다.",
        "세부 표: `cross_domain_comparison.csv`, `pooled_learning_comparison.csv`.",
        "",
        "## RQ5. 입력 길이 및 입력 변수 Ablation (Phase B4)",
        "",
        "- 입력 길이(`h=6, 12, 24, 48`): `h=48` 공통 평가 시작 시점 코호트에서 비교 (`input_history_ablation.csv`).",
        "- 입력 변수(`+cpu_max`, `+mem_max`, `+both`): PatchTST는 채널 독립 구조로 제외, **Disk I/O는 `preprocessed-v1.6` 양 데이터셋에 컬럼이 부재하여 제외** (`input_feature_ablation.csv`).",
        "",
        "## RQ6 · RQ7. 구조·정규화 Ablation 및 워크로드 특성별 성능 (Phase A-X 재사용)",
        "",
        "검증 완료된 Phase A-X 산출물(`reused_ax/HYPOTHESIS_RESULTS.md`, `reused_ax/ABLATION_REPORT.md`, `reused_ax/WORKLOAD_ANALYSIS.md`)을 재사용하며, 신규 OLS MLR의 워크로드 구간별 성능은 `mlr_workload_strata.csv`에 추가했다.",
        "",
        "## Phase B5. Model 2 연계를 위한 30분 최대 사용량 예측 분석",
        "",
        "미래 30분 최대 사용량은 **관측된 미래 6개 5분 평균 사용량의 최댓값**으로 정의하며, 실제 순간 최대 사용량 또는 실제 서비스 요구 자원량과 동일하지 않다. 세부 지표: `peak_forecast_analysis.csv`.",
        "",
        "| Dataset | Model | Resource | Peak MAE | Peak RMSE | 과소예측률 | 과소예측 평균(조건부) | 과소예측 p95(조건부) | 과대예측 평균(조건부) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in peak_rows:
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['resource']} | {fmt(r['peak_mae'])} | {fmt(r['peak_rmse'])} | "
            f"{r['under_prediction_rate']:.1%} | {fmt(r['under_mean_conditional'])} | "
            f"{fmt(r['under_cond_p95'])} | {fmt(r['over_mean_conditional'])} |"
        )
    atomic_bytes(out / "MODEL1_FINAL_RESULTS.md", ("\n".join(lines) + "\n").encode("utf-8"))

    # Manifest with SHA-256 of every published file
    files = {
        p.relative_to(out).as_posix(): file_sha256(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "experiment_manifest.json"
    }
    manifest = dict(**meta, files=files)
    atomic_bytes(out / "experiment_manifest.json", json_bytes(manifest))
    return manifest


def create_verified_backup(bm1_root: Path, published_dir: Path) -> dict:
    """Create backup.zip containing published/, stage backups, and control state, verified with testzip()."""
    target = Path(bm1_root) / "backup.zip"
    if not target.exists():
        tmp = target.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(Path(bm1_root).rglob("*")):
                if f.is_file() and (
                    f.parent == published_dir
                    or published_dir in f.parents
                    or "backups" in f.parts
                    or f.name in ("state.json", "graph.json", "run.json", "approval.json")
                ):
                    z.write(f, f.relative_to(bm1_root))
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None, "Phase B-M1 final backup CRC check failed")
        os.replace(tmp, target)
    receipt = dict(
        sha256=file_sha256(target),
        manifest=file_sha256(published_dir / "experiment_manifest.json"),
    )
    atomic_bytes(Path(bm1_root) / "backup_receipt.json", json_bytes(receipt))
    return receipt
