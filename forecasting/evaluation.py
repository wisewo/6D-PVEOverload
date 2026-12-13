"""Unified metrics, 30-min peak forecast analysis, and server-paired bootstrap with Holm correction."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .common import Profile, parameters, require


def holm(rows):
    valid=sorted((r for r in rows if r["p"] is not None),key=lambda r:r["p"])
    prev=0.
    for i,r in enumerate(valid):
        prev=max(prev,min(1.,r["p"]*(len(valid)-i)))
        r["p_holm"]=prev


def _server_mapping(keys: Sequence[Sequence[str]], server_ids: Sequence[str]):
    lookup = {str(s): i for i, s in enumerate(server_ids)}
    task_to_server = np.asarray([lookup[str(k[0])] for k in keys], dtype=np.int32)
    return task_to_server


def cohort_digest(starts: np.ndarray, history: int) -> str:
    endpoints = np.asarray(starts + history, dtype="<i8")
    return hashlib.sha256(endpoints.tobytes()).hexdigest()


class ForecastAccumulator:
    """Streaming accumulator for micro, workload-macro, server-macro, horizon, and 30-min peak metrics."""

    def __init__(self, targets: Sequence[str], n_tasks: int, server_ids: Sequence[str]):
        self.targets = list(targets)
        self.c = len(self.targets)
        self.n_tasks = int(n_tasks)
        self.server_ids = [str(s) for s in server_ids]
        self.n_servers = len(self.server_ids)

        self.count = 0
        # Micro per (horizon, target)
        self.abs_hc = np.zeros((6, self.c), dtype=np.float64)
        self.sq_hc = np.zeros((6, self.c), dtype=np.float64)

        # Task-level sufficient stats (averaged over horizons & targets per window)
        self.task_counts = np.zeros(self.n_tasks, dtype=np.int64)
        self.task_abs = np.zeros(self.n_tasks, dtype=np.float64)
        self.task_sq = np.zeros(self.n_tasks, dtype=np.float64)

        # Server-level sufficient stats for exact paired bootstrap & server macro
        self.srv_counts = np.zeros(self.n_servers, dtype=np.int64)
        self.srv_abs_hc = np.zeros((self.n_servers, 6, self.c), dtype=np.float64)
        self.srv_sq_hc = np.zeros((self.n_servers, 6, self.c), dtype=np.float64)

        # 30-min Peak (max over the 6 five-minute mean windows) per resource
        self.peak_abs_c = np.zeros(self.c, dtype=np.float64)
        self.peak_sq_c = np.zeros(self.c, dtype=np.float64)
        self.peak_under_cnt = np.zeros(self.c, dtype=np.int64)
        self.peak_under_sum = np.zeros(self.c, dtype=np.float64)
        self.peak_over_cnt = np.zeros(self.c, dtype=np.int64)
        self.peak_over_sum = np.zeros(self.c, dtype=np.float64)

        self.srv_peak_abs = np.zeros((self.n_servers, self.c), dtype=np.float64)
        self.srv_peak_sq = np.zeros((self.n_servers, self.c), dtype=np.float64)
        self.srv_peak_under_cnt = np.zeros((self.n_servers, self.c), dtype=np.int64)
        self.srv_peak_under_sum = np.zeros((self.n_servers, self.c), dtype=np.float64)
        self.srv_peak_over_sum = np.zeros((self.n_servers, self.c), dtype=np.float64)

        # Retain per-window under-prediction error & signed peak error (float32, ~7MB for 1.77M Borg) for exact quantiles
        self._signed_peak_chunks: List[np.ndarray] = []

    def update(self, pred: np.ndarray, truth: np.ndarray, tasks: np.ndarray, servers: np.ndarray):
        pred64 = np.asarray(pred, dtype=np.float64)
        truth64 = np.asarray(truth, dtype=np.float64)
        require(pred64.shape == truth64.shape and pred64.ndim == 3 and pred64.shape[1:] == (6, self.c),
                "Forecast/truth shape mismatch")
        require(np.isfinite(pred64).all() and np.isfinite(truth64).all(), "Nonfinite forecast or truth")

        n = len(pred64)
        self.count += n
        err = pred64 - truth64
        ae = np.abs(err)
        se = err * err

        self.abs_hc += ae.sum(axis=0)
        self.sq_hc += se.sum(axis=0)

        win_ae = ae.mean(axis=(1, 2))
        win_se = se.mean(axis=(1, 2))
        self.task_counts += np.bincount(tasks, minlength=self.n_tasks)
        self.task_abs += np.bincount(tasks, weights=win_ae, minlength=self.n_tasks)
        self.task_sq += np.bincount(tasks, weights=win_se, minlength=self.n_tasks)

        self.srv_counts += np.bincount(servers, minlength=self.n_servers)
        for h in range(6):
            for ci in range(self.c):
                self.srv_abs_hc[:, h, ci] += np.bincount(servers, weights=ae[:, h, ci], minlength=self.n_servers)
                self.srv_sq_hc[:, h, ci] += np.bincount(servers, weights=se[:, h, ci], minlength=self.n_servers)

        # Peak 30-min (max over 6 five-minute average windows)
        true_peak = truth64.max(axis=1)  # [N, C]
        pred_peak = pred64.max(axis=1)   # [N, C]
        # signed_deficit > 0 means under-prediction (pred_peak < true_peak)
        deficit = true_peak - pred_peak
        under_mask = deficit > 0.0
        over_mask = deficit < 0.0
        under_mag = np.maximum(0.0, deficit)
        over_mag = np.maximum(0.0, -deficit)
        peak_ae = np.abs(deficit)
        peak_se = deficit * deficit

        self.peak_abs_c += peak_ae.sum(axis=0)
        self.peak_sq_c += peak_se.sum(axis=0)
        self.peak_under_cnt += under_mask.sum(axis=0)
        self.peak_under_sum += under_mag.sum(axis=0)
        self.peak_over_cnt += over_mask.sum(axis=0)
        self.peak_over_sum += over_mag.sum(axis=0)

        for ci in range(self.c):
            self.srv_peak_abs[:, ci] += np.bincount(servers, weights=peak_ae[:, ci], minlength=self.n_servers)
            self.srv_peak_sq[:, ci] += np.bincount(servers, weights=peak_se[:, ci], minlength=self.n_servers)
            self.srv_peak_under_cnt[:, ci] += np.bincount(servers, weights=under_mask[:, ci], minlength=self.n_servers).astype(np.int64)
            self.srv_peak_under_sum[:, ci] += np.bincount(servers, weights=under_mag[:, ci], minlength=self.n_servers)
            self.srv_peak_over_sum[:, ci] += np.bincount(servers, weights=over_mag[:, ci], minlength=self.n_servers)

        self._signed_peak_chunks.append(deficit.astype(np.float32))

    def summary(self) -> dict:
        require(self.count > 0, "Cannot summarize zero windows")
        metrics = {}
        for ci, res in enumerate(self.targets):
            mae_h = (self.abs_hc[:, ci] / self.count).tolist()
            rmse_h = np.sqrt(self.sq_hc[:, ci] / self.count).tolist()
            metrics[res] = dict(
                mae=float(self.abs_hc[:, ci].mean() / self.count),
                rmse=float(np.sqrt(self.sq_hc[:, ci].mean() / self.count)),
                mae_by_horizon=[float(v) for v in mae_h],
                rmse_by_horizon=[float(v) for v in rmse_h],
            )
        overall_micro_mae = float(self.abs_hc.mean() / self.count)
        overall_micro_rmse = float(np.sqrt(self.sq_hc.mean() / self.count))

        t_ok = self.task_counts > 0
        workload_macro_mae = float(np.mean(self.task_abs[t_ok] / self.task_counts[t_ok]))
        workload_macro_rmse = float(np.mean(np.sqrt(self.task_sq[t_ok] / self.task_counts[t_ok])))

        s_ok = self.srv_counts > 0
        srv_ae_both = self.srv_abs_hc.mean(axis=(1, 2))
        srv_se_both = self.srv_sq_hc.mean(axis=(1, 2))
        server_macro_mae = float(np.mean(srv_ae_both[s_ok] / self.srv_counts[s_ok]))
        server_macro_rmse = float(np.mean(np.sqrt(srv_se_both[s_ok] / self.srv_counts[s_ok])))

        # Exact peak quantiles
        signed_all = np.concatenate(self._signed_peak_chunks, axis=0)  # [N, C]
        peak = {}
        q_probs = [0.50, 0.75, 0.90, 0.95, 0.99]
        for ci, res in enumerate(self.targets):
            d = signed_all[:, ci]
            u = np.maximum(0.0, d)
            u_pos = d[d > 0.0]
            ucnt = int(self.peak_under_cnt[ci])
            ocnt = int(self.peak_over_cnt[ci])
            peak[res] = dict(
                definition="max over 6 five-minute mean windows (not instantaneous spike or true demand)",
                peak_mae=float(self.peak_abs_c[ci] / self.count),
                peak_rmse=float(np.sqrt(self.peak_sq_c[ci] / self.count)),
                under_prediction_rate=float(ucnt / self.count),
                under_prediction_mean_all=float(self.peak_under_sum[ci] / self.count),
                under_prediction_mean_conditional=float(self.peak_under_sum[ci] / ucnt) if ucnt else 0.0,
                over_prediction_rate=float(ocnt / self.count),
                over_prediction_mean_all=float(self.peak_over_sum[ci] / self.count),
                over_prediction_mean_conditional=float(self.peak_over_sum[ci] / ocnt) if ocnt else 0.0,
                under_error_quantiles_all={f"p{int(q*100)}": float(v) for q, v in zip(q_probs, np.quantile(u, q_probs))},
                under_error_quantiles_conditional=(
                    {f"p{int(q*100)}": float(v) for q, v in zip(q_probs, np.quantile(u_pos, q_probs))}
                    if len(u_pos) else {f"p{int(q*100)}": 0.0 for q in q_probs}
                ),
                signed_deficit_quantiles={f"p{int(q*100)}": float(v) for q, v in zip([0.05, 0.25, 0.50, 0.75, 0.95, 0.99], np.quantile(d, [0.05, 0.25, 0.50, 0.75, 0.95, 0.99]))},
            )

        return dict(
            count=int(self.count),
            tasks=int(np.count_nonzero(t_ok)),
            servers=int(np.count_nonzero(s_ok)),
            micro_mae=overall_micro_mae,
            micro_rmse=overall_micro_rmse,
            workload_macro_mae=workload_macro_mae,
            workload_macro_rmse=workload_macro_rmse,
            server_macro_mae=server_macro_mae,
            server_macro_rmse=server_macro_rmse,
            metrics=metrics,
            peak=peak,
        )

    def server_arrays(self, cohort: str) -> dict:
        return dict(
            server_ids=np.asarray(self.server_ids),
            targets=np.asarray(self.targets),
            cohort=np.asarray([cohort]),
            counts=self.srv_counts,
            abs_hc=self.srv_abs_hc,
            sq_hc=self.srv_sq_hc,
            peak_abs=self.srv_peak_abs,
            peak_sq=self.srv_peak_sq,
            peak_under_cnt=self.srv_peak_under_cnt,
            peak_under_sum=self.srv_peak_under_sum,
            peak_over_sum=self.srv_peak_over_sum,
        )


def save_server_stats(path: Path, named_arrays: Dict[str, dict]):
    """Pack one or more named server-stat blocks into a single compressed .npz file."""
    flat = {}
    labels = sorted(named_arrays)
    flat["__labels__"] = np.asarray(labels)
    for label in labels:
        for k, v in named_arrays[label].items():
            flat[f"{label}__{k}"] = np.asarray(v)
    np.savez_compressed(path, **flat)


def load_server_stats(path: Path) -> Dict[str, dict]:
    with np.load(path, allow_pickle=False) as z:
        labels = [str(x) for x in z["__labels__"].tolist()]
        out = {}
        for label in labels:
            prefix = label + "__"
            out[label] = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
        return out


@torch.inference_mode()
def evaluate_model_on_view(
    net,
    view,
    keys: Sequence[Sequence[str]],
    server_ids: Sequence[str],
    device,
    batch_size: int,
    *,
    save_predictions_path: Optional[Path] = None,
):
    """Run streaming inference on view, optionally writing float32 predictions.npy, and return metrics + server stats."""
    task_to_srv = _server_mapping(keys, server_ids)
    acc = ForecastAccumulator(view.targets, len(keys), server_ids)
    pred_mm = None
    if save_predictions_path is not None:
        pred_mm = np.lib.format.open_memmap(
            save_predictions_path, mode="w+", dtype="<f4", shape=(len(view), view.horizon, len(view.targets))
        )
    seconds = 0.0
    peak_gpu = None
    net.eval()
    dev = torch.device(device)
    for lo in range(0, len(view), batch_size):
        sl = slice(lo, min(len(view), lo + batch_size))
        x, y = view.batch(sl)
        with Profile(dev) as p:
            pred = net(torch.from_numpy(x).to(dev)).cpu().numpy()
        seconds += p.seconds
        if p.peak is not None:
            peak_gpu = max(peak_gpu or 0, p.peak)
        if pred_mm is not None:
            pred_mm[sl] = pred.astype(np.float32)
        tasks = view.source.task[view.starts[sl]].astype(np.int32)
        servers = task_to_srv[tasks]
        acc.update(pred, y, tasks, servers)
    if pred_mm is not None:
        pred_mm.flush()
        del pred_mm
    cohort = cohort_digest(view.starts, view.history)
    result = acc.summary()
    result.update(
        cohort=cohort,
        days=list(view.days),
        history=view.history,
        inputs=list(view.inputs),
        targets=list(view.targets),
        inference_seconds=seconds,
        inference_us_per_window=1e6 * seconds / len(view) if len(view) else None,
        inference_peak_gpu_bytes=peak_gpu,
        device=str(dev),
        batch_size=int(batch_size),
        **parameters(net),
    )
    return result, acc.server_arrays(cohort)


def evaluate_prediction_array(
    pred_path: Path,
    view,
    keys: Sequence[Sequence[str]],
    server_ids: Sequence[str],
    *,
    subset_indices: Optional[np.ndarray] = None,
    chunk_size: int = 32768,
):
    """Evaluate a precomputed predictions.npy array against view (optionally slicing by subset_indices)."""
    preds = np.load(pred_path, mmap_mode="r", allow_pickle=False)
    expected_n = len(view) if subset_indices is None else len(subset_indices)
    require(expected_n == len(view), "Subset index count differs from view")
    task_to_srv = _server_mapping(keys, server_ids)
    acc = ForecastAccumulator(view.targets, len(keys), server_ids)
    for lo in range(0, len(view), chunk_size):
        sl = slice(lo, min(len(view), lo + chunk_size))
        _, y = view.batch(sl)
        p = preds[sl] if subset_indices is None else preds[subset_indices[sl]]
        tasks = view.source.task[view.starts[sl]].astype(np.int32)
        servers = task_to_srv[tasks]
        acc.update(p, y, tasks, servers)
    cohort = cohort_digest(view.starts, view.history)
    result = acc.summary()
    result.update(cohort=cohort, days=list(view.days), history=view.history, inputs=list(view.inputs), targets=list(view.targets))
    return result, acc.server_arrays(cohort)


def _metric_from_server_block(block: dict, metric: str, target: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (per_server_numerator, per_server_counts) for a given metric & target."""
    counts = block["counts"].astype(np.float64)
    targets = [str(t) for t in block["targets"].tolist()]
    if target == "both":
        c_idx = list(range(len(targets)))
    else:
        c_idx = [targets.index(target)]
    if metric == "mae":
        num = block["abs_hc"][:, :, c_idx].mean(axis=(1, 2))
    elif metric == "rmse":
        num = block["sq_hc"][:, :, c_idx].mean(axis=(1, 2))
    elif metric == "peak_mae":
        num = block["peak_abs"][:, c_idx].mean(axis=1)
    elif metric == "peak_rmse":
        num = block["peak_sq"][:, c_idx].mean(axis=1)
    elif metric == "peak_under_rate":
        num = block["peak_under_cnt"][:, c_idx].astype(np.float64).mean(axis=1)
    elif metric == "peak_under_mean":
        num = block["peak_under_sum"][:, c_idx].mean(axis=1)
    else:
        raise ValueError(f"Unknown bootstrap metric: {metric}")
    return num, counts


def paired_server_bootstrap(
    control_seeds: Sequence[dict],
    treatment_seeds: Sequence[dict],
    *,
    metric: str = "mae",
    target: str = "both",
    n_boot: int = 4999,
    seed: int = 162412,
    min_servers: int = 8,
    min_windows: int = 100,
) -> dict:
    """Server-level paired cluster bootstrap of (treatment - control).

    Averages across seeds within each arm first (so deterministic 1-run vs stochastic 3-seed
    comparisons never inflate effective sample size across seeds or overlapping windows).
    """
    require(len(control_seeds) >= 1 and len(treatment_seeds) >= 1, "Empty arm in paired bootstrap")
    ref_srv = control_seeds[0]["server_ids"]
    ref_cnt = control_seeds[0]["counts"]
    ref_cohort = control_seeds[0]["cohort"]
    for block in (*control_seeds, *treatment_seeds):
        require(np.array_equal(block["server_ids"], ref_srv), "Server ordering differs across paired arms")
        require(np.array_equal(block["counts"], ref_cnt), "Server window counts differ across paired arms")
        require(np.array_equal(block["cohort"], ref_cohort), "Evaluation cohort differs across paired arms")

    present = ref_cnt > 0
    cnt = ref_cnt[present].astype(np.float64)
    n_servers = int(present.sum())
    n_windows = int(cnt.sum())
    if n_servers < min_servers or n_windows < min_windows:
        return dict(
            metric=metric, target=target, windows=n_windows, servers=n_servers,
            control=None, treatment=None, delta=None, relative_pct=None,
            ci_low=None, ci_high=None, p=None, p_holm=None,
        )

    c_nums = [_metric_from_server_block(b, metric, target)[0][present] for b in control_seeds]
    t_nums = [_metric_from_server_block(b, metric, target)[0][present] for b in treatment_seeds]
    is_rmse = metric in ("rmse", "peak_rmse")

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_servers, np.full(n_servers, 1.0 / n_servers), size=n_boot)
    den = weights @ cnt

    if is_rmse:
        obs_c = float(np.mean([np.sqrt(num.sum() / n_windows) for num in c_nums]))
        obs_t = float(np.mean([np.sqrt(num.sum() / n_windows) for num in t_nums]))
        with np.errstate(divide="ignore", invalid="ignore"):
            sim_c = sum(np.sqrt((weights @ num) / den) for num in c_nums) / len(c_nums)
            sim_t = sum(np.sqrt((weights @ num) / den) for num in t_nums) / len(t_nums)
    else:
        c_mean_num = np.mean(c_nums, axis=0)
        t_mean_num = np.mean(t_nums, axis=0)
        obs_c = float(c_mean_num.sum() / n_windows)
        obs_t = float(t_mean_num.sum() / n_windows)
        sim_c = np.divide(weights @ c_mean_num, den, out=np.full(n_boot, np.nan), where=den > 0)
        sim_t = np.divide(weights @ t_mean_num, den, out=np.full(n_boot, np.nan), where=den > 0)

    delta = obs_t - obs_c
    samples = sim_t - sim_c
    samples = samples[np.isfinite(samples)]
    if len(samples) < 0.95 * n_boot:
        return dict(
            metric=metric, target=target, windows=n_windows, servers=n_servers,
            control=obs_c, treatment=obs_t, delta=delta,
            relative_pct=(100.0 * delta / obs_c) if obs_c else None,
            ci_low=None, ci_high=None, p=None, p_holm=None,
        )
    centered = samples - delta
    p = float((1 + np.count_nonzero(np.abs(centered) >= abs(delta))) / (len(samples) + 1))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(
        metric=metric,
        target=target,
        windows=n_windows,
        servers=n_servers,
        control=obs_c,
        treatment=obs_t,
        delta=float(delta),
        relative_pct=(100.0 * delta / obs_c) if obs_c else None,
        ci_low=float(lo),
        ci_high=float(hi),
        p=p,
        p_holm=None,
    )


def apply_holm_by_family(rows: List[dict], family_key: str = "family") -> List[dict]:
    """Apply Holm-Bonferroni correction independently within each research-question family."""
    families = {}
    for r in rows:
        families.setdefault(r.get(family_key, "all"), []).append(r)
    for group in families.values():
        holm(group)
    return rows
