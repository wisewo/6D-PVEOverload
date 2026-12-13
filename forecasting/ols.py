"""Ordinary Least Squares Multiple Linear Regression (OLS MLR) for direct multi-step forecasting.

Fits exact minimum-norm OLS with intercept over flattened standardized past windows using
bounded-memory streaming float64 normal equations and symmetric eigendecomposition (no Ridge/Lasso).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from .data_pipeline import FEATURES, file_sha256
from .models import OLSLinear, PhysicalForecast, load_forecast
from .data import JoinedWindows
from .common import parameters
from .training import columns


def pooled_stats(manifests):
    """Exact row-weighted population moments of training-only observations."""
    stats = [m["stats"] for m in manifests]
    n = np.array([s["rows"] for s in stats], dtype=np.float64)
    means = np.array([s["mean"] for s in stats], dtype=np.float64)
    stds = np.array([s["std"] for s in stats], dtype=np.float64)
    if np.any(n <= 0):
        raise ValueError("empty training statistics")
    mean = np.average(means, axis=0, weights=n)
    var = np.average(stds**2 + (means-mean)**2, axis=0, weights=n)
    std = np.sqrt(var)
    return mean.astype(np.float32), np.where(std > 1e-8, std, 1).astype(np.float32)


def solve_ols_gram(gram: np.ndarray, rhs: np.ndarray, rcond: float = 1e-12):
    """Solve min_W ||Z W - Y||_F^2 via eigendecomposition of symmetric PSD Z^T Z.

    Zeroes eigenvalues <= (rcond^2) * max_eig (matching np.linalg.lstsq singular-value cutoff rcond).
    Returns (coef_matrix [D+1, K], rank, cond).
    """
    sym = 0.5 * (gram + gram.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    max_eig = float(eigvals[-1]) if len(eigvals) else 0.0
    if not math.isfinite(max_eig) or max_eig <= 0.0:
        raise ValueError("Degenerate or nonfinite OLS Gram matrix")
    # Singular values of Z are sqrt(eigvals); lstsq cutoff is s <= rcond * s_max => eig <= rcond^2 * max_eig
    tol = (rcond * rcond) * max_eig
    keep = eigvals > tol
    rank = int(np.count_nonzero(keep))
    if rank == 0:
        raise ValueError("Zero-rank OLS design matrix")
    inv = np.zeros_like(eigvals)
    inv[keep] = 1.0 / eigvals[keep]
    w = (eigvecs * inv) @ (eigvecs.T @ rhs)
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite OLS coefficients")
    min_pos = float(eigvals[keep][0])
    cond = math.sqrt(max_eig / min_pos) if min_pos > 0.0 else float("inf")
    return w, rank, cond


def fit_ols_view(view, stats: dict, *, chunk_size: int = 65536, rcond: float = 1e-12):
    """Stream over any WindowView or JoinedWindows in float64 to fit exact OLS with intercept."""
    n = len(view)
    if n < 1:
        raise ValueError("Empty training cohort for OLS MLR")
    d = view.history * len(view.inputs)
    k = view.horizon * len(view.targets)
    xm, xs = (columns(stats, view.inputs, key).astype(np.float64) for key in ("mean", "scale"))
    ym, ys = (columns(stats, view.targets, key).astype(np.float64) for key in ("mean", "scale"))
    gram = np.zeros((d + 1, d + 1), dtype=np.float64)
    rhs = np.zeros((d + 1, k), dtype=np.float64)
    yy_sum = 0.0
    t0 = time.perf_counter()
    for lo in range(0, n, chunk_size):
        hi = min(n, lo + chunk_size)
        x_raw, y_raw = view.batch(slice(lo, hi))
        if not np.isfinite(x_raw).all() or not np.isfinite(y_raw).all():
            raise ValueError("Nonfinite OLS training input or target")
        xz = ((x_raw.astype(np.float64) - xm) / xs).reshape(hi - lo, d)
        yz = ((y_raw.astype(np.float64) - ym) / ys).reshape(hi - lo, k)
        z = np.empty((hi - lo, d + 1), dtype=np.float64)
        z[:, :d] = xz
        z[:, d] = 1.0
        gram += z.T @ z
        rhs += z.T @ yz
        yy_sum += float(np.square(yz).sum())
    w_full, rank, cond = solve_ols_gram(gram, rhs, rcond=rcond)
    # Exact training standardized MSE = (||Y||_F^2 - 2 tr(W^T Z^T Y) + tr(W^T Z^T Z W)) / (n * k)
    rss = max(0.0, yy_sum - 2.0 * float((w_full * rhs).sum()) + float((w_full * (gram @ w_full)).sum()))
    train_mse = rss / (n * k)
    seconds = time.perf_counter() - t0

    net = OLSLinear(view.history, view.horizon, len(view.inputs), len(view.targets))
    with torch.no_grad():
        net.linear.weight.copy_(torch.from_numpy(w_full[:d, :].T.astype(np.float32)))
        net.linear.bias.copy_(torch.from_numpy(w_full[d, :].astype(np.float32)))
    net.eval()
    info = dict(
        training_seconds=seconds,
        training_peak_gpu_bytes=None,
        train_count=n,
        design_columns=d + 1,
        output_columns=k,
        ols_rank=rank,
        ols_condition_number=cond,
        train_mse=train_mse,
        updates=1,
    )
    return net, info


def fit_mlr_variant(job: dict, domains, directory: Path, *, caps=None, rcond: float = 1e-12):
    """Train OLS MLR strictly on Day 1-3 training views and save a verified forecast.pt checkpoint."""
    views = [
        d.view([1, 2, 3], job["history"], job["horizon"], job["inputs"], job["targets"], cap, job["sample_seed"])
        for d, cap in zip(domains, caps or [None] * len(domains), strict=True)
    ]
    summaries = [d.moments([1, 2, 3]) for d in domains]
    mean, scale = pooled_stats([{"stats": s} for s in summaries])
    stats = dict(
        days=[1, 2, 3],
        rows=sum(s["rows"] for s in summaries),
        features=list(FEATURES),
        mean=mean.tolist(),
        scale=scale.tolist(),
    )
    train = views[0] if len(views) == 1 else JoinedWindows(views)
    net, info = fit_ols_view(train, stats, rcond=rcond)

    ck = dict(
        schema="phase-a-forecast-v2",
        purpose="phase-bm1-mlr",
        job=job,
        stats=stats,
        sources=[d.name for d in domains],
        best_steps=[1],
        state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
    )
    path = Path(directory) / "forecast.pt"
    with path.open("xb") as stream:
        torch.save(ck, stream)
    restored = load_forecast(path, "cpu")
    physical = PhysicalForecast(net, job, stats).eval()
    x_sample, _ = train.batch(slice(0, min(8, len(train))))
    with torch.inference_mode():
        tx = torch.from_numpy(x_sample)
        out_r = restored(tx)
        torch.testing.assert_close(out_r, physical(tx))
        if out_r.shape != (len(x_sample), job["horizon"], len(job["targets"])) or not torch.isfinite(out_r).all():
            raise ValueError("Failed OLS MLR checkpoint replay verification")
    info.update(
        checkpoint_bytes=path.stat().st_size,
        checkpoint_sha256=file_sha256(path),
        **parameters(restored),
    )
    return restored, info
