"""Model 1: direct multi-horizon, global task-level resource forecasting."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

HISTORY, HORIZON = 24, 6
TARGETS = {"cpu": ("cpu_mean",), "mem": ("mem_mean",),
           "joint": ("cpu_mean", "mem_mean")}
BASELINES = ("persistence", "moving_average")
MODELS = BASELINES + ("lstm", "transformer")


def feature_names(mode, use_max=False):
    targets = TARGETS[mode]
    inputs = tuple(f for t in targets for f in
                   ((t, t.replace("_mean", "_max")) if use_max else (t,)))
    return inputs, targets


def baseline(x, model, target_cols, window=24):
    if not 1 <= window <= HISTORY:
        raise ValueError("moving-average window must be 1..24")
    # Select only the target channels, even with max features enabled.
    z = x[..., list(target_cols)]
    if model == "persistence":
        value = z[:, -1:, :]
    elif model == "moving_average":
        value = z[:, -window:, :].mean(dim=1, keepdim=True)
    else:
        raise ValueError(model)
    return value.expand(-1, HORIZON, -1)


class LSTM(nn.Module):
    def __init__(self, inputs, targets, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.targets = targets
        self.rnn = nn.LSTM(inputs, hidden, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0)
        self.head = nn.Linear(hidden, HORIZON * targets)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(h[:, -1]).reshape(len(x), HORIZON, self.targets)


class Transformer(nn.Module):
    def __init__(self, inputs, targets, hidden=128, layers=2, dropout=0.1,
                 heads=4, ffn=256):
        super().__init__()
        self.targets = targets
        self.embedding = nn.Linear(inputs, hidden)
        self.position = nn.Parameter(torch.empty(1, HISTORY, hidden))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, ffn, dropout,
                                           activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(hidden, HORIZON * targets)

    def forward(self, x):
        h = self.encoder(self.embedding(x) + self.position[:, :x.shape[1]])
        return self.head(h[:, -1]).reshape(len(x), HORIZON, self.targets)


def build_model(name, inputs, targets):
    return {"lstm": LSTM, "transformer": Transformer}[name](inputs, targets)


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


class Metrics:
    """Micro-average over samples and forecast steps, per resource and horizon."""
    def __init__(self, targets):
        self.n = 0
        self.abs = np.zeros((HORIZON, len(targets)), dtype=np.float64)
        self.sq = np.zeros_like(self.abs)
        self.targets = targets

    def update(self, prediction, target):
        p, y = np.asarray(prediction), np.asarray(target)
        if p.shape != y.shape or p.shape[1:] != self.abs.shape:
            raise ValueError("forecast shape mismatch")
        e = p.astype(np.float64) - y
        if not np.isfinite(e).all():
            raise ValueError("nonfinite forecast")
        self.abs += np.abs(e).sum(axis=0)
        self.sq += (e*e).sum(axis=0)
        self.n += len(e)

    def result(self):
        if not self.n:
            raise ValueError("empty evaluation")
        return {name: {"mae": float(self.abs[:, j].mean()/self.n),
                       "rmse": float(np.sqrt(self.sq[:, j].mean()/self.n)),
                       "mae_by_horizon": (self.abs[:, j]/self.n).tolist(),
                       "rmse_by_horizon": np.sqrt(self.sq[:, j]/self.n).tolist()}
                for j, name in enumerate(self.targets)}


def mixed_batches(datasets, batch_size, seed):
    """Shuffle every training index once without materializing input windows."""
    ends = np.cumsum([len(d) for d in datasets])
    if not len(ends) or ends[-1] == 0 or batch_size <= 0:
        raise ValueError("empty training data or invalid batch size")
    order = np.random.default_rng(seed).permutation(int(ends[-1]))
    offsets = np.r_[0, ends[:-1]]
    for lo in range(0, len(order), batch_size):
        indices = order[lo:lo+batch_size]
        source = np.searchsorted(ends, indices, side="right")
        x_parts, y_parts, positions = [], [], []
        for i, d in enumerate(datasets):
            pos = np.flatnonzero(source == i)
            if len(pos):
                x, y = d.batch(indices[pos] - offsets[i])
                x_parts.append(x)
                y_parts.append(y)
                positions.append(pos)
        restore = np.argsort(np.concatenate(positions))
        yield np.concatenate(x_parts)[restore], np.concatenate(y_parts)[restore]
