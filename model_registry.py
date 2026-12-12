"""All forecast modules consume [batch, history, inputs] and emit [batch, horizon, targets]."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from model1 import LSTM, Transformer
from hpo import LEARNED

MODELS = ("persistence", "moving_average", *LEARNED)


class Baseline(nn.Module):
    def __init__(self, cols, horizon, window):
        super().__init__()
        self.cols, self.horizon, self.window = cols, horizon, window

    def forward(self, x):
        return x[:, -self.window:, self.cols].mean(1, keepdim=True).expand(-1, self.horizon, -1)


class DirectLSTM(LSTM):
    def forward(self, x):
        values, _ = self.rnn(x)
        return self.head(values[:, -1]).reshape(len(x), -1, self.targets)


class DirectTransformer(Transformer):
    def forward(self, x):
        encoded = self.encoder(self.embedding(x) + self.position[:, :x.shape[1]])
        return self.head(encoded[:, -1]).reshape(len(x), -1, self.targets)


class TemporalLinear(nn.Module):
    def __init__(self, h, f, channels, individual):
        super().__init__()
        self.shared = not individual
        self.layers = nn.ModuleList(nn.Linear(h, f) for _ in range(channels if individual else 1))

    def forward(self, x):
        if self.shared:
            return self.layers[0](x)
        return torch.stack([layer(x[:, i]) for i, layer in enumerate(self.layers)], dim=1)


class LinearForecast(nn.Module):
    def __init__(self, h, f, cols, individual=False, kernel=None):
        super().__init__()
        self.cols, self.kernel = cols, kernel
        self.linear = TemporalLinear(h, f, len(cols), individual)
        if kernel is not None:
            if not 1 <= kernel <= h or kernel % 2 == 0:
                raise ValueError("DLinear needs an odd kernel within the history")
            self.trend = TemporalLinear(h, f, len(cols), individual)

    def forward(self, x):
        x = x[:, :, self.cols].transpose(1, 2)
        if self.kernel is None:
            last = x[:, :, -1:]
            out = self.linear(x - last) + last
        else:
            pad = self.kernel // 2
            trend = F.avg_pool1d(F.pad(x, (pad, pad), mode="replicate"), self.kernel, stride=1)
            out = self.linear(x - trend) + self.trend(trend)
        return out.transpose(1, 2)


class CausalBlock(nn.Module):
    def __init__(self, source, width, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.first = nn.Conv1d(source, width, kernel, dilation=dilation)
        self.second = nn.Conv1d(width, width, kernel, dilation=dilation)
        self.skip = nn.Conv1d(source, width, 1) if source != width else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.drop(F.relu(self.first(F.pad(x, (self.pad, 0)))))
        y = self.drop(F.relu(self.second(F.pad(y, (self.pad, 0)))))
        return F.relu(self.skip(x) + y)


class TCN(nn.Module):
    def __init__(self, n, f, t, hidden, layers, kernel, dropout):
        super().__init__()
        self.blocks = nn.Sequential(*(CausalBlock(n if i == 0 else hidden, hidden, kernel,
                                                   2**i, dropout) for i in range(layers)))
        self.out = nn.Linear(hidden, f * t)
        self.targets = t

    def forward(self, x):
        return self.out(self.blocks(x.transpose(1, 2))[:, :, -1]).reshape(len(x), -1, self.targets)


def instance_stats(x):
    mean = x.mean(dim=1, keepdim=True)
    scale = (x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    return (x - mean) / scale, mean, scale


class MixerBlock(nn.Module):
    def __init__(self, h, n, hidden, dropout):
        super().__init__()
        self.time_norm = nn.LayerNorm((h, n))
        self.feature_norm = nn.LayerNorm((h, n))
        self.time = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(dropout))
        self.feature = nn.Sequential(nn.Linear(n, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, n), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.time(self.time_norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.feature(self.feature_norm(x))


class TSMixer(nn.Module):
    def __init__(self, h, f, n, cols, hidden, layers, dropout):
        super().__init__()
        self.cols = cols
        self.blocks = nn.Sequential(*(MixerBlock(h, n, hidden, dropout) for _ in range(layers)))
        self.head = nn.Linear(h, f)

    def forward(self, x):
        x, mean, scale = instance_stats(x)
        y = self.head(self.blocks(x).transpose(1, 2)).transpose(1, 2)
        return (y * scale + mean)[:, :, self.cols]


def encoder(hidden, heads, layers, ffn, dropout):
    layer = nn.TransformerEncoderLayer(hidden, heads, ffn, dropout, activation="gelu", batch_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class ITransformer(nn.Module):
    def __init__(self, h, f, cols, hidden, heads, layers, ffn, dropout):
        super().__init__()
        self.cols = cols
        self.embed = nn.Linear(h, hidden)
        self.encoder = encoder(hidden, heads, layers, ffn, dropout)
        self.head = nn.Linear(hidden, f)

    def forward(self, x):
        x, mean, scale = instance_stats(x)
        y = self.head(self.encoder(self.embed(x.transpose(1, 2)))).transpose(1, 2)
        return (y * scale + mean)[:, :, self.cols]


class PatchTST(nn.Module):
    def __init__(self, h, f, cols, hidden, heads, layers, ffn, dropout, patch, stride):
        super().__init__()
        if not 1 <= stride <= patch <= h:
            raise ValueError("Invalid patch or stride for input history")
        self.cols, self.patch, self.stride = cols, patch, stride
        patches = 1 + (h + stride - patch) // stride
        self.embed = nn.Linear(patch, hidden)
        self.pos = nn.Parameter(torch.empty(1, patches, hidden))
        nn.init.normal_(self.pos, std=0.02)
        self.encoder = encoder(hidden, heads, layers, ffn, dropout)
        self.head = nn.Linear(patches * hidden, f)

    def forward(self, x):
        x, mean, scale = instance_stats(x[:, :, self.cols])
        series = F.pad(x.transpose(1, 2), (0, self.stride), mode="replicate")
        tokens = series.unfold(-1, self.patch, self.stride).flatten(0, 1)
        encoded = self.encoder(self.embed(tokens) + self.pos)
        y = self.head(encoded.flatten(1)).reshape(len(x), len(self.cols), -1)
        return y.transpose(1, 2) * scale + mean


class OLSLinear(nn.Module):
    """Ordinary Least Squares multiple linear regression over flattened past inputs with intercept."""
    def __init__(self, h, f, n, t):
        super().__init__()
        self.history, self.horizon, self.inputs, self.targets = h, f, n, t
        self.linear = nn.Linear(h * n, f * t, bias=True)

    def forward(self, x):
        return self.linear(x.reshape(len(x), -1)).reshape(len(x), self.horizon, self.targets)


class DirectTrees(nn.Module):
    """One CPU booster per (horizon, target), serialized as LightGBM model text."""
    def __init__(self, horizon, targets, threads=4):
        super().__init__()
        self.horizon, self.targets, self.threads = horizon, targets, threads
        self.boosters = []

    def restore(self, texts):
        import lightgbm as lgb
        self.boosters = [lgb.Booster(model_str=text) for text in texts]

    def forward(self, x):
        import numpy as np
        if len(self.boosters) != self.horizon * self.targets:
            raise ValueError("Incomplete LightGBM heads")
        matrix = x.detach().cpu().numpy().reshape(len(x), -1)
        y = np.column_stack([b.predict(matrix, num_threads=self.threads) for b in self.boosters])
        return torch.as_tensor(y, dtype=x.dtype, device=x.device).reshape(len(x), self.horizon, self.targets)


def build(job):
    name, h, f = job["model"], job["history"], job["horizon"]
    inputs, targets = job["inputs"], job["targets"]
    n, t = len(inputs), len(targets)
    # A direct head can forecast a resource excluded by an input-feature ablation.
    cols = [] if name in ("lstm", "transformer", "lightgbm", "tcn", "mlr") else [inputs.index(k) for k in targets]
    p = {k: v for k, v in job.get("params", {}).items() if k not in ("lr", "batch", "optimizer")}
    if name == "mlr":
        return OLSLinear(h, f, n, t)
    if name in ("persistence", "moving_average"):
        window = 1 if name == "persistence" else p.get("window", h)
        if not 1 <= window <= h:
            raise ValueError("Invalid moving-average window")
        return Baseline(cols, f, window)
    if name in ("lstm", "transformer"):
        net = (DirectLSTM if name == "lstm" else DirectTransformer)(n, t, **p)
        if name == "transformer" and h != net.position.shape[1]:
            net.position = nn.Parameter(torch.empty(1, h, net.position.shape[-1]))
            nn.init.normal_(net.position, std=0.02)
        if net.head.out_features != f * t:
            net.head = nn.Linear(net.head.in_features, f * t)
        return net
    if name in ("dlinear", "nlinear"):
        return LinearForecast(h, f, cols, **p)
    if name == "lightgbm":
        return DirectTrees(f, t, job.get("tree_threads", 4))
    if name == "tcn":
        return TCN(n, f, t, **p)
    if name == "tsmixer":
        return TSMixer(h, f, n, cols, **p)
    return {"itransformer": ITransformer, "patchtst": PatchTST}[name](h, f, cols, **p)


class PhysicalForecast(nn.Module):
    """Inference adapter for Oracle, Router and Allocation, including frozen v1 checkpoints."""
    def __init__(self, net, job, stats):
        super().__init__()
        self.net = net
        for kind, names in (("x", job["inputs"]), ("y", job["targets"])):
            cols = [stats["features"].index(n) for n in names]
            for key in ("mean", "scale"):
                self.register_buffer(kind + "_" + key, torch.tensor([stats[key][i] for i in cols]))
        if not all(torch.isfinite(b).all() for b in self.buffers()) or (self.x_scale <= 0).any() or (self.y_scale <= 0).any():
            raise ValueError("Invalid normalization in checkpoint")

    def forward(self, x):
        return (self.net((x - self.x_mean) / self.x_scale) * self.y_scale + self.y_mean).clamp(0, 1)


def load_forecast(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("schema") == "phase-a-forecast-v2":
        job, stats = ck["job"], ck["stats"]
    else:
        r = ck["report"]
        if r["schema"] != "model1-v1":
            raise ValueError("Unknown forecast checkpoint")
        job = {k: r[k] for k in ("history", "horizon", "inputs", "targets")}
        job["model"] = r["config"]["model"]
        stats = r["train_stats"]
    net = build(job)
    if isinstance(net, DirectTrees):
        net.restore(ck["boosters"])
    else:
        net.load_state_dict(ck["state_dict"], strict=True)
    return PhysicalForecast(net, job, stats).to(device).eval()
