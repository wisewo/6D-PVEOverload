"""All forecast modules consume [batch, history, inputs] and emit [batch, horizon, targets]."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


from .data_pipeline import HORIZON

MODELS = ("persistence", "mlr", "lstm", "patchtst", "itransformer")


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


def instance_stats(x):
    mean = x.mean(dim=1, keepdim=True)
    scale = (x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    return (x - mean) / scale, mean, scale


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


def build(job):
    name, h, f = job["model"], job["history"], job["horizon"]
    inputs, targets = job["inputs"], job["targets"]
    n, t = len(inputs), len(targets)
    p = {k: v for k, v in job.get("params", {}).items() if k not in ("lr", "batch", "optimizer")}
    if name not in MODELS:
        raise ValueError(f"Unsupported Model 1 family: {name}")
    if name == "mlr":
        return OLSLinear(h, f, n, t)
    if name == "lstm":
        net = DirectLSTM(n, t, **p)
        if net.head.out_features != f * t:
            net.head = nn.Linear(net.head.in_features, f * t)
        return net
    cols = [inputs.index(k) for k in targets]
    if name == "persistence":
        return Baseline(cols, f, 1)
    return {"itransformer": ITransformer, "patchtst": PatchTST}[name](h, f, cols, **p)


class PhysicalForecast(nn.Module):
    """Apply checkpoint statistics and return capacity ratios."""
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


def load_forecast(path, device="cpu", *, expected=None):
    """Load original v2 state dictionaries without migrating or editing checkpoints."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("schema") != "phase-a-forecast-v2":
        raise ValueError("Expected phase-a-forecast-v2. Use the archived loader for v1.")
    job = ck["job"]
    if expected and any(job.get(k) != value for k, value in expected.items()):
        raise ValueError("Checkpoint and requested model, domain, seed or window contract differ")
    net = build(job)
    net.load_state_dict(ck["state_dict"], strict=True)
    return PhysicalForecast(net, job, ck["stats"]).to(device).eval()
