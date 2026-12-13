"""Serialization, validation and timing shared by training, scoring and handoff."""
import hashlib
import json
import time

import torch

PAIR = ["cpu_mean", "mem_mean"]


def json_bytes(value):
    return json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False).encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def parameters(net):
    core = getattr(net, "net", net)
    return dict(torch_parameters=sum(p.numel() for p in core.parameters()), tree_leaf_values=None)


class Profile:
    def __init__(self, device):
        self.device = torch.device(device)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def __enter__(self):
        self.sync()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.sync()
        self.seconds = time.perf_counter()-self.start
        self.peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None
