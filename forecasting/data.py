"""Read-only, day-scoped views of the verified v1.6 cache. Days are one-based."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .data_pipeline import DAY, FEATURES, HISTORY, HORIZON
from .common import digest


class PhaseData:
    def __init__(self, cache, server=None):
        root = Path(cache)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["schema"] != "v1.6-cache-1" or tuple(manifest["features"]) != FEATURES:
            raise ValueError("Unexpected v1.6 feature schema")
        self.name = manifest["dataset"]
        self.counts = manifest["task_samples_by_day"][:3]
        self.server = server

        def load(name):
            return np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False)

        self.values, self.windows, self.real = map(load, ("values", "window", "real"))
        self.starts = load("samples_m1_train")
        self.task, self.segment = map(load, ("task_index", "segment"))
        self.server_tasks = None
        if server is not None:
            keys = json.loads((root / "task_keys.json").read_text(encoding="utf-8"))
            self.server_tasks = np.asarray([k[0] == server for k in keys])
            if not self.server_tasks.any():
                raise ValueError(f"Unknown server {server}")

    def moments(self, fit_days):
        if list(fit_days) not in ([1, 2], [1, 2, 3]):
            raise ValueError("Invalid normalization fit days")
        count = 0
        total = np.zeros(len(FEATURES), np.float64)
        squares = total.copy()
        for lo in range(0, len(self.windows), 250_000):
            sl = slice(lo, lo + 250_000)
            w = self.windows[sl]
            keep = self.real[sl] & (w >= 0) & (w < max(fit_days) * DAY)
            if self.server_tasks is not None:
                keep &= self.server_tasks[self.task[sl]]
            # Gather approved rows before reading values, including in mmap mode.
            x = self.values[lo + np.flatnonzero(keep)].astype(np.float64)
            count += len(x)
            total += x.sum(axis=0)
            squares += np.square(x).sum(axis=0)
        if not count or not np.isfinite(total).all():
            raise ValueError("Empty or nonfinite fit rows")
        mean = total / count
        std = np.sqrt(np.maximum(0, squares / count - mean**2))
        return dict(days=list(fit_days), rows=count, features=list(FEATURES), std=std.tolist(),
                    mean=mean.tolist(), scale=np.where(std > 1e-8, std, 1).tolist())

    def _variable_starts(self, days, h, f):
        """Derive alternate windows using only row metadata and the requested target days."""
        pieces = []
        for lo in range(0, len(self.windows) - h - f + 1, 250_000):
            hi = min(lo + 250_000, len(self.windows) - h - f + 1)
            a = np.arange(lo, hi)
            end = a + h + f - 1
            d = self.windows[a+h] // DAY + 1
            valid = (np.isin(d, days) & (self.windows[end] // DAY + 1 == d)
                     & (self.windows[end] - self.windows[a] == h + f - 1)
                     & (self.task[a] == self.task[end]) & (self.segment[a] == self.segment[end]))
            a = a[valid]
            for offset in range(h, h + f):
                a = a[self.real[a + offset]]
            pieces.append(a)
        return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)

    def view(self, days, history, horizon, inputs, targets, cap, seed):
        if list(days) not in ([1, 2], [3], [1, 2, 3]) or min(history, horizon) < 1:
            raise ValueError("Phase A only supports training days 1–3")
        if (history, horizon) == (HISTORY, HORIZON):
            a = self.starts
            if not len(a) or a.min() < 0 or a.max() + history + horizon > len(self.windows):
                raise ValueError("Invalid training index bounds")
            first = self.windows[a + history]
            last = self.windows[a + history + horizon - 1]
            d = first // DAY + 1
            if (np.any(first - self.windows[a] != history) or np.any(last - first != horizon - 1)
                    or np.any(last // DAY + 1 != d) or np.any((d < 1) | (d > 3))
                    or np.bincount(d, minlength=4)[1:].tolist() != self.counts):
                raise ValueError("Corrupt training index or cross-day target")
            a = a[np.isin(d, days)]
            for lo in range(0, len(a), 250_000):
                starts = a[lo:lo+250_000]
                ends = starts + history + horizon - 1
                if (np.any(self.task[starts] != self.task[ends])
                        or np.any(self.segment[starts] != self.segment[ends])
                        or any(not self.real[starts + history + k].all() for k in range(horizon))):
                    raise ValueError("Task, segment or observed-target contract violated")
        else:
            a = self._variable_starts(days, history, horizon)
        if self.server_tasks is not None:
            a = a[self.server_tasks[self.task[a]]]
        if cap is not None:
            if cap < 1:
                raise ValueError("Positive sample cap required")
            if cap < len(a):
                a = a[np.sort(np.random.default_rng(seed).choice(len(a), cap, replace=False))]
        if not len(a):
            raise ValueError("Empty target cohort")
        return WindowView(self, a, days, history, horizon, inputs, targets)


class WindowView:
    def __init__(self, source, starts, days, history, horizon, inputs, targets):
        self.source, self.starts = source, starts
        self.history, self.horizon = history, horizon
        self.inputs, self.targets = list(inputs), list(targets)
        for names in (inputs, targets):
            if not names or len(set(names)) != len(names):
                raise ValueError("Feature names must be unique")
        self.x_cols = [FEATURES.index(k) for k in inputs]
        self.y_cols = [FEATURES.index(k) for k in targets]
        self.days = list(days)
        self.audit = dict(days=self.days, count=len(self),
                          sha256=hashlib.sha256(starts.astype("<i8", copy=False).tobytes()).hexdigest())

    def __len__(self):
        return len(self.starts)

    def batch(self, indices):
        a = self.starts[indices]
        x = self.source.values[(a[:, None] + np.arange(self.history))[:, :, None], self.x_cols]
        y = self.source.values[(a[:, None] + self.history + np.arange(self.horizon))[:, :, None], self.y_cols]
        return x, y


def phase_views(data, job):
    final = job["stage"] in ("A4", "A+3")
    fit, val = ([1, 2, 3], []) if final else ([1, 2], [3])
    if job["fit_days"] != fit or job["val_days"] != val or job["dataset"] != data.name:
        raise ValueError("Job requested an invalid split or dataset")
    stats = data.moments(fit)

    def view(days, cap):
        return data.view(days, job["history"], job["horizon"], job["inputs"], job["targets"],
                         cap, job["sample_seed"])

    train = view(fit, job["train_cap"])
    valid = view(val, job["val_cap"]) if val else None
    audit = dict(train=train.audit, validation=valid.audit if valid else None,
                 stats_sha256=digest(stats))
    return train, valid, stats, audit


DATASET_ID = "dc52fbf80e964b7da2097d73d233b757"
# Exact manifest from the finalized v1.6 dataset registration.
MANIFEST = {
    "alibaba/alibaba_server_audit_v15.parquet": (6650588, "a1c04bdafb92bebdd082a7deb6de5c67fc8ca3893dbc70c7002f09fb5922ed67"),
    "alibaba/alibaba_server_window_checked.parquet": (2925817, "d1925ebf440c3291e6daab6b991c60fbe39cf76799bda4ff51d1f552e92f12be"),
    "alibaba/alibaba_task_meta.parquet": (17710, "91409e47a188fec74dea4a3b23b1ec2cd6cc4b5f71ff74d221c88082ce9b666d"),
    "alibaba/alibaba_task_window.parquet": (14486040, "9ba9298ff6c348f136e3af598ef001f4731bbf613b2ac420a3b7a12d43b83797"),
    "borg/borg_server_audit.parquet": (13856904, "abe17a76c6caa438efeefee72fde8f99f5fe805547da041024ecb005d380f451"),
    "borg/borg_server_window.parquet": (5070628, "710a7066c4b0401d418a576f3651127bce5bae1f149ac7106b6fd9d31c06ff4e"),
    "borg/borg_task_meta.parquet": (2800335, "185f71cf86745ab519c0030fd60af0b385d8fcda4e7f040d989c262b11ce7ec8"),
    "borg/borg_task_window.parquet": (234737555, "83beafcd239bda5a4609b1332fba91b07fc0520b637cdb549eca9615309e7b48"),
}


def verify_files(root):
    root = Path(root)
    actual = {p.relative_to(root).as_posix()
              for p in root.rglob("*.parquet") if p.is_file()}
    if actual != set(MANIFEST):
        raise RuntimeError(f"Parquet manifest mismatch: missing={sorted(set(MANIFEST)-actual)}, extra={sorted(actual-set(MANIFEST))}")
    total = 0
    for relative, (size, expected) in MANIFEST.items():
        path = root / relative
        if path.stat().st_size != size:
            raise RuntimeError(f"File size mismatch: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"SHA256 mismatch: {relative}")
        total += size
        print(f"VERIFIED {relative} bytes={size}", flush=True)
    return total


class JoinedWindows:
    def __init__(self, views):
        self.views = views
        self.ends = np.cumsum([len(v) for v in views])
        first = views[0]
        self.history, self.horizon = first.history, first.horizon
        self.inputs, self.targets = first.inputs, first.targets
        if any((v.history,v.horizon,v.inputs,v.targets) !=
               (self.history,self.horizon,self.inputs,self.targets) for v in views):
            raise ValueError("Incompatible pooled views")

    def __len__(self):
        return int(self.ends[-1])

    def batch(self, sl):
        # TensorWindows and tree_matrix extract disjoint sequential slices before shuffling.
        lo, hi, step = sl.indices(len(self))
        if step != 1 or hi <= lo:
            raise ValueError("Expected a nonempty contiguous extraction")
        pieces = []
        start = 0
        for end, v in zip(self.ends, self.views):
            if lo < end and hi > start:
                pieces.append(v.batch(slice(max(lo-start,0), min(hi,end)-start)))
            start = end
        return tuple(np.concatenate(arrays) for arrays in zip(*pieces))


def day5(data, job, qualified_history=None):
    h, f = job["history"], job["horizon"]
    common = qualified_history or h
    if common < h:
        raise ValueError("Qualification history is too short")
    if not hasattr(data, "day5_origins"):
        data.day5_origins = {}
    if (common,f) not in data.day5_origins:
        origins = data._variable_starts([5], common, f) + common
        if data.server_tasks is not None:
            origins = origins[data.server_tasks[data.task[origins-1]]]
        data.day5_origins[common,f] = origins
    starts = data.day5_origins[common,f] - h
    if not len(starts) and data.server is None:
        raise ValueError("No qualifying Day 5 windows for this scope")
    return WindowView(data, starts, [5], h, f, job["inputs"], job["targets"])
