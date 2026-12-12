"""Standardized, leakage-guarded Model 1 -> Model 2 forecast handoff interface.

Model 2 training forecasts MUST come from splits excluded from Model 1 training (Day 4 `m2_train`,
or Day 5 `val` for validation). Exporting `m1_train` (Day 1-3) for Model 2 training is refused.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from collect_results import json_bytes, require
from data_pipeline import DAY, FEATURES, HISTORY, HORIZON, SPLITS, file_sha256
from data_v2 import PhaseData, WindowView
from dataset_smoke import DATASET_ID
from post_forecast import PAIR, Profile, parameters

SPLIT_DAYS = {"m2_train": [4], "val": [5], "test": [6]}
ALLOWED_M2_SPLITS = ("m2_train", "val", "test")


def split_view(data: PhaseData, split: str, history: int = HISTORY, horizon: int = HORIZON) -> WindowView:
    """Return the exact v1.6 sample index view for a non-training Model 2 split (Day 4/5/6)."""
    require(split in ALLOWED_M2_SPLITS, f"Split {split!r} is forbidden for Model 2 handoff (m1_train excluded)")
    require((history, horizon) == (HISTORY, HORIZON), "Model 2 handoff uses standard 24->6 windows")
    cache_root = None
    # PhaseData doesn't keep cache path directly; derive starts directly and verify via _variable_starts
    days = SPLIT_DAYS[split]
    starts = data._variable_starts(days, history, horizon)
    if data.server_tasks is not None:
        starts = starts[data.server_tasks[data.task[starts]]]
    require(len(starts) > 0, f"Empty {split} split")
    return WindowView(data, starts, days, history, horizon, PAIR, PAIR)


def verified_split_view(cache: Path, split: str) -> WindowView:
    """Load split view and cross-verify exact equality with v1.6 samples_<split>.npy."""
    require(split in ALLOWED_M2_SPLITS, f"Split {split!r} is forbidden for Model 2 handoff (m1_train excluded)")
    data = PhaseData(cache)
    view = split_view(data, split)
    indexed = np.load(Path(cache) / f"samples_{split}.npy", mmap_mode="r", allow_pickle=False)
    require(np.array_equal(view.starts, indexed), f"v1.6 index mismatch for split {split}")
    return view


@torch.inference_mode()
def export_m2_predictions(
    net,
    cache: Path,
    split: str,
    *,
    dataset: str,
    model_name: str,
    seed: Optional[int],
    device,
    batch_size: int,
    work: Path,
    lineage: Dict[str, object],
) -> dict:
    """Generate predictions.npy + m2_meta.json for Model 2 on a verified non-m1_train split."""
    view = verified_split_view(cache, split)
    pred_path = Path(work) / "predictions.npy"
    pred_mm = np.lib.format.open_memmap(pred_path, mode="w+", dtype="<f4", shape=(len(view), HORIZON, len(PAIR)))
    seconds = 0.0
    peak_gpu = None
    net.eval()
    dev = torch.device(device)
    for lo in range(0, len(view), batch_size):
        sl = slice(lo, min(len(view), lo + batch_size))
        x, _ = view.batch(sl)
        with Profile(dev) as p:
            y_hat = net(torch.from_numpy(x).to(dev)).cpu().numpy()
        require(y_hat.shape == (sl.stop - sl.start, HORIZON, len(PAIR)) and np.isfinite(y_hat).all(),
                "Invalid Model 2 export forecast")
        pred_mm[sl] = y_hat.astype(np.float32)
        seconds += p.seconds
        if p.peak is not None:
            peak_gpu = max(peak_gpu or 0, p.peak)
    pred_mm.flush()
    del pred_mm

    keys = json.loads((Path(cache) / "task_keys.json").read_text(encoding="utf-8"))
    tasks = view.source.task[view.starts]
    servers = {keys[int(i)][0] for i in np.unique(tasks)}
    endpoints = np.asarray(view.starts + HISTORY, dtype="<i8")
    cohort = hashlib.sha256(endpoints.tobytes()).hexdigest()
    pred_sha = file_sha256(pred_path)

    meta = dict(
        schema="model2-handoff-v1",
        dataset=dataset,
        dataset_id=DATASET_ID,
        split=split,
        days=SPLIT_DAYS[split],
        model_name=model_name,
        seed=seed,
        history=HISTORY,
        horizon=HORIZON,
        inputs=list(PAIR),
        targets=list(PAIR),
        count=len(view),
        servers=len(servers),
        workloads=int(len(np.unique(tasks))),
        cohort_sha256=cohort,
        predictions_sha256=pred_sha,
        inference_seconds=seconds,
        inference_peak_gpu_bytes=peak_gpu,
        historical_evaluation_warning=(
            "Day 5 (val) was previously used in v1 validation and Phase A-X."
            if split == "val" else
            "Day 6 (test) was previously evaluated in v1 final test."
            if split == "test" else
            "Day 4 (m2_train) was excluded from Model 1 training and HPO."
        ),
        lineage=dict(lineage),
        **parameters(net),
    )
    meta_path = Path(work) / "m2_meta.json"
    meta_path.write_bytes(json_bytes(meta))
    return meta


class M2ForecastBundle:
    """Read-only random-access interface exposing all 11 required Model 2 handoff fields.

    Combines verified v1.6 cache arrays (mmap) with a verified Model 1 predictions.npy array
    (either newly exported on Day 4 `m2_train` or reused from Phase A-X / B0 on Day 5 `val`).
    """

    def __init__(self, cache: Path, predictions_path: Path, meta: dict, *, verify_sha: bool = True):
        self.cache = Path(cache)
        self.predictions_path = Path(predictions_path)
        self.meta = dict(meta)
        split = meta["split"]
        require(split in ALLOWED_M2_SPLITS, f"Forbidden Model 2 split: {split}")
        if verify_sha and meta.get("predictions_sha256"):
            require(file_sha256(self.predictions_path) == meta["predictions_sha256"],
                    "Model 2 predictions.npy SHA-256 mismatch")
        self.view = verified_split_view(self.cache, split)
        self.keys = json.loads((self.cache / "task_keys.json").read_text(encoding="utf-8"))
        self.predictions = np.load(self.predictions_path, mmap_mode="r", allow_pickle=False)
        require(self.predictions.shape == (len(self.view), HORIZON, len(PAIR)),
                "Model 2 predictions shape mismatch")
        endpoints = np.asarray(self.view.starts + HISTORY, dtype="<i8")
        cohort = hashlib.sha256(endpoints.tobytes()).hexdigest()
        if meta.get("cohort_sha256"):
            require(cohort == meta["cohort_sha256"], "Model 2 cohort SHA-256 mismatch")
        self.cohort_sha256 = cohort

    def __len__(self) -> int:
        return len(self.view)

    def get(self, indices) -> dict:
        """Return aligned arrays/metadata for Model 2 consumption (all 11 required fields)."""
        idx = np.asarray(indices, dtype=np.int64)
        starts = self.view.starts[idx]
        past_history, future_truth = self.view.batch(idx)
        forecast_6 = np.asarray(self.predictions[idx], dtype=np.float32)
        valid_mask = self.view.source.real[starts[:, None] + HISTORY + np.arange(HORIZON)]
        task_ids_num = self.view.source.task[starts]
        server_id = [self.keys[int(t)][0] for t in task_ids_num]
        workload_id = [self.keys[int(t)][1] for t in task_ids_num]
        decision_timestamp = self.view.source.windows[starts + HISTORY].astype(np.int64)
        return dict(
            dataset=self.meta["dataset"],
            server_id=server_id,
            workload_id=workload_id,
            decision_timestamp=decision_timestamp,
            past_history=past_history,
            forecast_6=forecast_6,
            future_truth=future_truth,
            valid_mask=valid_mask,
            model_name=self.meta["model_name"],
            seed=self.meta.get("seed"),
            split=dict(name=self.meta["split"], days=self.meta["days"]),
            lineage=dict(
                dataset_id=self.meta.get("dataset_id", DATASET_ID),
                cohort_sha256=self.cohort_sha256,
                predictions_sha256=self.meta.get("predictions_sha256"),
                **self.meta.get("lineage", {}),
            ),
        )
