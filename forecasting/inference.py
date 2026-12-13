"""Select the global model and locate its read-only checkpoint or Day 4 bundle."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .common import PAIR, require
from .data import DATASET_ID
from .data_pipeline import HISTORY, HORIZON, file_sha256
from .m2_interface import M2ForecastBundle
from .models import build, load_forecast

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "results" / "manifests"
CONFIG = ROOT / "configs" / "final.json"


def read(path):
    return json.loads(path.read_bytes())


def select(dataset, model, seed=None):
    config = read(CONFIG)
    deterministic = model in ("persistence", "mlr")
    if deterministic:
        require(seed is None, "Persistence and OLS have no seed")
    else:
        seed = config["seeds"][0] if seed is None else seed
        require(seed in config["seeds"], "Unknown research seed")
    job = dict(dataset=dataset, model=model, seed=seed, history=HISTORY,
               horizon=HORIZON, inputs=PAIR.copy(), targets=PAIR.copy())
    if model != "persistence":
        job.update(config["profiles"][dataset][model])
    return job


def lookup(job, index):
    candidates = [row for row in read(MANIFESTS / index)
                  if all(row[k] == job[k] for k in ("dataset", "model", "seed"))
                  and row.get("study", "baseline_global") == "baseline_global"]
    require(len(candidates) == 1, "Expected one global artifact")
    return candidates[0]


def resolve_model(job, device="cpu", assets=None, checkpoint=None):
    if job["model"] == "persistence":
        require(checkpoint is None, "Persistence does not take weights")
        return build(job).to(device).eval(), {"origin": "deterministic-baseline", "checkpoint_sha256": None}
    if checkpoint is None:
        require(assets is not None, "Provide --assets (M1_ASSETS) or --checkpoint")
        row = lookup(job, "checkpoints_index.json")
        checkpoint = assets / row["restore"]
        digest = file_sha256(checkpoint)
        require(digest == row["sha256"], "Restored checkpoint SHA-256 mismatch")
        origin = row["asset"]
    else:
        digest = file_sha256(checkpoint)
        origin = "explicit-checkpoint"
    keys = ("dataset", "model", "seed", "history", "horizon", "inputs", "targets")
    model = load_forecast(checkpoint, device, expected={k: job[k] for k in keys})
    return model, {"origin": origin, "checkpoint_sha256": digest}


@torch.inference_mode()
def predict(net, history, device="cpu"):
    x = np.asarray(history, dtype=np.float32)
    require(x.ndim == 3 and len(x) and x.shape[1:] == (HISTORY, len(PAIR))
            and np.isfinite(x).all(), "Expected finite [N, 24, 2] histories")
    pred = net(torch.from_numpy(x).to(device)).cpu().numpy()
    require(pred.shape == (len(x), HORIZON, len(PAIR)) and np.isfinite(pred).all(),
            "Invalid forecast")
    return pred


def day4(cache, job, *, assets=None, backup=None, folder=None):
    """Read either a new paired export or an original Phase 2A array plus restored metadata."""
    if folder is not None:
        meta = read(folder / "m2_meta.json")
        predictions = folder / "predictions.npy"
    else:
        require(assets is not None and backup is not None, "Set M1_ASSETS and M1_BACKUP or pass --folder")
        row = lookup(job, "m2_exports_index.json")
        path = assets / "B" / row["meta_path"]
        require(file_sha256(path) == row["meta_sha256"], "Unexpected handoff metadata")
        meta = read(path)
        require(meta["predictions_sha256"] == row["predictions_sha256"], "Unexpected prediction identity")
        # The private ledger maps opaque release IDs to the exact original file.
        with (backup / "ASSETS.csv").open(encoding="utf-8-sig", newline="") as f:
            entry, = [item for item in csv.DictReader(f) if item["자산 ID"] == row["asset"]]
        predictions = (backup / entry["복원 상대 경로 또는 직접 경로"]).resolve()
        require(predictions.is_relative_to(backup.resolve()), "Expected prediction inside backup")
    expected = dict(schema="model2-handoff-v1", dataset=job["dataset"], dataset_id=DATASET_ID,
                    model_name=job["model"], seed=job["seed"], split="m2_train", days=[4],
                    history=HISTORY, horizon=HORIZON, inputs=PAIR, targets=PAIR)
    require(all(meta.get(k) == v for k, v in expected.items()), "Day 4 handoff identity mismatch")
    require(meta.get("predictions_sha256") and meta.get("cohort_sha256"), "Missing handoff digests")
    bundle = M2ForecastBundle(cache, predictions, meta)
    require(bundle.view.source.name == job["dataset"] and len(bundle) == meta["count"]
            and bundle.predictions.dtype == np.dtype("<f4"), "Incompatible handoff data")
    return bundle
