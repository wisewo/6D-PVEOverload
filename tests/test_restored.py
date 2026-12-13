"""Opt-in parity tests on the Phase 2A offline assets, no training or task submission."""
import csv
import hashlib
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from forecasting.inference import ROOT, MANIFESTS, day4, predict, read, resolve_model, select
from forecasting.models import load_forecast
from forecasting.m2_interface import verified_split_view


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    if not os.getenv("M1_PARITY"):
        pytest.skip("Set M1_PARITY=1, M1_ASSETS and M1_BACKUP for archived parity")
    assets = Path(os.environ["M1_ASSETS"])
    backup = Path(os.environ["M1_BACKUP"])
    sandbox = tmp_path_factory.mktemp("original")
    for name, digest in read(ROOT / "experiments" / "source.json").items():
        raw = (assets / "code" / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        (sandbox / name).write_bytes(raw)
    sys.path.insert(0, str(sandbox))
    try:
        old = importlib.import_module("model_registry")
        assert Path(old.__file__).parent == sandbox
        yield assets, backup, old
    finally:
        sys.path.remove(str(sandbox))


@torch.inference_mode()
def test_original_weights(archive):
    assets, _, old = archive
    rows = read(MANIFESTS / "checkpoints_index.json")
    assert len(rows) == 234
    for row in rows:
        path = assets / row["restore"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        n = row["history"] * len(row["inputs"])
        x = torch.linspace(0, 1, 2 * n).reshape(2, row["history"], -1)
        result = load_forecast(path)(x)
        assert torch.isfinite(result).all() and result.shape == (2, 6, len(row["targets"]))
        torch.testing.assert_close(result, old.load_forecast(path)(x), rtol=0, atol=0)


@torch.inference_mode()
def test_day4_predictions(archive):
    assets, backup, old = archive
    rows = read(MANIFESTS / "m2_exports_index.json")
    assert len(rows) == 22
    errors = []
    for row in rows:
        job = select(row["dataset"], row["model"], row["seed"])
        model, lineage = resolve_model(job, assets=assets)
        cache = assets / "cache" / job["dataset"]
        bundle = day4(cache, job, assets=assets, backup=backup)
        batch = bundle.get(np.array([0, len(bundle) // 2, len(bundle) - 1]))
        assert {"dataset", "server_id", "workload_id", "decision_timestamp", "past_history",
                "forecast_6", "future_truth", "valid_mask", "model_name", "seed", "split"} <= set(batch)
        assert batch["past_history"].shape == (3, 24, 2)
        assert batch["future_truth"].shape == batch["forecast_6"].shape == (3, 6, 2)
        assert batch["valid_mask"].shape == (3, 6) and batch["valid_mask"].all()
        assert batch["split"] == {"name": "m2_train", "days": [4]}
        assert batch["lineage"]["checkpoint_sha256"] == lineage["checkpoint_sha256"]
        if job["model"] == "persistence":
            original = old.build(job).eval()
        else:
            checkpoints = read(MANIFESTS / "checkpoints_index.json")
            entry, = [r for r in checkpoints if r["sha256"] == lineage["checkpoint_sha256"]]
            original = old.load_forecast(assets / entry["restore"])
        x = batch["past_history"]
        actual = predict(model, x)
        np.testing.assert_array_equal(actual, original(torch.from_numpy(x)).numpy())
        np.testing.assert_allclose(actual, batch["forecast_6"], rtol=1e-4, atol=1e-5)
        errors.append(float(np.max(np.abs(actual - batch["forecast_6"]))))
    print(f"Day 4: {len(rows)} bundles, {3 * len(errors)} windows, max abs error {max(errors)}")


def test_day5_reuse(archive):
    assets, backup, _ = archive
    with (MANIFESTS / "external.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] in {"ax-reused", "day5-ols"}]
    assert len(rows) == 22
    with (backup / "ASSETS.csv").open(encoding="utf-8-sig") as f:
        paths = {r["자산 ID"]: r["복원 상대 경로 또는 직접 경로"] for r in csv.DictReader(f)}
    views = {d: verified_split_view(assets / "cache" / d, "val") for d in ("alibaba", "borg")}
    errors = []
    for row in rows:
        job = select(row["domain"], row["model"], int(row["seed"]) if row["seed"] else None)
        net, _ = resolve_model(job, assets=assets)
        view = views[row["domain"]]
        path = backup / paths[row["asset"]]
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]
        predictions = np.load(path, mmap_mode="r", allow_pickle=False)
        assert predictions.shape == (len(view), 6, 2)
        ids = np.array([0, len(view) // 2, len(view) - 1])
        actual = predict(net, view.batch(ids)[0])
        np.testing.assert_allclose(actual, predictions[ids], rtol=1e-4, atol=1e-5)
        errors.append(float(np.max(np.abs(actual - predictions[ids]))))
    print(f"Day 5: {len(rows)} arrays, {3 * len(errors)} windows, max abs error {max(errors)}")


def test_frozen_jobs(archive):
    assets, _, _ = archive
    jobs = [item["job"] for item in read(assets / "study_results/plus/checkpoint_manifest.json")["checkpoints"]
            if item["job"]["model"] in ("lstm", "patchtst", "itransformer")]
    jobs.extend(read(p)["job"] for p in (assets / "B/evaluation/units").glob("bm1_mlr-*/result.json"))
    assert len(jobs) == 20
    for original in jobs:
        requested = select(original["dataset"], original["model"], original["seed"])
        assert requested == {k: v for k, v in original.items() if k != "parents"}
