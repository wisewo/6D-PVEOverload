"""Local smoke, dependency isolation, public file integrity and documentation checks."""
import ast
import csv
import hashlib
import importlib
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from forecasting.inference import MANIFESTS, ROOT, predict, read, resolve_model, select
from forecasting.models import MODELS, build


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("dataset", ["alibaba", "borg"])
@pytest.mark.parametrize("model", MODELS)
def test_all_families(dataset, model):
    job = select(dataset, model)
    x = np.linspace(0, 1, 48, dtype=np.float32).reshape(1, 24, 2)
    with torch.inference_mode():
        result = build(job).eval()(torch.from_numpy(x))
    assert result.shape == (1, 6, 2) and torch.isfinite(result).all()
    if model == "persistence":
        net, _ = resolve_model(job)
        np.testing.assert_array_equal(predict(net, x), np.repeat(x[:, -1:, :], 6, axis=1))


def test_invalid_requests():
    with pytest.raises(ValueError):
        select("borg", "mlr", 20261209)
    with pytest.raises(ValueError):
        select("alibaba", "lstm", 0)
    with pytest.raises(ValueError):
        build(dict(select("borg", "mlr"), model="moving_average"))
    with pytest.raises(ValueError):
        predict(build(select("borg", "persistence")), np.zeros((1, 23, 2)))
    with pytest.raises(ValueError):
        resolve_model(select("alibaba", "lstm"))


def test_runtime_imports():
    allowed = sys.stdlib_module_names | {"torch", "numpy", "duckdb"}
    for path in (ROOT / "forecasting").glob("*.py"):
        importlib.import_module("forecasting." + path.stem)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] in allowed for a in node.names)
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] in allowed


def test_publication():
    results = ROOT / "results"
    files = read(MANIFESTS / "experiment_manifest.json")["original_files"]
    mapping = rows(MANIFESTS / "publication.csv")
    assert len(files) == 30 and len(mapping) == 31
    assert set(files) == {r["source"] for r in mapping} - {"experiment_manifest.json"}
    assert sum(r["change"] == "identical" for r in mapping) == 24
    for row in mapping:
        if row["source"] in files:
            assert row["original_sha256"] == files[row["source"]]
        if row["release"]:
            path = ROOT / row["release"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["release_sha256"]
            if row["change"] == "identical":
                assert row["original_sha256"] == row["release_sha256"]
        else:
            assert row["change"] in {"private-server-ids", "external-size"}
            assert not (results / row["source"]).exists()
    for name, count in (("MODEL1_EXPERIMENT_MATRIX", 426), ("model_comparison", 10),
                        ("statistical_comparison", 186)):
        assert len(rows(results / "tables" / (name + ".csv"))) == count
    for path in results.rglob("*.csv"):
        assert all(None not in r and None not in r.values() for r in rows(path)), path.name


def test_indexes():
    external = {r["asset"]: r for r in rows(MANIFESTS / "external.csv")}
    checkpoints = read(MANIFESTS / "checkpoints_index.json")
    handoff = read(MANIFESTS / "m2_exports_index.json")
    assert len(external) == 7596 and len(checkpoints) == 234 and len(handoff) == 22
    assert sum(r["study"] == "baseline_global" for r in checkpoints) == 20
    assert sum(r["kind"] == "local-weights" for r in external.values()) == 2000
    assert sum(r["kind"] == "resume" for r in external.values()) == 1099
    for r in checkpoints + handoff:
        assert external[r["asset"]]["sha256"] == r.get("sha256", r.get("predictions_sha256"))
        assert "task_id" not in r
    for r in handoff:
        assert r["days"] == [4] and r["split"] == "m2_train"
    for r in rows(ROOT / "docs/history/migration.csv"):
        for location in r["destination"].split(" | "):
            if not location.startswith("git:"):
                assert (ROOT / location).is_file()


def test_links_and_figures():
    report = ROOT / "results/MODEL1_FINAL_RESULTS.md"
    docs = [ROOT / "README.md"]
    for folder in ("results", "docs", "experiments"):
        docs.extend((ROOT / folder).rglob("*.md"))
    for path in docs:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            location = (path.parent / target).resolve()
            assert location.is_relative_to(ROOT) and location.exists(), (path, target)
            for part in location.relative_to(ROOT).parts[::-1]:
                assert part in {p.name for p in location.parent.iterdir()}
                location = location.parent
    images = re.findall(r"!\[.*?\]\((.*?)\)", report.read_text(encoding="utf-8"))
    assert len(images) == 8 and set(images) == {
        "figures/" + p.name for p in (report.parent / "figures").glob("*.png")
    }
    for name in images:
        with Image.open(report.parent / name) as image:
            assert image.format == "PNG" and min(image.size) > 300
            image.load()
