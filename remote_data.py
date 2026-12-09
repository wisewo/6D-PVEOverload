"""ClearML Dataset -> verified, versioned local sample cache -> training smoke test."""
from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path

from dataset_smoke import DATASET_ID, MANIFEST, verify_files
from repo_smoke import checkout_sha


def download_verified_dataset():
    from clearml import Dataset
    dataset = Dataset.get(dataset_id=DATASET_ID, only_completed=True)
    root = dataset.get_local_copy(raise_on_error=True)
    if not root:
        raise RuntimeError("ClearML did not return a dataset directory")
    root = Path(root)
    verify_files(root)
    return root


def cache_root():
    override = os.environ.get("PVE_DATA_CACHE")
    if override:
        return Path(override).expanduser().resolve()
    local = os.environ.get("LOCALAPPDATA")
    home = Path(local) if local else Path.home() / ".cache"
    return home / "6D-PVEOverload" / "data_cache"


def get_cache(dataset, source, *, threads=4, memory="3GB"):
    """Reuse the per-user worker cache only for identical data and loader code.

    The caller supplies a verified dataset root from download_verified_dataset().
    ClearML's downloaded files are never changed.
    """
    import duckdb
    import numpy as np
    from filelock import FileLock
    from data_pipeline import EXPECTED, prepare, source_files, SPLITS

    if dataset not in EXPECTED:
        raise ValueError(f"Unknown dataset: {dataset}")
    source = Path(source) / dataset
    loader = Path(__file__).with_name("data_pipeline.py").read_bytes()
    fingerprint = hashlib.sha256(loader + f"|{np.__version__}|{duckdb.__version__}".encode()).hexdigest()[:20]
    base = cache_root() / DATASET_ID / fingerprint
    base.mkdir(parents=True, exist_ok=True)
    output = base / dataset
    with FileLock(str(base / (dataset + ".lock")), timeout=1800):
        if not output.exists():
            print(f"CACHE_BUILD {dataset} path={output}", flush=True)
            prepare(dataset, source, output, threads=threads, memory=memory, strict=True)
        else:
            print(f"CACHE_REUSE {dataset} path={output}", flush=True)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        expected = EXPECTED[dataset]
        if (manifest["schema"] != "v1.6-cache-1" or manifest["dataset"] != dataset
                or manifest["task_samples_by_day"] != expected["task_days"]
                or manifest["server_usable"] != expected["usable"]
                or [manifest["server_candidates"][s]["target6_history24"] for s in SPLITS] != expected["server_history24"]):
            raise RuntimeError(f"Invalid cache manifest: {output}")
        for key, path in source_files(dataset, source).items():
            size, digest = MANIFEST[f"{dataset}/{path.name}"]
            entry = manifest["source_files"][key]
            if (entry["name"], entry["bytes"], entry["sha256"]) != (path.name, size, digest):
                raise RuntimeError(f"Cache source mismatch: {path.name}")
        required = ["values.npy", "task_index.npy", "window.npy", "segment.npy",
                    "real.npy", "task_keys.json", "server_ids.json",
                    "server_values.npy", "server_usable.npy"]
        required += [f"samples_{s}.npy" for s in SPLITS]
        for name in required:
            if not (output / name).is_file():
                raise RuntimeError(f"Missing cache file: {output / name}")
    return output


def smoke(cache):
    import numpy as np
    from data_pipeline import TaskWindowDataset, ServerWindows, FEATURES, SPLITS, EXPECTED
    from data_pipeline import HISTORY, HORIZON

    d = TaskWindowDataset(cache, "m1_train", FEATURES, ["cpu_mean", "mem_mean"])
    # Probe the beginning, middle and end of the training sample index, not test labels.
    if len(d) < 1:
        raise RuntimeError("Empty Model 1 training split")
    indices = np.linspace(0, len(d)-1, min(64, len(d)), dtype=np.int64)
    x, y = d.batch(indices)
    if x.shape != (len(indices), HISTORY, 4) or y.shape != (len(indices), HORIZON, 2):
        raise RuntimeError("Unexpected multivariate sample shapes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError("Nonfinite training samples")
    uni = TaskWindowDataset(cache, "m1_train", ["cpu_mean"], ["cpu_mean"], normalize=True)
    ux, uy = uni.batch([0])
    if ux.shape != (1, HISTORY, 1) or uy.shape != (1, HORIZON, 1) or not np.isfinite(ux).all() or not np.isfinite(uy).all():
        raise RuntimeError("Invalid univariate sample")
    ds, server_id, _, target_start = d.key(0)
    server = ServerWindows(cache)
    h, mask = server.history(server_id, target_start)
    if h.shape != (HISTORY, 6) or mask.shape != (HISTORY,):
        raise RuntimeError("Unexpected server history shape")
    if int(server.usable.sum()) != EXPECTED[ds]["usable"]:
        raise RuntimeError("Server mask mismatch")
    for split in SPLITS:
        starts = np.load(Path(cache) / f"samples_{split}.npy", mmap_mode="r")
        if len(starts) != d.manifest["task_samples"][split]:
            raise RuntimeError(f"Sample index count mismatch: {split}")
        print(f"{ds} {split}: {len(starts):,} samples", flush=True)
    print(f"DATA_SMOKE_PASS dataset={ds} X={x.shape} Y={y.shape} usable={int(server.usable.sum())}", flush=True)


def main():
    from clearml import Task
    import numpy
    import duckdb
    task = Task.init(project_name="6D-PVEOverload/Experiments",
                     task_name="pipeline-smoke-v1.6",
                     task_type=Task.TaskTypes.testing,
                     reuse_last_task_id=False)
    sha = checkout_sha()
    worker = os.getenv("CLEARML_WORKER_ID") or socket.gethostname()
    print(f"PIPELINE_START dataset={DATASET_ID} worker={worker} commit={sha}", flush=True)
    print(f"numpy={numpy.__version__} duckdb={duckdb.__version__}", flush=True)
    source = download_verified_dataset()
    for dataset in ("alibaba", "borg"):
        smoke(get_cache(dataset, source))
    print(f"PIPELINE_SMOKE_PASS dataset={DATASET_ID} worker={worker} commit={sha}", flush=True)
    task.close()


if __name__ == "__main__":
    main()
