"""Read-only ClearML Dataset download and SHA-256 integrity smoke test."""
import hashlib
import os
import socket
from pathlib import Path
from repo_smoke import checkout_sha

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


def main():
    from clearml import Task, Dataset
    task = Task.init(project_name="6D-PVEOverload/Experiments",
                     task_name="dataset-smoke-v1.6",
                     task_type=Task.TaskTypes.testing,
                     reuse_last_task_id=False)
    sha = checkout_sha()
    worker = os.getenv("CLEARML_WORKER_ID") or socket.gethostname()
    print(f"DATASET_DOWNLOAD_START dataset={DATASET_ID} worker={worker} commit={sha}", flush=True)
    dataset = Dataset.get(dataset_id=DATASET_ID, only_completed=True)
    root = dataset.get_local_copy(raise_on_error=True)
    if not root:
        raise RuntimeError("ClearML did not return a dataset directory")
    total = verify_files(root)
    print(f"DATASET_SMOKE_PASS dataset={DATASET_ID} worker={worker} commit={sha} files={len(MANIFEST)} bytes={total}", flush=True)
    task.close()


if __name__ == "__main__":
    main()
