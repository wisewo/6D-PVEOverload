"""Model 1 stage 2: corrected baselines, frozen transfer, pooled training."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from data_pipeline import FEATURES, HISTORY, HORIZON, TaskWindowDataset
from dataset_smoke import DATASET_ID
from model1 import Metrics, build_model, feature_names
from remote_data import download_verified_dataset, get_cache
from repo_smoke import checkout_sha
from train_model1 import run
from model1_stage2_plan import PROJECT, SOURCE_COMMIT, VAL, jobs, source_ok, result_ok


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    # Match the original argument destinations for ClearML clone compatibility.
    for name, default in next(iter(jobs()))[1].items():
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    p.add_argument("--source-task-id", default="")
    return p.parse_args()


def verify_invocation(args, task_name):
    spec = dict(jobs()).get(task_name)
    if spec is None:
        raise RuntimeError(f"Unknown stage-2 task name: {task_name}")
    wrong = {k: (v, getattr(args,k)) for k,v in spec.items() if getattr(args,k) != v}
    if wrong or not args.source_task_id:
        raise RuntimeError(f"Stage-2 configuration mismatch: {wrong}; source_task_id required")
    return spec


def load_report(task):
    path = task.artifacts["model1_metrics"].get_local_copy()
    if not path:
        raise RuntimeError("Source report download failed")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cross(args, task, source_task, source_report):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for cross evaluation")
    device = torch.device("cuda")
    print(f"CROSS_START source={source_task.id} train={args.train_datasets} eval={args.eval_datasets} GPU={torch.cuda.get_device_name(0)}", flush=True)
    path = source_task.artifacts["model1_checkpoint"].get_local_copy()
    if not path:
        raise RuntimeError("Source checkpoint download failed")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if json.loads(json.dumps(ckpt.get("report"))) != source_report:
        raise RuntimeError("Checkpoint report differs from source metrics artifact")
    inputs, targets = feature_names(args.mode, False)
    stats = source_report["train_stats"]
    x_cols = [FEATURES.index(f) for f in inputs]
    y_cols = [FEATURES.index(f) for f in targets]
    mean = np.asarray(stats["mean"], dtype=np.float32)
    scale = np.asarray(stats["scale"], dtype=np.float32)
    if mean.shape != (4,) or scale.shape != (4,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise RuntimeError("Invalid source normalization")
    xm, xs, ym, ys = [torch.tensor(a, device=device) for a in
                      (mean[x_cols], scale[x_cols], mean[y_cols], scale[y_cols])]
    net = build_model(args.model, len(inputs), len(targets))
    net.load_state_dict(ckpt["state_dict"], strict=True)
    net.to(device).eval()
    count = sum(p.numel() for p in net.parameters())
    if count != source_report["parameter_count"]:
        raise RuntimeError("Checkpoint architecture mismatch")
    source = download_verified_dataset()
    cache = get_cache(args.eval_datasets, source)
    d = TaskWindowDataset(cache, "val", inputs, targets)
    if len(d) != VAL[args.eval_datasets]:
        raise RuntimeError("Unexpected validation count")
    metrics = Metrics(targets)
    with torch.inference_mode():
        for lo in range(0, len(d), args.batch_size):
            x, y = d.batch(np.arange(lo, min(lo+args.batch_size, len(d))))
            x = torch.from_numpy(x).to(device)
            pred = (net((x-xm)/xs)*ys+ym).clamp(0, 1)
            metrics.update(pred.cpu().numpy(), y)
            if lo % (args.batch_size*1000) == 0:
                print(f"CROSS_PROGRESS {lo}/{len(d)}", flush=True)
    results = metrics.result()
    logger = task.get_logger()
    for resource, values in results.items():
        for metric in ("mae", "rmse"):
            logger.report_scalar(f"{args.eval_datasets}/val/{metric}", resource, iteration=0, value=values[metric])
            for h, value in enumerate(values[metric+"_by_horizon"], 1):
                logger.report_scalar(f"{args.eval_datasets}/val/{metric}_by_horizon", resource, iteration=h, value=value)
    report = {"schema": "model1-cross-v1", "commit": checkout_sha(), "dataset_id": DATASET_ID,
              "config": vars(args).copy(), "inputs": list(inputs), "targets": list(targets),
              "history": HISTORY, "horizon": HORIZON,
              "train_samples": source_report["train_samples"], "train_stats": stats,
              "epochs_completed": source_report["epochs_completed"],
              "train_mse": [], "parameter_count": count, "new_training_epochs": 0,
              "source_task_id": source_task.id, "source_commit": SOURCE_COMMIT,
              "checkpoint_sha256": digest,
              "validation": {args.eval_datasets: {"samples": metrics.n, "metrics": results}},
              "predictions_clipped_to": [0,1], "torch": str(torch.__version__), "cuda": torch.version.cuda}
    if not result_ok(report, dict(jobs())[task.name], checkout_sha(), source_task.id):
        raise RuntimeError("Cross report failed experiment contract")
    print(json.dumps(report, indent=2), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"model1_metrics.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not task.upload_artifact("model1_metrics", artifact_object=str(path), wait_on_upload=True):
            raise RuntimeError("Cross metrics upload failed")
    print("MODEL1_CROSS_PASS", flush=True)


def main():
    from clearml import Task
    task = Task.init(project_name=PROJECT, task_name="model1-stage2",
                     task_type=Task.TaskTypes.training, reuse_last_task_id=False,
                     auto_connect_frameworks={"pytorch": False})
    args = parse_args()
    verify_invocation(args, task.name)
    task.add_tags(["model1", "v1.6", "stage2", args.kind])
    source = Task.get_task(task_id=args.source_task_id)
    report = load_report(source)
    dataset = args.train_datasets if args.kind=="cross" else "alibaba"
    if not source_ok(report, args.model, args.mode, dataset):
        raise RuntimeError(f"Source task {source.id} is not a verified stage-1 run")
    if args.kind == "cross":
        cross(args, task, source, report)
    else:
        # Fresh model for pooled experiments: clone task metadata, never weights.
        run(args, task)
    print(f"STAGE2_PASS {task.name}", flush=True)
    task.close()


if __name__ == "__main__":
    main()
