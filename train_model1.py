"""ClearML entry point. Fit on m1_train only; evaluate frozen models on val."""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data_pipeline import FEATURES, HISTORY, HORIZON, TaskWindowDataset
from model1 import (BASELINES, MODELS, TARGETS, Metrics, baseline, build_model,
                    feature_names, mixed_batches, pooled_stats)
from remote_data import download_verified_dataset, get_cache
from dataset_smoke import DATASET_ID
from repo_smoke import checkout_sha


def parse_datasets(value):
    names = value.split(",")
    if not names or len(set(names)) != len(names) or not set(names) <= {"alibaba", "borg"}:
        raise ValueError("datasets must be alibaba, borg, or alibaba,borg")
    return sorted(names)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="lstm")
    p.add_argument("--mode", choices=TARGETS, default="joint")
    p.add_argument("--train-datasets", default="alibaba")
    p.add_argument("--eval-datasets", default="")
    p.add_argument("--use-max", type=int, choices=(0, 1), default=0)
    p.add_argument("--ma-window", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--smoke", type=int, choices=(0, 1), default=0)
    p.add_argument("--train-cap-per-dataset", type=int, default=0)
    return p.parse_args()


def run(args, task):
    if (args.batch_size <= 0 or args.epochs <= 0 or args.lr <= 0
            or args.train_cap_per_dataset < 0 or not 1 <= args.ma_window <= HISTORY):
        raise ValueError("invalid training arguments")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing silent CPU fallback")
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        print(f"GPU={torch.cuda.get_device_name(0)} CUDA={torch.version.cuda}", flush=True)
    train_names = parse_datasets(args.train_datasets)
    eval_names = parse_datasets(args.eval_datasets) if args.eval_datasets else train_names
    inputs, targets = feature_names(args.mode, bool(args.use_max))
    x_cols = [FEATURES.index(f) for f in inputs]
    y_cols = [FEATURES.index(f) for f in targets]
    target_in_x = [inputs.index(f) for f in targets]
    cap = args.train_cap_per_dataset or None
    if args.smoke:
        cap = min(cap or 8192, 8192)
    source = download_verified_dataset()
    caches = {name: get_cache(name, source) for name in sorted(set(train_names + eval_names))}
    train = [TaskWindowDataset(caches[name], "m1_train", inputs, targets,
                              max_samples=cap, seed=args.seed)
             for name in train_names]
    # All normalization statistics come from m1_train of the TRAINING datasets,
    # including cross-dataset evaluation; never refit on evaluation data.
    mean, scale = pooled_stats([d.manifest for d in train])
    xm, xs, ym, ys = [torch.tensor(a, device=device) for a in
                      (mean[x_cols], scale[x_cols], mean[y_cols], scale[y_cols])]
    neural = args.model not in BASELINES
    net = build_model(args.model, len(inputs), len(targets)).to(device) if neural else None
    opt = torch.optim.Adam(net.parameters(), lr=args.lr) if neural else None
    loss_fn = nn.MSELoss()
    logger = task.get_logger()
    epochs = 1 if args.smoke else args.epochs
    counts = {name: len(d) for name, d in zip(train_names, train)}
    print(f"MODEL1_START model={args.model} mode={args.mode} train={counts} "
          f"inputs={inputs} targets={targets} smoke={args.smoke} torch={torch.__version__}",
          flush=True)
    history = []
    # Fixed epochs for this initial implementation. Do not select a checkpoint
    # based on future validation labels when generating day-4 predictions.
    if neural:
        for epoch in range(epochs):
            net.train()
            total, seen = 0., 0
            for step, (x, y) in enumerate(mixed_batches(train, args.batch_size, args.seed+epoch)):
                x = (torch.from_numpy(x).to(device) - xm) / xs
                y = (torch.from_numpy(y).to(device) - ym) / ys
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(x), y)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(x)
                seen += len(x)
                if step % 100 == 0:
                    print(f"epoch={epoch+1} step={step} samples={seen} mse={total/seen:.8f}", flush=True)
            mse = total/seen
            history.append(mse)
            logger.report_scalar("train", "normalized_mse", iteration=epoch+1, value=mse)
            print(f"EPOCH_DONE epoch={epoch+1} samples={seen} mse={mse:.8f}", flush=True)
        net.eval()
    results = {}
    # Validation is post-fit reporting only, not checkpoint selection.
    for name in eval_names:
        d = TaskWindowDataset(caches[name], "val", inputs, targets)
        indices = (np.sort(np.random.default_rng(args.seed).choice(len(d), 2048, replace=False))
                   if args.smoke and len(d) > 2048 else np.arange(len(d)))
        metrics = Metrics(targets)
        with torch.inference_mode():
            for lo in range(0, len(indices), args.batch_size):
                x, y = d.batch(indices[lo:lo+args.batch_size])
                x = torch.from_numpy(x).to(device)
                p = (net((x-xm)/xs)*ys+ym if neural
                     else baseline(x, args.model, target_in_x, args.ma_window))
                metrics.update(p.clamp(0, 1).cpu().numpy(), y)
        results[name] = {"samples": metrics.n, "metrics": metrics.result()}
        for target, values in results[name]["metrics"].items():
            for metric in ("mae", "rmse"):
                logger.report_scalar(f"{name}/val/{metric}", target, iteration=epochs if neural else 0,
                                     value=values[metric])
            for metric in ("mae", "rmse"):
                for h, value in enumerate(values[f"{metric}_by_horizon"], 1):
                    logger.report_scalar(f"{name}/val/{metric}_by_horizon", target,
                                         iteration=h, value=value)
    config = vars(args).copy()
    report = {"schema": "model1-v1", "commit": checkout_sha(), "dataset_id": DATASET_ID,
              "config": config, "inputs": inputs, "targets": targets,
              "history": HISTORY, "horizon": HORIZON, "train_samples": counts,
              "train_stats": {"features": FEATURES, "mean": mean.tolist(), "scale": scale.tolist()},
              "epochs_completed": epochs if neural else 0, "train_mse": history,
              "parameter_count": sum(p.numel() for p in net.parameters()) if neural else 0,
              "validation": results, "predictions_clipped_to": [0, 1],
              "torch": str(torch.__version__), "cuda": torch.version.cuda}
    print(json.dumps(report, indent=2), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/"model1_metrics.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not task.upload_artifact("model1_metrics", artifact_object=str(path), wait_on_upload=True):
            raise RuntimeError("metrics upload failed")
        if neural:
            path = root/"model1_checkpoint.pt"
            torch.save({"report": report, "state_dict": {k:v.detach().cpu()
                       for k,v in net.state_dict().items()}}, path)
            if not task.upload_artifact("model1_checkpoint", artifact_object=str(path), wait_on_upload=True):
                raise RuntimeError("checkpoint upload failed")
    print(f"MODEL1_{'SMOKE_' if args.smoke else ''}PASS model={args.model} mode={args.mode}", flush=True)


def main():
    from clearml import Task
    task = Task.init(project_name="6D-PVEOverload/Experiments",
                     task_name="model1", task_type=Task.TaskTypes.training,
                     reuse_last_task_id=False, auto_connect_frameworks={"pytorch": False})
    args = parse_args()
    if args.smoke:
        task.add_tags(["smoke", "not-for-final-metrics"])
    else:
        task.add_tags(["model1", "v1.6"])
    run(args, task)
    task.close()


if __name__ == "__main__":
    main()
