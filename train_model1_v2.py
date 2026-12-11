"""Pinned ClearML worker for Phase A. All forecast selection is confined to Day 3."""
from __future__ import annotations

import json
import math
import os
import random
import socket
import tempfile
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from data_pipeline import file_sha256
from data_v2 import PhaseData, phase_views
from dataset_smoke import DATASET_ID
from hpo import candidates, digest, load_config, package_pins
from model1 import Metrics
from model_registry import DirectTrees, PhysicalForecast, build, load_forecast
from repo_smoke import checkout_sha


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def columns(stats, names, key):
    return np.asarray([stats[key][stats["features"].index(n)] for n in names], dtype=np.float32)


class TensorWindows:
    """Stage approved windows once, on GPU when there is room, otherwise in host RAM."""
    def __init__(self, view, stats, device):
        n, h, f = len(view), view.history, view.horizon
        size = 4 * n * (h * len(view.inputs) + f * len(view.targets))
        storage = device
        if device.type == "cuda" and size > torch.cuda.mem_get_info(device)[0] * 0.40:
            storage = torch.device("cpu")
        self.x = torch.empty((n, h, len(view.inputs)), dtype=torch.float32, device=storage)
        self.y = torch.empty((n, f, len(view.targets)), dtype=torch.float32, device=storage)
        xm, xs = (columns(stats, view.inputs, k) for k in ("mean", "scale"))
        ym, ys = (columns(stats, view.targets, k) for k in ("mean", "scale"))
        for lo in range(0, n, 16384):
            sl = slice(lo, min(n, lo + 16384))
            x, y = view.batch(sl)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite Phase A input or label")
            self.x[sl].copy_(torch.from_numpy((x - xm) / xs))
            self.y[sl].copy_(torch.from_numpy((y - ym) / ys))
        self.device = device

    def batches(self, size, seed=None):
        order = None
        if seed is not None:
            order = torch.from_numpy(np.random.default_rng(seed).permutation(len(self.x))).to(self.x.device)
        for lo in range(0, len(self.x), size):
            ids = slice(lo, lo + size) if order is None else order[lo:lo+size]
            yield self.x[ids].to(self.device), self.y[ids].to(self.device)


def neural_score(net, data, means, scales):
    net.eval()
    sums = torch.zeros(data.y.shape[1:], dtype=torch.float64, device=data.device)
    with torch.inference_mode():
        for x, y in data.batches(2048):
            pred = (net(x) * scales + means).clamp(0, 1)
            sums += (pred - (y * scales + means)).abs().sum(0, dtype=torch.float64)
    score = sums.mean().item() / len(data.x)
    if not math.isfinite(score):
        raise ValueError("Nonfinite Day 3 MAE")
    return score


def train_neural(job, train, val, stats, device, recovery, save, log, factory=build):
    net = factory(job).to(device)
    p = job["params"]
    optim_cls = {"adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop}[p.get("optimizer", "adam")]
    opt = optim_cls(net.parameters(), lr=p["lr"])
    tx = TensorWindows(train, stats, device)
    vx = TensorWindows(val, stats, device) if val is not None else None
    means, scales = (torch.tensor(columns(stats, job["targets"], k), device=device) for k in ("mean", "scale"))
    limit = job["max_steps"] if vx else job["fixed_steps"][0]
    state = recovery or {"step": 0, "best_step": 0, "best_score": None, "trace": []}
    if recovery:
        net.load_state_dict(state["latest"])
        opt.load_state_dict(state["optimizer"])
    while state["step"] < limit:
        if vx and state["step"] - state["best_step"] >= job["patience"]:
            break
        epoch = state["step"] + 1
        seed_all(job["seed"] + epoch)
        net.train()
        loss_total = torch.zeros((), dtype=torch.float64, device=device)
        for x, y in tx.batches(p["batch"], job["seed"] + epoch):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(net(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            loss_total += loss.detach() * len(x)
        mse = loss_total.item() / len(train)
        if not math.isfinite(mse):
            raise ValueError("Nonfinite training loss")
        score = neural_score(net, vx, means, scales) if vx else None
        if vx is None or state["best_score"] is None or score < state["best_score"]:
            state.update(best_step=epoch, best_score=score,
                         best={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        state["trace"].append({"step": epoch, "train_mse": mse, "day3_mae": score})
        state.update(step=epoch, latest=net.state_dict(), optimizer=opt.state_dict())
        save(state)
        log(epoch, mse, score)
    net.load_state_dict(state["best"])
    return net.eval(), [state["best_step"]], state["trace"]


def tree_matrix(view, stats, prefix):
    """Bound resident memory during extraction of millions of direct-forecast samples."""
    n = len(view)
    x = np.memmap(str(prefix) + ".x", mode="w+", dtype="float32", shape=(n, view.history * len(view.inputs)))
    y = np.memmap(str(prefix) + ".y", mode="w+", dtype="float32", shape=(n, view.horizon * len(view.targets)))
    xm, xs = (columns(stats, view.inputs, k) for k in ("mean", "scale"))
    ym, ys = (columns(stats, view.targets, k) for k in ("mean", "scale"))
    for lo in range(0, n, 16384):
        sl = slice(lo, min(n, lo + 16384))
        a, b = view.batch(sl)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite tree training or validation data")
        x[sl], y[sl] = ((a - xm) / xs).reshape(len(a), -1), ((b - ym) / ys).reshape(len(b), -1)
    return x, y


def train_trees(job, train, val, stats, directory, recovery, save, log):
    import lightgbm as lgb

    x, y = tree_matrix(train, stats, directory / "train")
    if val is not None:
        xv, yv = tree_matrix(val, stats, directory / "day3")
    p = job["params"]
    params = dict(objective="regression", metric="None", verbosity=-1, deterministic=True,
                  force_col_wise=True, num_threads=job["tree_threads"], seed=job["seed"],
                  bagging_seed=job["seed"], feature_fraction_seed=job["seed"],
                  data_random_seed=job["seed"], learning_rate=p["lr"], num_leaves=p["leaves"],
                  min_data_in_leaf=p["min_data"], max_bin=p["max_bin"])
    means, scales = (columns(stats, job["targets"], k) for k in ("mean", "scale"))
    state = recovery or {"boosters": [], "best_steps": [], "trace": []}
    # Bin each feature matrix once and swap a single head's labels at each iteration.
    train_set = lgb.Dataset(x, label=np.ascontiguousarray(y[:, 0]), params=params).construct()
    valid_set = (lgb.Dataset(xv, label=np.ascontiguousarray(yv[:, 0]), params=params,
                             reference=train_set).construct() if val is not None else None)
    for j in range(len(state["boosters"]), y.shape[1]):
        train_set.set_label(np.ascontiguousarray(y[:, j]))
        k = j % len(means)
        def physical_mae(pred, dataset):
            error = np.clip(pred * scales[k] + means[k], 0, 1) - (dataset.get_label() * scales[k] + means[k])
            return "day3_mae", np.abs(error).mean(dtype=np.float64), False

        callbacks = []
        limit = job["max_steps"] if val is not None else job["fixed_steps"][j]
        if valid_set is not None:
            valid_set.set_label(np.ascontiguousarray(yv[:, j]))
            callbacks.append(lgb.early_stopping(job["patience"], verbose=False))
        model = lgb.train(params, train_set, num_boost_round=limit, callbacks=callbacks,
                          valid_sets=[valid_set] if valid_set is not None else None,
                          feval=physical_mae if valid_set is not None else None)
        best = model.best_iteration if valid_set is not None else limit
        score = float(model.best_score["valid_0"]["day3_mae"]) if valid_set is not None else None
        if score is not None and not math.isfinite(score):
            raise ValueError("Nonfinite LightGBM validation score")
        state["boosters"].append(model.model_to_string(num_iteration=best))
        state["best_steps"].append(best)
        state["trace"].append(dict(head=j, best_round=best, day3_mae=score))
        save(state)
        log(j+1, None, score)
    net = build(job)
    net.restore(state["boosters"])
    return net, state["best_steps"], state["trace"]


def evaluate(net, view, device):
    metrics = Metrics(view.targets) if view.horizon == 6 else None
    if metrics is None:
        raise ValueError("Phase A metrics require six forecast horizons")
    with torch.inference_mode():
        for lo in range(0, len(view), 8192):
            x, y = view.batch(slice(lo, lo+8192))
            metrics.update(net(torch.from_numpy(x).to(device)).cpu().numpy(), y)
    result = metrics.result()
    return result, float(np.mean([r["mae"] for r in result.values()]))


def fit(job, data, directory, commit, config_hash, task_id, device, restore=None, save=None, log=None):
    seed_all(job["seed"])
    train, val, stats, audit = phase_views(data, job)
    identity = digest(dict(commit=commit, config_hash=config_hash, job=job, audit=audit))
    if restore and restore["identity"] != identity:
        raise ValueError("Recovery identity differs from job, split, or normalization")
    def snapshot(state):
        if save is not None:
            save({"identity": identity, "state": state})

    args = (restore["state"] if restore else None, snapshot, log or (lambda *args: None))
    if job["model"] == "lightgbm":
        net, steps, trace = train_trees(job, train, val, stats, directory, *args)
    else:
        net, steps, trace = train_neural(job, train, val, stats, device, *args)
    checkpoint = dict(schema="phase-a-forecast-v2", job=job, stats=stats, identity=identity,
                      commit=commit, dataset_id=DATASET_ID, best_steps=steps)
    if isinstance(net, DirectTrees):
        checkpoint["boosters"] = [b.model_to_string() for b in net.boosters]
    else:
        checkpoint["state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    path = directory / "forecast.pt"
    torch.save(checkpoint, path)
    restored = load_forecast(path, device)
    physical = PhysicalForecast(net, job, stats).to(device).eval()
    x, _ = train.batch(slice(0, min(8, len(train))))
    with torch.inference_mode():
        tx = torch.from_numpy(x).to(device)
        output = restored(tx)
        torch.testing.assert_close(output, physical(tx))
        if output.shape != (len(x), job["horizon"], len(job["targets"])) or not torch.isfinite(output).all():
            raise ValueError("Failed checkpoint inference")
    metrics, score = evaluate(restored, val, device) if val is not None else (None, None)
    if val is not None:
        selected = (float(np.mean([r["day3_mae"] for r in trace])) if isinstance(net, DirectTrees)
                    else trace[steps[0]-1]["day3_mae"])
        if not math.isclose(score, selected, rel_tol=1e-4, abs_tol=1e-6):
            raise ValueError("Saved checkpoint disagrees with selected validation score")
    import lightgbm, duckdb
    report = dict(schema="phase-a-metrics-v2", task_id=task_id, config_hash=config_hash,
                  commit=commit, dataset_id=DATASET_ID, job=job, audit=audit, stats=stats,
                  best_steps=steps, trace=trace, score=score, metrics=metrics, identity=identity,
                  forecast_sha256=file_sha256(path), replay_shape=list(output.shape),
                  runtime=dict(worker=os.getenv("CLEARML_WORKER_ID") or socket.gethostname(),
                               device=str(device), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                               torch=str(torch.__version__), numpy=np.__version__, duckdb=duckdb.__version__,
                               lightgbm=lightgbm.__version__, cuda=torch.version.cuda))
    return path, report


def upload(task, key, path):
    if not task.upload_artifact(key, artifact_object=str(path), wait_on_upload=True, retries=2):
        raise RuntimeError("Artifact upload failed: " + key)


def verified_environment():
    """Both the fresh install and a restored v1 environment must satisfy every v2 pin."""
    actual = {}
    for package, required in package_pins().items():
        actual[package] = version(package)
        if actual[package] != required:
            raise RuntimeError(f"Dependency mismatch for {package}: {actual[package]} != {required}")
    return actual


def main():
    from clearml import Task
    from remote_data import download_verified_dataset, get_cache
    cfg = load_config()
    task = Task.init(project_name=cfg["project"], task_name="phase-a-worker", reuse_last_task_id=False,
                     auto_connect_arg_parser=False, auto_connect_frameworks=False, output_uri=True)
    params = task.get_parameters()
    job = json.loads(params["V2/job"])
    commit, conf = checkout_sha(), digest(cfg)
    if (commit != params["V2/commit"] or conf != params["V2/config_hash"]
            or candidates(cfg, job["model"])[job["candidate"]] != job["params"]
            or cfg["dataset_id"] != DATASET_ID):
        raise ValueError("Worker checkout, dataset or configuration mismatch")
    device = torch.device("cpu" if job["model"] == "lightgbm" else "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for a neural worker")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    environment = verified_environment()
    print("PHASE_A_START", commit, task.id, job["stage"], job["model"], job["dataset"], flush=True)
    data = PhaseData(get_cache(job["dataset"], download_verified_dataset()))
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        recovery = None
        for source in json.loads(params.get("V2/resume_from", "[]")):
            prior = Task.get_task(task_id=source)
            if "resume" in prior.artifacts:
                recovery = torch.load(prior.artifacts["resume"].get_local_copy(), map_location="cpu", weights_only=True)
                print("RESUME", source, flush=True)
                break
        def save(snapshot):
            path = directory / "resume.pt"
            torch.save(snapshot, path)
            upload(task, "resume", path)

        def log(step, mse, score):
            for name, v in (("train_mse", mse), ("day3_mae", score)):
                if v is not None:
                    task.get_logger().report_scalar("Phase A", name, iteration=step, value=v)
            print("STEP", step, "mse", mse, "day3_mae", score, flush=True)

        forecast, report = fit(job, data, directory, commit, conf, task.id, device, recovery, save, log)
        report["packages"] = environment
        upload(task, "forecast", forecast)
        metrics = directory / "metrics.json"
        metrics.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        upload(task, "metrics", metrics)
    print("PHASE_A_VERIFIED_CHECKPOINT", task.id, report["forecast_sha256"], flush=True)
    task.close()


if __name__ == "__main__":
    main()
