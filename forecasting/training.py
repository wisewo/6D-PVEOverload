"""Frozen A+3 neural refit, with separate bounded smoke mode."""
import math
import random

import numpy as np
import torch

from .common import digest
from .data import DATASET_ID, phase_views
from .models import PhysicalForecast, build, load_forecast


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


def refit(job, data, directory, device, revision, config_hash):
    seed_all(job["seed"])
    train, val, stats, audit = phase_views(data, job)
    identity = digest(dict(commit=revision, config_hash=config_hash, job=job, audit=audit))

    def noop(*args):
        pass

    net, steps, trace = train_neural(job, train, val, stats, device, None, noop, noop)
    checkpoint = dict(schema="phase-a-forecast-v2", job=job, stats=stats, identity=identity,
                      commit=revision, dataset_id=DATASET_ID, best_steps=steps,
                      state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()})
    path = directory / "forecast.pt"
    with path.open("xb") as stream:
        torch.save(checkpoint, stream)
    restored = load_forecast(path, device)
    physical = PhysicalForecast(net, job, stats).to(device).eval()
    x, _ = train.batch(slice(0, min(8, len(train))))
    with torch.inference_mode():
        tx = torch.from_numpy(x).to(device)
        output = restored(tx)
        torch.testing.assert_close(output, physical(tx))
        if output.shape != (len(x), job["horizon"], len(job["targets"])) or not torch.isfinite(output).all():
            raise ValueError("Failed checkpoint inference")
    return dict(identity=identity, audit=audit, trace=trace, best_steps=steps)
