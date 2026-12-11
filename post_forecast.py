"""Post-A training and evaluation in physical units on explicit source and target cohorts."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from data_pipeline import FEATURES
from data_v2 import PhaseData, WindowView
from model1 import Metrics, pooled_stats
from model_registry import DirectTrees, build, load_forecast
from train_model1_v2 import seed_all, train_neural, train_trees

PAIR = ["cpu_mean", "mem_mean"]
BASELINES = ("persistence", "moving_average")


class JoinedWindows:
    def __init__(self, views):
        self.views = views
        self.ends = np.cumsum([len(v) for v in views])
        first = views[0]
        self.history, self.horizon = first.history, first.horizon
        self.inputs, self.targets = first.inputs, first.targets
        if any((v.history,v.horizon,v.inputs,v.targets) !=
               (self.history,self.horizon,self.inputs,self.targets) for v in views):
            raise ValueError("Incompatible pooled views")

    def __len__(self):
        return int(self.ends[-1])

    def batch(self, sl):
        # TensorWindows and tree_matrix extract disjoint sequential slices before shuffling.
        lo, hi, step = sl.indices(len(self))
        if step != 1 or hi <= lo:
            raise ValueError("Expected a nonempty contiguous extraction")
        pieces = []
        start = 0
        for end, v in zip(self.ends, self.views):
            if lo < end and hi > start:
                pieces.append(v.batch(slice(max(lo-start,0), min(hi,end)-start)))
            start = end
        return tuple(np.concatenate(arrays) for arrays in zip(*pieces))


def day5(data, job, qualified_history=None):
    h, f = job["history"], job["horizon"]
    common = qualified_history or h
    if common < h:
        raise ValueError("Qualification history is too short")
    if not hasattr(data, "day5_origins"):
        data.day5_origins = {}
    if (common,f) not in data.day5_origins:
        origins = data._variable_starts([5], common, f) + common
        if data.server_tasks is not None:
            origins = origins[data.server_tasks[data.task[origins-1]]]
        data.day5_origins[common,f] = origins
    starts = data.day5_origins[common,f] - h
    if not len(starts) and data.server is None:
        raise ValueError("No qualifying Day 5 windows for this scope")
    return WindowView(data, starts, [5], h, f, job["inputs"], job["targets"])


def parameters(net):
    core = getattr(net, "net", net)
    if isinstance(core, DirectTrees):
        leaves = sum(t["num_leaves"] for b in core.boosters for t in b.dump_model()["tree_info"])
        return dict(torch_parameters=None, tree_leaf_values=leaves)
    return dict(torch_parameters=sum(p.numel() for p in core.parameters()), tree_leaf_values=None)


class Profile:
    def __init__(self, device):
        self.device = torch.device(device)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def __enter__(self):
        self.sync()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.sync()
        self.seconds = time.perf_counter()-self.start
        self.peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None


class TrainingProfile(Profile):
    """Accumulate completed work across worker attempts, excluding synchronous checkpoint uploads."""
    def __init__(self, device, recovery, save):
        super().__init__(device)
        self.save = save
        self.prior = recovery or {}
        self.recovery = self.prior.get("training_state")
        self.overhead = 0.

    def snapshot(self, state):
        if self.save is None:
            return
        self.sync()
        now = time.perf_counter()
        seconds = self.prior.get("seconds",0.) + now-self.start-self.overhead
        peak = self.prior.get("peak")
        if self.device.type=="cuda":
            peak = max(peak or 0,torch.cuda.max_memory_allocated(self.device))
        self.save(dict(training_state=state,seconds=seconds,peak=peak))
        self.overhead += time.perf_counter()-now

    def __exit__(self,*args):
        super().__exit__(*args)
        self.seconds += self.prior.get("seconds",0.)-self.overhead
        if self.peak is not None:
            self.peak = max(self.peak,self.prior.get("peak") or 0)


@torch.inference_mode()
def measure(net, view, device, batch_size):
    if len(view) == 0:
        return dict(metrics={},count=0,cohort=hashlib.sha256(b"").hexdigest(),status="no eligible evaluation windows",
                    inference_seconds=0.,inference_us_per_window=None,inference_peak_gpu_bytes=None,
                    device=str(device),batch_size=batch_size,**parameters(net))
    metrics = Metrics(view.targets)
    seconds = 0.
    peak = None
    net.eval()
    for lo in range(0,len(view),batch_size):
        x, y = view.batch(slice(lo,lo+batch_size))
        with Profile(device) as p:
            pred = net(torch.from_numpy(x).to(device)).cpu().numpy()
        seconds += p.seconds
        if p.peak is not None:
            peak = max(peak or 0, p.peak)
        metrics.update(pred, y)
    endpoints = np.asarray(view.starts + view.history, dtype="<i8")
    return dict(metrics=metrics.result(), count=len(view), cohort=hashlib.sha256(endpoints.tobytes()).hexdigest(),
                inference_seconds=seconds, inference_us_per_window=1e6*seconds/len(view),
                inference_peak_gpu_bytes=peak, device=str(device), batch_size=batch_size, **parameters(net))


def local_ids(cache, selection):
    src = PhaseData(cache)
    keys = json.loads((Path(cache)/"task_keys.json").read_bytes())
    eligible = {keys[i][0] for i in np.unique(src.task[src.starts])}
    if selection == "all":
        return sorted(eligible, key=str)
    if selection == "first":
        return sorted(eligible, key=str)[:1]
    if (not isinstance(selection,list) or not selection or len(set(selection)) != len(selection)
            or not set(selection) <= eligible):
        raise ValueError("Unknown or training-ineligible local server")
    return selection


def train_variant(job, domains, device, directory, recovery=None, save=None, caps=None):
    seed_all(job["seed"])
    views = [d.view([1,2,3],job["history"],6,job["inputs"],job["targets"],cap,job["sample_seed"])
             for d,cap in zip(domains,caps or [None]*len(domains),strict=True)]
    summaries = [d.moments([1,2,3]) for d in domains]
    mean, scale = pooled_stats([{"stats": s} for s in summaries])
    stats = dict(days=[1,2,3], rows=sum(s["rows"] for s in summaries), features=list(FEATURES),
                 mean=mean.tolist(), scale=scale.tolist())
    train = JoinedWindows(views)
    tree = job["model"] == "lightgbm"
    with TrainingProfile(device,recovery,save) as profile:
        common = (job, train, None, stats)
        tail = (profile.recovery, profile.snapshot, lambda *args: None)
        if tree:
            model, steps, trace = train_trees(*common, directory, *tail)
        else:
            model, steps, trace = train_neural(*common, device, *tail)
    ck = dict(schema="phase-a-forecast-v2", purpose="post-a-phase-b", job=job, stats=stats,
              sources=[d.name for d in domains], best_steps=steps)
    if tree:
        ck["boosters"] = [b.model_to_string() for b in model.boosters]
    else:
        ck["state_dict"] = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    path = directory/"forecast.pt"
    torch.save(ck,path)
    return load_forecast(path,device), dict(training_seconds=profile.seconds,
                training_peak_gpu_bytes=profile.peak, train_count=len(train), trace=trace, best_steps=steps)


def variants(plan, ds, servers):
    b = plan["phase_b"]
    # One-axis comparisons use the same joint/global 24-step anchor.
    yield dict(study="global", sources=[ds], history=24, inputs=PAIR, targets=PAIR, server=None)
    for targets in b["targets"]:
        if targets != PAIR:
            yield dict(study="univariate", sources=[ds], history=24, inputs=targets, targets=targets, server=None)
    for h in b["histories"]:
        if h != 24:
            yield dict(study="history", sources=[ds], history=h, inputs=PAIR, targets=PAIR, server=None)
    for inputs in b["input_sets"]:
        yield dict(study="input_features", sources=[ds], history=24, inputs=inputs,
                   targets=PAIR, server=None)
    for server in servers:
        yield dict(study="local", sources=[ds], history=24, inputs=PAIR, targets=PAIR, server=server)
    if ds == b["pooled_reference"]:
        yield dict(study="pooled", sources=["alibaba","borg"], history=24, inputs=PAIR, targets=PAIR, server=None)


def variant_job(anchor, variant):
    j = dict(anchor, **{k:variant[k] for k in ("inputs","targets","history")})
    if j["model"] == "lightgbm":
        width = len(anchor["targets"])
        j["fixed_steps"] = [anchor["fixed_steps"][h*width + anchor["targets"].index(t)]
                            for h in range(6) for t in j["targets"]]
    return j
