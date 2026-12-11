"""Reusable forecast interfaces for post-A studies; calling these never submits work."""
import numpy as np
import torch

from data_pipeline import FEATURES
from model1 import mixed_batches, pooled_stats


def pooled_training(domains, job):
    """Return a deterministic batch stream and source-only row-weighted normalization."""
    views, manifests = [], []
    for domain in domains:
        views.append(domain.view(job["fit_days"], job["history"], job["horizon"], job["inputs"],
                                 job["targets"], job["train_cap"], job["sample_seed"]))
        manifests.append({"stats": domain.moments(job["fit_days"])})
    mean, scale = pooled_stats(manifests)
    stats = dict(features=list(FEATURES), mean=mean.tolist(), scale=scale.tolist(),
                 days=job["fit_days"], rows=sum(m["stats"]["rows"] for m in manifests))
    return mixed_batches(views, job["params"]["batch"], job["seed"]), stats


@torch.inference_mode()
def decision_forecasts(net, values, last_observed_rows, history, inputs, device="cpu", batch_size=2048):
    """Yield physical forecasts aligned with model2_core.decisions(...).last for an expert.

    The decision builder establishes task/segment continuity. Only its last observed row
    and the preceding history are consumed, including when comparing an oracle afterward.
    """
    cols = [FEATURES.index(n) for n in inputs]
    offsets = np.arange(1-history, 1)
    for lo in range(0, len(last_observed_rows), batch_size):
        rows = np.asarray(last_observed_rows[lo:lo+batch_size], dtype=np.int64)
        if rows.min() < history-1 or rows.max() >= len(values):
            raise ValueError("Decision history outside source")
        x = values[(rows[:, None] + offsets)[:, :, None], cols]
        yield net(torch.from_numpy(x).to(device)).cpu().numpy()
