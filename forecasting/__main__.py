"""Command line for local single-domain Model 1 runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .common import json_bytes, require
from .data import MANIFEST, PhaseData, WindowView, verify_files
from .data_pipeline import EXPECTED, file_sha256, prepare
from .evaluation import evaluate_model_on_view
from .inference import CONFIG, ROOT, day4, predict, read, resolve_model, select
from .m2_interface import export_m2_predictions, verified_split_view
from .models import MODELS
from .ols import fit_mlr_variant
from .training import refit


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("prepare", "Verify all eight Parquet files and create both caches"),
        ("verify", "Verify raw v1.6 data and cache contracts"),
        ("train", "Fit one final model on Days 1–3"),
        ("evaluate", "Score a global model on Day 5"),
        ("predict", "Forecast one or more [24, 2] histories"),
        ("export", "Generate a full Day 4 Model 2 bundle"),
        ("bundle", "Read a verified Day 4 bundle"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--assets", type=Path, default=os.getenv("M1_ASSETS"),
                         help="Root containing dataset/ and cache/ (M1_ASSETS)")
        if name in ("prepare", "verify"):
            sub.add_argument("--dataset-root", type=Path, help="Existing v1.6 folder if separate from the cache")
            continue
        sub.add_argument("--dataset", choices=EXPECTED, default="alibaba")
        sub.add_argument("--model", choices=MODELS[1:] if name == "train" else MODELS,
                         required=name == "train", default="persistence")
        sub.add_argument("--seed", type=int, help="Neural models only, default 20261209")
        if name == "bundle":
            sub.add_argument("--folder", type=Path, help="Directory with predictions.npy and m2_meta.json")
            sub.add_argument("--backup", type=Path, default=os.getenv("M1_BACKUP"))
            continue
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if name != "train":
            sub.add_argument("--checkpoint", type=Path, help="Explicit forecast.pt instead of archived global weights")
        if name in ("train", "export"):
            sub.add_argument("--out", type=Path, required=True, help="New output directory")
        if name in ("train", "evaluate"):
            sub.add_argument("--smoke", action="store_true", help="Only 64 windows, one training pass")
        if name == "predict":
            sub.add_argument("--input", type=Path, help="NumPy array, default first Day 5 history")
            sub.add_argument("--save", type=Path, help="New .npy file instead of printing the array")
    return p


def cache_path(assets, dataset):
    cache = assets / "cache" / dataset
    info = read(cache / "manifest.json")
    require(info["schema"] == "v1.6-cache-1" and info["dataset"] == dataset
            and info["task_samples_by_day"] == EXPECTED[dataset]["task_days"]
            and (info["history"], info["horizon"]) == (24, 6), "Unexpected v1.6 cache")
    expected = {k: v for k, v in MANIFEST.items() if k.startswith(dataset + "/")}
    recorded = {dataset + "/" + r["name"]: (r["bytes"], r["sha256"])
                for r in info["source_files"].values()}
    require(recorded == expected, "Cache and dataset manifest differ")
    return cache


def revision():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def train(args, cache, job, device):
    data = PhaseData(cache)
    if args.smoke:
        job.update(smoke=True, train_cap=64, fixed_steps=[1])
    if job["model"] == "mlr":
        require(device.type == "cpu", "Use CPU for OLS training")
        _, info = fit_mlr_variant(job, [data], args.out, caps=[job.get("train_cap")],
                                  rcond=job["params"]["rcond"])
    else:
        info = refit(job, data, args.out, device, revision(), file_sha256(CONFIG))
    (args.out / "training.json").write_bytes(json_bytes(dict(job=job, training=info)))
    return dict(model=job["model"], smoke=args.smoke, sha256=file_sha256(args.out / "forecast.pt"))


def protect(path, args):
    for root in (args.assets, os.getenv("M1_BACKUP")):
        if root:
            require(not path.resolve().is_relative_to(Path(root).resolve()), "Keep outputs outside assets")


def main(args):
    if args.action != "predict" or args.input is None:
        require(args.assets is not None, "Specify --assets or set M1_ASSETS")
    if args.action in ("prepare", "verify"):
        dataset = args.dataset_root or args.assets / "dataset"
        if args.action == "prepare":
            require(not (args.assets / "cache").exists(), "Use a fresh asset root for preparation")
            require(not (args.assets / "ASSETS.csv").exists(), "Never prepare inside the backup")
            if os.getenv("M1_BACKUP"):
                require(not args.assets.resolve().is_relative_to(Path(os.environ["M1_BACKUP"]).resolve()),
                        "Keep cache outside backup")
        total = verify_files(dataset)
        for domain in EXPECTED:
            if args.action == "prepare":
                prepare(domain, dataset / domain, args.assets / "cache" / domain)
            cache = cache_path(args.assets, domain)
            data = PhaseData(cache)
            data.view([1, 2, 3], 24, 6, ["cpu_mean", "mem_mean"], ["cpu_mean", "mem_mean"], None, 162412)
            for split in ("m2_train", "val", "test"):
                verified_split_view(cache, split)
        return dict(dataset="preprocessed-v1.6", bytes=total, splits=8)

    job = select(args.dataset, args.model, args.seed)
    cache = None if args.action == "predict" and args.input else cache_path(args.assets, args.dataset)
    if args.action == "bundle":
        bundle = day4(cache, job, assets=args.assets, backup=args.backup, folder=args.folder)
        sample = bundle.get([0])
        return dict(count=len(bundle), fields=sorted(sample), shape=sample["forecast_6"].shape)
    if args.action in ("train", "export"):
        protect(args.out, args)
        args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if args.action == "train":
        return train(args, cache, job, device)
    net, lineage = resolve_model(job, device, args.assets, args.checkpoint)
    batch = read(CONFIG)["inference_batch"]
    if args.action == "predict":
        if args.input:
            x = np.load(args.input, allow_pickle=False)
        else:
            x, _ = verified_split_view(cache, "val").batch(slice(0, 1))
        pred = predict(net, x, device)
        if args.save:
            protect(args.save, args)
            with args.save.open("xb") as stream:
                np.save(stream, pred, allow_pickle=False)
            return dict(shape=pred.shape, sha256=file_sha256(args.save))
        return pred.tolist()
    if args.action == "evaluate":
        view = verified_split_view(cache, "val")
        if args.smoke:
            view = WindowView(view.source, view.starts[:64], [5], 24, 6, job["inputs"], job["targets"])
        result, _ = evaluate_model_on_view(net, view, read(cache / "task_keys.json"),
                                           read(cache / "server_ids.json"), device, batch)
        return dict(dataset=args.dataset, model=args.model, seed=job["seed"], smoke=args.smoke,
                    lineage=lineage, metrics=result)
    meta = export_m2_predictions(net, cache, "m2_train", dataset=args.dataset, model_name=args.model,
                                 seed=job["seed"], device=device, batch_size=batch,
                                 work=args.out, lineage=lineage)
    return dict(count=meta["count"], predictions_sha256=meta["predictions_sha256"])


if __name__ == "__main__":
    cli = parser()
    try:
        print(json.dumps(main(cli.parse_args()), indent=2, allow_nan=False))
    except (ValueError, OSError) as error:
        cli.error(str(error))
