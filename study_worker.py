"""ClearML entry point for supplementary HPO and subsequent frozen ablations."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from collect_results import require, validate
from data_v2 import PhaseData, phase_views
from dataset_smoke import DATASET_ID
from hpo import digest, load_config, package_pins
from model_registry import build
from post_artifacts import download
from post_forecast import PAIR, Profile, measure
from study_plan import PLAN
from train_model1_v2 import fit


def validate_plan(plan):
    require(plan["protocol"]==PLAN, "Study configuration differs from the frozen protocol")


def verify_plus_anchor(task, ref):
    require(task.data.script.version_num==ref["commit"] and task.data.script.entry_point=="study_worker.py"
            and not task.data.script.diff, "Unexpected A+ checkpoint producer")
    report = json.loads(download(task,"result",task.artifacts["result"].hash).read_bytes())
    require(report["task_id"]==task.id==ref["task_id"] and report["job"]==ref["job"]
            and report["identity"]==ref["identity"] and report["stats"]==ref["stats"]
            and report["forecast_sha256"]==task.artifacts["forecast"].hash==ref["sha256"]
            and report["config_hash"]==ref["config_hash"], "A+ checkpoint reference mismatch")


def validate_result(kind, result, receipt, payload):
    a = payload["node"]["args"]
    if kind in ("plus_search","plus_confirm","plus_refit","plus_smoke"):
        j = a["job"]
        validate(result,j,dict(commit=payload["identity"]["revision"],dataset_id=DATASET_ID,
                 config_hash=payload["identity"]["token"]),receipt["task_id"])
        if kind!="plus_smoke":
            require(result["forecast_sha256"]==receipt["files"]["forecast"],"Checkpoint receipt mismatch")
    elif kind=="plus_baseline":
        require(result["audit"]["days"]==[3] and set(result["scores"])=={"persistence","moving_average"},
                "Incomplete Day 3 baseline")
    elif kind=="bc_local":
        require(result["servers"]==a["servers"] and len(result["rows"])==len(a["servers"]),
                "Incomplete local server batch")
        for server,(local,global_) in zip(a["servers"],result["rows"],strict=True):
            require(local["server"]==global_["server"]==server and local["cohort"]==global_["cohort"]
                    and local["train_count"]>0 and global_["updates"]>0,"Local/global cohort mismatch")
    elif kind=="bc_pool":
        require(result["train_count"]==payload["binding"]["anchor"]["train_count"] and result["trace"],
                "Matched pooled training count differs")
    elif kind.startswith("ax_"):
        require(result["dataset"]==a["dataset"],"A-X dataset mismatch")
        if kind=="ax_predict":
            require(result["count"]>0 and result["days"]==[5] and
                    (result["model"],result["variant"],result["seed"])==(a["model"],a["variant"],a["seed"]),
                    "Unexpected prediction scope")
        if kind=="ax_train":
            require(result["steps"]==a["anchor"]["steps"] and result["audit"]==a["anchor"]["audit"]
                    and result["updates"]>0,"A-X training budget or cohort mismatch")


def execute(task,payload,work,caches,artifact,parent_result,recovery,save):
    a = payload["node"]["args"]
    kind = payload["node"]["kind"]
    dev = torch.device(payload["node"]["device"])
    ds = a["dataset"]
    if kind in ("bc_local","bc_pool"):
        from bc_from_plus import worker
        return worker(payload,work,caches,artifact,recovery,save)
    if kind.startswith(("b_","c_")):
        from post_worker import run_node
        return run_node(payload,work,caches,artifact,parent_result,recovery,save)
    if kind=="plus_baseline":
        data = PhaseData(caches(ds))
        cap = 65536 if a["stage"]=="A+1" else None
        view = data.view([3],24,6,PAIR,PAIR,cap,load_config()["sample_seed"])
        scores = {m:measure(build(dict(model=m,history=24,horizon=6,inputs=PAIR,targets=PAIR)),view,
                            "cpu",2048) for m in ("persistence","moving_average")}
        return dict(dataset=ds,audit=view.audit,scores=scores)
    if kind in ("plus_smoke","plus_search","plus_confirm","plus_refit"):
        from post_forecast import TrainingProfile
        with TrainingProfile(dev,recovery,save) as prof:
            _, report = fit(a["job"],PhaseData(caches(ds)),work,payload["identity"]["revision"],
                            payload["identity"]["token"],task.id,dev,prof.recovery,prof.snapshot)
        report.update(packages=package_pins(),training_seconds=prof.seconds,training_peak_gpu_bytes=prof.peak)
        return report
    from ax_worker import execute_ax
    return execute_ax(payload,work,caches,artifact,parent_result,recovery,save)


if __name__=="__main__":
    import sys
    from post_worker import main
    main(sys.modules[__name__])
