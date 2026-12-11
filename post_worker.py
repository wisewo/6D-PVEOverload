"""ClearML entry point for a single post-A DAG node."""
import hashlib
import json
import os
import socket
import tempfile
from pathlib import Path

import numpy as np
import torch

from collect_results import json_bytes, require
from data_pipeline import file_sha256
from data_v2 import PhaseData
from dataset_smoke import DATASET_ID
from hpo import digest
from model2_core import decisions
from model2_pilot import load_arrays
from model_registry import build, load_forecast
from post_artifacts import FILENAMES, download, expected_files, verify_payload
from post_dag import FIRST
from post_forecast import BASELINES, PAIR, day5, local_ids, measure, train_variant, variant_job
from post_policy import predict_one, fit_policy, replay_policy
from post_probe import paired_probe
from post_review import CONFIG_HASH, SOURCE
from repo_smoke import checkout_sha
from router_experiment import features
from train_model1_v2 import upload, verified_environment


def cohort_hash(d):
    return hashlib.sha256(np.asarray(d.last,dtype="<i8").tobytes()).hexdigest()


def forecast_result(model, view, j, device, batch, ds, study, source, server=None, cost=None):
    return dict(study=study,dataset=ds,source=source,server=server,model=j["model"],seed=j.get("seed"),
                history=j["history"],inputs=j["inputs"],targets=j["targets"],days=view.days,
                **measure(model,view,device,batch),
                **(cost or dict(training_seconds=None,training_peak_gpu_bytes=None)))


def run_node(payload, work, get_cache, artifact, parent_result, recovery=None, save=None):
    """get_cache and artifact are lazy so each worker only fetches the inputs it consumes."""
    node,plan = payload["node"],payload["plan"]
    kind,a,dev = node["kind"],node["args"],node["device"]
    batch,ds = plan["inference_batch"],a["dataset"]
    base = dict(history=24,horizon=6,inputs=PAIR,targets=PAIR)
    bound = payload["binding"]
    anchor = bound.get("anchor")
    def weight():
        return artifact(anchor["task_id"],"forecast",anchor["sha256"])
    def parent(key,name):
        ref = payload["parents"][key]
        return artifact(ref["task_id"],name,ref["files"][name])
    def server_id(domain, value):
        if value is None:
            return None
        return local_ids(get_cache(domain),"first" if value==FIRST else [value])[0]
    def standard(data, job):
        view = day5(data,job)
        indexed = np.load(get_cache(ds)/"samples_val.npy",mmap_mode="r",allow_pickle=False)
        require(np.array_equal(view.starts,indexed),"Day 5 index differs")
        return view

    if kind=="catalog":
        return local_ids(get_cache(ds),"all")
    if kind=="baseline":
        data = PhaseData(get_cache(ds))
        stage = a["stage"]
        if stage=="A4":
            view = standard(data,base)
        else:
            c = bound["cohort"]
            view = data.view([3],24,6,PAIR,PAIR,c["val_cap"],c["sample_seed"])
            require(view.audit==c["audit"],"Day 3 cohort differs")
        return [forecast_result(build(dict(base,model=m)),view,dict(base,model=m),dev,batch,ds,stage,ds,
                                cost=dict(training_seconds=0.,training_peak_gpu_bytes=None)) for m in BASELINES]
    if kind=="a4_score":
        j = anchor["job"]
        return forecast_result(load_forecast(weight(),dev),standard(PhaseData(get_cache(ds)),j),j,dev,batch,ds,"A4",ds)
    if kind=="probe":
        return paired_probe(PhaseData(get_cache(ds)),bound,plan["hpo_review"],dev,batch,recovery,save)
    if kind in ("b_fit","b_score"):
        v = a["variant"]
        j = variant_job(anchor["job"],v)
        if j["model"]=="dlinear" and j["params"]["kernel"]>j["history"]:
            j["params"] = dict(j["params"],kernel=2*((j["history"]-1)//2)+1)
        if kind=="b_fit":
            server = server_id(ds,v["server"])
            j.update(stage="B",study=v["study"],source_domains=v["sources"],training_server=server,
                     anchor_sha256=anchor["sha256"])
            data = [PhaseData(get_cache(d),server) for d in v["sources"]]
            _, cost = train_variant(j,data,torch.device(dev),work,recovery,save)
            return cost
        cost = None
        if v["study"]=="global":
            model = load_forecast(weight(),dev)
        else:
            key, = node["deps"]
            model = load_forecast(parent(key,"forecast"),dev)
            cost = parent_result(key)
        target = a["target"]
        server = server_id(target,a["server"])
        common = max(24,*plan["phase_b"]["histories"])
        view = day5(PhaseData(get_cache(target),server),j,common)
        return forecast_result(model,view,j,dev,batch,target,a["study"],"+".join(v["sources"]),server,cost)

    cfg = plan["phase_c"]
    arrays = load_arrays(get_cache(ds))
    if kind=="c_predict":
        m = a["model"]
        paths = {m:weight()} if m not in BASELINES else {}
        d = decisions(*arrays,a["day"]-1)
        p = np.lib.format.open_memmap(work/FILENAMES["predictions"],mode="w+",dtype=np.float32,shape=(len(d.last),6,2))
        profile = predict_one(arrays,d,m,paths,dev,batch,p)
        p.flush()
        del p
        return dict(model=m,day=a["day"],cohort=cohort_hash(d),profile=profile)
    require(kind in ("c_fit","c_replay"),"Unknown policy node")
    day = 4 if kind=="c_fit" else 5
    d = decisions(*arrays,day-1)
    signature = cohort_hash(d)
    experts = cfg["experts"]
    deps = node["deps"][-len(experts):]
    predictions = np.empty((len(experts),len(d.last),6,2),np.float32)
    profile = {}
    for i,(m,key) in enumerate(zip(experts,deps,strict=True)):
        meta = parent_result(key)
        require((meta["model"],meta["day"],meta["cohort"])==(m,day,signature),"Misaligned policy forecast")
        p = np.load(parent(key,"predictions"),mmap_mode="r",allow_pickle=False)
        require(p.shape==predictions[i].shape and p.dtype==np.float32 and np.isfinite(p).all(),
                "Invalid prediction tensor")
        predictions[i] = p
        profile[m] = meta["profile"]
    args = (d,predictions,features(arrays[0],d),d.observed.all(1),profile)
    if day==4:
        return fit_policy(cfg,work,*args,family=a["family"],recovery=recovery,save=save)
    fit = node["deps"][0]
    return dict(dataset=ds,seed=a["seed"],family=a["family"],
                **replay_policy(cfg,parent(fit,"routers"),parent_result(fit),*args,family=a["family"]))


def main(extension=None):
    from clearml import Task
    from remote_data import download_verified_dataset, get_cache
    from functools import lru_cache
    require(not Task.running_locally(),"This entry point requires a ClearML agent")
    task = Task.init(project_name="6D-PVEOverload/Post-A",task_name="post-worker",reuse_last_task_id=False,
                     auto_connect_arg_parser=False,auto_connect_frameworks=False,output_uri=True)
    params = task.get_parameters()
    payload = json.loads(params["Post/payload"])
    verify_payload(payload,checkout_sha())
    from post_run import validate_plan
    if extension is None:
        validate_plan(payload["plan"])
    else:
        extension.validate_plan(payload["plan"])
    identity = digest(payload)
    require(identity==params["Post/identity"],"Task payload changed")
    dev = payload["node"]["device"]
    require(dev=="cpu" or (dev=="cuda" and torch.cuda.is_available()),"CUDA required on this worker")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    packages = verified_environment()

    @lru_cache(maxsize=None)
    def task_by_id(tid):
        return Task.get_task(task_id=tid)
    by_id = {r["task_id"]:r for r in payload["parents"].values()}
    @lru_cache(maxsize=None)
    def verified_source(tid):
        source = task_by_id(tid)
        if tid in by_id:
            ref = by_id[tid]
            meta = json.loads(download(source,"receipt",source.artifacts["receipt"].hash).read_bytes())
            require(meta["task_id"]==tid and meta["identity"]==ref["identity"] and meta["files"]==ref["files"]
                    and meta["dataset_id"]==DATASET_ID,"Parent task provenance mismatch")
        return source
    def artifact(tid,name,sha):
        return download(verified_source(tid),name,sha)
    anchor = payload["binding"].get("anchor")
    if anchor and anchor.get("origin") == "A+3":
        extension.verify_plus_anchor(task_by_id(anchor["task_id"]), anchor)
    elif anchor:
        source = task_by_id(anchor["task_id"])
        s = source.get_parameters()
        require((s["V2/commit"],s["V2/config_hash"],json.loads(s["V2/job"]))==(SOURCE,CONFIG_HASH,anchor["job"])
                and source.artifacts["forecast"].hash==anchor["sha256"],"A4 artifact provenance mismatch")
    @lru_cache(maxsize=None)
    def parent_result(key):
        ref = payload["parents"][key]
        return json.loads(artifact(ref["task_id"],"result",ref["files"]["result"]).read_bytes())

    source = download_verified_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        recovery = None
        for tid in json.loads(params["Post/previous"]):
            old = task_by_id(tid)
            if "resume" in old.artifacts:
                path = download(old,"resume",old.artifacts["resume"].hash)
                snap = torch.load(path,map_location="cpu",weights_only=True)
                require(snap["identity"]==identity,"Recovery identity differs")
                recovery = snap["state"]
                break
        def save(state):
            path = work/FILENAMES["resume"]
            torch.save(dict(identity=identity,state=state),path)
            upload(task,"resume",path)
        caches = lru_cache(maxsize=None)(lambda ds: get_cache(ds,source))
        if extension is None:
            result = run_node(payload,work,caches,artifact,parent_result,recovery,save)
        else:
            result = extension.execute(task, payload,work,caches,artifact,parent_result,recovery,save)
        (work/FILENAMES["result"]).write_bytes(json_bytes(result))
        hashes = {}
        for name in sorted(expected_files(payload["node"]["kind"])):
            path = work/FILENAMES[name]
            hashes[name] = file_sha256(path)
            upload(task,name,path)
        record = dict(task_id=task.id,identity=identity,dataset_id=DATASET_ID,files=hashes,device=dev,
                      gpu=torch.cuda.get_device_name() if dev=="cuda" else None,packages=packages,
                      worker=os.getenv("CLEARML_WORKER_ID") or socket.gethostname())
        path = work/FILENAMES["receipt"]
        path.write_bytes(json_bytes(record))
        upload(task,"receipt",path)
    task.close()


if __name__=="__main__":
    main()
