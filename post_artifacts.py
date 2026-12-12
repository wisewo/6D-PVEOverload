"""The controller forwards immutable artifact references. Consumers verify the actual bytes."""
import json
import re
from pathlib import Path

from collect_results import require
from data_pipeline import file_sha256
from dataset_smoke import DATASET_ID
from hpo import digest

FILENAMES = {"result":"result.json","forecast":"forecast.pt","routers":"routers.zip",
             "predictions":"predictions.npy","receipt":"receipt.json","resume":"resume.pt",
             "features":"features.npz","tables":"tables.zip","locals":"locals.zip",
             "server_stats":"server_stats.npz","m2_meta":"m2_meta.json"}


def expected_files(kind):
    bm1 = {
        "bm1_smoke": {"result"},
        "bm1_mlr": {"result", "forecast", "predictions", "server_stats"},
        "bm1_local_mlr": {"result", "locals", "server_stats"},
        "bm1_local_neural": {"result", "locals", "server_stats"},
        "bm1_train_eval": {"result", "forecast", "server_stats"},
        "bm1_cross": {"result", "server_stats"},
        "bm1_m2_export": {"result", "predictions", "m2_meta"},
        "bm1_peak_analysis": {"result", "server_stats"},
    }
    if kind in bm1:
        return bm1[kind]
    extra = {"bc_pool":"forecast","bc_local":"locals","ax_features":"features", "ax_analysis":"tables", "ax_predict":"predictions", "ax_train":"forecast",
             "plus_search":"forecast", "plus_confirm":"forecast", "plus_refit":"forecast", "b_fit":"forecast", "c_fit":"routers", "c_predict":"predictions"}.get(kind)
    return {"result", extra} if extra else {"result"}


def download(task, name, sha):
    artifact = task.artifacts[name]
    require(re.fullmatch("[0-9a-f]{64}", sha) and artifact.hash == sha, "Artifact metadata checksum mismatch")
    path = Path(artifact.get_local_copy(extract_archive=False, raise_on_error=True))
    require(file_sha256(path) == sha, "Artifact file checksum mismatch")
    return path


def receipt(task, payload):
    raw = download(task,"receipt",task.artifacts["receipt"].hash)
    r = json.loads(raw.read_bytes())
    require(r["task_id"] == task.id and r["identity"] == digest(payload)
            and r["device"] == payload["node"]["device"] and r["worker"]
            and r["dataset_id"] == DATASET_ID, "Invalid worker receipt")
    require(set(r["files"]) == expected_files(payload["node"]["kind"]), "Incomplete worker outputs")
    for key,sha in r["files"].items():
        require(re.fullmatch("[0-9a-f]{64}",sha) and task.artifacts[key].hash == sha,
                "Output checksum mismatch")
    return r


def verify_payload(payload, sha):
    identity = payload["identity"]
    require(identity["revision"] == sha and identity["dataset_id"] == DATASET_ID
            and digest(dict(revision=sha,plan=payload["plan"])) == identity["token"],
            "Worker commit, dataset or approved configuration differs")
    node = payload["node"]
    require(payload["key"] == node["kind"]+"-"+digest(node)[:24]
            and set(node["deps"])==set(payload["parents"]), "Worker dependency identity mismatch")
