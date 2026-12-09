"""Stage 2 experiment contract, no external dependencies."""
from __future__ import annotations

PROJECT = "6D-PVEOverload/Experiments"
QUEUE = "lab-poc"
REPO = "https://github.com/wisewo/6D-PVEOverload.git"
BRANCH = "model1-initial"
SOURCE_COMMIT = "b107089ba19abc9b293c675f6dc5306f685c27e0"
DATASET_ID = "dc52fbf80e964b7da2097d73d233b757"
TRAIN = {"alibaba": 1217303, "borg": 5280033}
VAL = {"alibaba": 440787, "borg": 1773848}
DATASETS = tuple(TRAIN)
NEURAL = ("lstm", "transformer")
BASELINE = ("persistence", "moving_average")
MODES = ("joint", "cpu", "mem")
FEATURES = ["cpu_mean", "cpu_max", "mem_mean", "mem_max"]
TARGETS = {"cpu": ["cpu_mean"], "mem": ["mem_mean"], "joint": ["cpu_mean", "mem_mean"]}


def jobs():
    def job(kind, model, mode, train, evaluate):
        # A name is an independent runtime assertion, not merely a label.
        name = f"m1-s2-v16-{kind}-{model}-{mode}-{train.replace(',', '+')}-to-{evaluate.replace(',', '+')}"
        return name, dict(kind=kind, model=model, mode=mode, train_datasets=train,
                          eval_datasets=evaluate, use_max=0, ma_window=24,
                          batch_size=4096 if kind=="baseline" else 256,
                          epochs=10, lr=0.001, seed=20261209,
                          device="cpu" if kind=="baseline" else "cuda",
                          smoke=0, train_cap_per_dataset=0)
    for m in BASELINE:
        yield job("baseline", m, "joint", "borg", "borg")
    for train, evaluate in (("alibaba", "borg"), ("borg", "alibaba")):
        for m in NEURAL:
            for mode in MODES:
                yield job("cross", m, mode, train, evaluate)
    for m in NEURAL:
        for mode in MODES:
            yield job("pooled", m, mode, "alibaba,borg", "alibaba,borg")


def source_ok(report, model, mode, dataset):
    """Accept only verified stage-1 full training or full baseline reports."""
    if not isinstance(report, dict):
        return False
    c = report.get("config", {})
    return (report.get("schema") == "model1-v1"
            and report.get("commit") == SOURCE_COMMIT
            and report.get("dataset_id") == DATASET_ID
            and report.get("history") == 24 and report.get("horizon") == 6
            and c.get("model") == model and c.get("mode") == mode
            and c.get("train_datasets") == dataset
            and c.get("eval_datasets") in ("", dataset)
            and c.get("smoke") == 0 and c.get("train_cap_per_dataset") == 0
            and c.get("use_max") == 0 and c.get("ma_window") == 24
            and c.get("seed") == 20261209
            and (model in BASELINE or (c.get("batch_size") == 256 and c.get("lr") == 0.001
                                       and c.get("epochs") == 10 and c.get("device") == "cuda"))
            and report.get("epochs_completed") == (10 if model in NEURAL else 0)
            and report.get("train_samples") == {dataset: TRAIN[dataset]}
            and set(report.get("validation", {})) == {dataset}
            and report["validation"][dataset].get("samples") == VAL[dataset]
            and report.get("targets") == TARGETS[mode]
            and report.get("inputs") == TARGETS[mode]
            and report.get("train_stats", {}).get("features") == FEATURES)


def result_ok(report, spec, revision, source_id):
    if not isinstance(report, dict):
        return False
    c = report.get("config", {})
    kind = spec["kind"]
    return (report.get("schema") == ("model1-cross-v1" if kind=="cross" else "model1-v1")
            and report.get("commit") == revision
            and report.get("dataset_id") == DATASET_ID
            and all(c.get(k) == v for k,v in spec.items())
            and c.get("source_task_id") == source_id
            and report.get("history") == 24 and report.get("horizon") == 6
            and report.get("inputs") == TARGETS[spec["mode"]]
            and report.get("targets") == TARGETS[spec["mode"]]
            and report.get("train_samples") == {d: TRAIN[d] for d in spec["train_datasets"].split(",")}
            and report.get("epochs_completed") == (0 if kind=="baseline" else 10)
            and set(report.get("validation", {})) == set(spec["eval_datasets"].split(","))
            and all(report["validation"][d].get("samples") == VAL[d]
                    for d in spec["eval_datasets"].split(","))
            and (kind != "cross" or report.get("source_task_id") == source_id))
