"""ClearML worker entry point for Phase B-M1 DAG nodes.

Reuses verified v1.6 caches, verified A+3 checkpoints, verified A-X Day 5 predictions & features,
and post_worker.py provenance/receipt/resume infrastructure.
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import torch

from ax_analysis import analyze as ax_analyze_strata
from bm1_metrics import (
    evaluate_model_on_view,
    evaluate_prediction_array,
    save_server_stats,
)
from bm1_plan import BM1_PROTOCOL, FINAL_MODELS, NEURAL_MODELS
from collect_results import json_bytes, require
from data_pipeline import FEATURES, file_sha256
from data_v2 import PhaseData, WindowView
from m2_interface import export_m2_predictions, verified_split_view
from mlr_model import fit_mlr_variant
from model_registry import build, load_forecast
from post_forecast import PAIR, day5, train_variant
from study_worker import verify_plus_anchor


def validate_plan(plan: dict):
    require(plan.get("protocol") == BM1_PROTOCOL, "Phase B-M1 plan protocol mismatch")


def _load_keys_servers(cache: Path):
    keys = json.loads((Path(cache) / "task_keys.json").read_text(encoding="utf-8"))
    server_ids = json.loads((Path(cache) / "server_ids.json").read_text(encoding="utf-8"))
    return keys, server_ids


def _server_train_counts(data: PhaseData, keys, server_ids, history: int = 24) -> dict:
    v = data.view([1, 2, 3], history, 6, PAIR, PAIR, None, BM1_PROTOCOL["sample_seed"])
    t2s = np.asarray([k[0] for k in keys])
    u, c = np.unique(t2s[data.task[v.starts]], return_counts=True)
    counts = {str(s): 0 for s in server_ids}
    for s, n in zip(u, c):
        counts[str(s)] = int(n)
    return counts


def _verified_day5_view(cache: Path, data: PhaseData, job: dict, common_history: int = 24):
    view = day5(data, job, common_history)
    if common_history == 24 and job["history"] == 24 and data.server is None:
        indexed = np.load(Path(cache) / "samples_val.npy", mmap_mode="r", allow_pickle=False)
        require(np.array_equal(view.starts, indexed), "Day 5 h=24 index differs from v1.6 samples_val.npy")
    return view


def _subset_h48_in_h24(cache: Path) -> tuple:
    """Return (view_h24_on_h48, indices_into_samples_val) proving strict endpoint alignment."""
    data = PhaseData(cache)
    s_val = np.load(Path(cache) / "samples_val.npy", mmap_mode="r", allow_pickle=False)
    orig_24 = s_val + 24
    v48 = day5(data, dict(history=24, horizon=6, inputs=PAIR, targets=PAIR), 48)
    orig_48 = v48.starts + 24
    idx = np.searchsorted(orig_24, orig_48)
    require(len(idx) == len(orig_48) and np.all(idx < len(orig_24)) and np.array_equal(orig_24[idx], orig_48),
            "Common h=48 Day 5 origins are not a strict subset of samples_val.npy")
    return v48, idx.astype(np.int64)


def _budget_caps(budget: str, caches, sources, history: int = 24):
    if budget == "full":
        return [None] * len(sources)
    if budget == "median_server":
        ds = sources[0]
        cache = caches(ds)
        keys, sids = _load_keys_servers(cache)
        counts = list(_server_train_counts(PhaseData(cache), keys, sids, history).values())
        return [int(round(float(np.median(counts))))]
    # Pooled budgets strictly derived from Day 1-3 training views
    sizes = [len(PhaseData(caches(ds)).view([1, 2, 3], history, 6, PAIR, PAIR, None, BM1_PROTOCOL["sample_seed"]))
             for ds in sources]
    if budget == "balanced_min":
        m = min(sizes)
        return [m, m]
    if budget == "matched_alibaba":
        n_ali = sizes[sources.index("alibaba")]
        return [n_ali // 2, n_ali - n_ali // 2]
    if budget == "matched_borg":
        n_ali = sizes[sources.index("alibaba")]
        n_borg = sizes[sources.index("borg")]
        require(n_borg >= n_ali, "Expected Borg training count >= Alibaba")
        return [n_ali, n_borg - n_ali]
    raise ValueError(f"Unknown sample_budget: {budget}")


def _make_job(a: dict, anchor=None) -> dict:
    if a["model"] == "mlr":
        return dict(
            model="mlr",
            stage="B-M1",
            dataset=a["dataset"],
            study=a.get("study", ""),
            seed=None,
            history=a["history"],
            horizon=a["horizon"],
            inputs=list(a["inputs"]),
            targets=list(a["targets"]),
            params=dict(rcond=BM1_PROTOCOL["ols_rcond"]),
            sample_seed=BM1_PROTOCOL["sample_seed"],
            fit_days=[1, 2, 3],
            val_days=[],
            fixed_steps=[1],
        )
    require(anchor is not None, "Neural job requires verified A+3 anchor")
    j = dict(anchor["job"])
    j.update(
        stage="B-M1",
        study=a.get("study", ""),
        history=a["history"],
        horizon=a["horizon"],
        inputs=list(a["inputs"]),
        targets=list(a["targets"]),
        fixed_steps=list(anchor["steps"]),
        fit_days=[1, 2, 3],
        val_days=[],
        train_cap=None,
        val_cap=None,
    )
    return j


def validate_result(kind: str, result: dict, receipt: dict, payload: dict):
    a = payload["node"]["args"]
    require(result.get("dataset") == a["dataset"], "B-M1 result dataset mismatch")
    if kind == "bm1_smoke":
        require(result.get("ok") is True and result.get("eval_count", 0) > 0, "Invalid B-M1 smoke result")
    elif kind == "bm1_mlr":
        require(result["model"] == "mlr" and result["seed"] is None and result["day5_h24"]["count"] > 0
                and result["day5_h48_common"]["count"] > 0 and result["ols_rank"] > 0,
                "Incomplete B0 OLS MLR result")
    elif kind == "bm1_local_mlr":
        require(len(result["per_server"]) == len(a["servers"]) and result["global_matched_median"]["count"] > 0,
                "Incomplete B1 Local MLR result")
    elif kind == "bm1_local_neural":
        require(result["servers"] == a["servers"] and len(result["per_server"]) == len(a["servers"]),
                "Incomplete B1 Local neural batch")
    elif kind == "bm1_train_eval":
        require(set(result["evaluations"]) == set(a["eval_targets"])
                and all(ev["count"] > 0 for ev in result["evaluations"].values()),
                "Incomplete B-M1 train+eval result")
    elif kind == "bm1_cross":
        require(result["source_domain"] == a["source_domain"] and result["target_domain"] == a["target_domain"]
                and result["evaluation"]["count"] > 0, "Incomplete cross-domain result")
    elif kind == "bm1_m2_export":
        require(result["split"] == a["split"] and result["count"] > 0 and result["model_name"] == a["model"],
                "Incomplete Model 2 export result")
    elif kind == "bm1_peak_analysis":
        require(len(result["models_h24"]) == 11 and len(result["models_h48_common"]) == 11
                and "mlr_strata" in result, "Incomplete B5 peak/strata result")
    else:
        raise ValueError(f"Unknown B-M1 kind: {kind}")


def execute(task, payload, work: Path, caches, artifact, parent_result, recovery, save):
    node = payload["node"]
    kind, a = node["kind"], node["args"]
    dev = torch.device(node["device"])
    batch = int(payload["plan"]["protocol"]["inference_batch"])
    ds = a["dataset"]
    anchor = payload["binding"].get("anchor")

    def parent_file(dep_key: str, name: str) -> Path:
        ref = payload["parents"][dep_key]
        return artifact(ref["task_id"], name, ref["files"][name])

    # 1. Preflight smoke (1 CPU OLS MLR + 1 GPU LSTM)
    if kind == "bm1_smoke":
        cache = caches(ds)
        data = PhaseData(cache)
        keys, sids = _load_keys_servers(cache)
        if a["model"] == "mlr":
            j = _make_job(dict(a, history=24, horizon=6, inputs=PAIR, targets=PAIR))
            net, cost = fit_mlr_variant(j, [data], work, caps=[a["train_cap"]])
        else:
            j = _make_job(dict(a, history=24, horizon=6, inputs=PAIR, targets=PAIR), anchor)
            j["fixed_steps"] = [1]
            net, cost = train_variant(j, [data], dev, work, recovery, save, caps=[a["train_cap"]])
        v = _verified_day5_view(cache, data, j, 24)
        sub_v = WindowView(data, v.starts[:a["eval_cap"]], [5], 24, 6, PAIR, PAIR)
        ev, _ = evaluate_model_on_view(net, sub_v, keys, sids, dev, batch)
        return dict(dataset=ds, model=a["model"], ok=True, train_count=cost["train_count"],
                    eval_count=ev["count"], micro_mae=ev["micro_mae"])

    # 2. B0 Global OLS MLR (+ Day 5 h=24 predictions.npy + h=48 common slice stats)
    if kind == "bm1_mlr":
        cache = caches(ds)
        data = PhaseData(cache)
        keys, sids = _load_keys_servers(cache)
        j = _make_job(a)
        net, cost = fit_mlr_variant(j, [data], work)
        v24 = _verified_day5_view(cache, data, j, 24)
        pred_path = work / "predictions.npy"
        ev24, st24 = evaluate_model_on_view(net, v24, keys, sids, "cpu", batch, save_predictions_path=pred_path)
        v48, idx48 = _subset_h48_in_h24(cache)
        ev48, st48 = evaluate_prediction_array(pred_path, v48, keys, sids, subset_indices=idx48)
        save_server_stats(work / "server_stats.npz", {"day5_h24": st24, "day5_h48_common": st48})
        return dict(dataset=ds, model="mlr", seed=None, job=j, **cost, day5_h24=ev24, day5_h48_common=ev48)

    # 3. B1 Local MLR (all 100 local + 100 exact matched global + median matched global)
    if kind == "bm1_local_mlr":
        cache = caches(ds)
        data_full = PhaseData(cache)
        keys, sids = _load_keys_servers(cache)
        srv_counts = _server_train_counts(data_full, keys, sids, 24)
        j = _make_job(a)

        # Global predictions from B0 parent
        b0_key, = node["deps"]
        global_pred_path = parent_file(b0_key, "predictions")
        global_preds = np.load(global_pred_path, mmap_mode="r", allow_pickle=False)
        v_full_d5 = _verified_day5_view(cache, data_full, j, 24)
        t2s = np.asarray([k[0] for k in keys])
        d5_srv_names = t2s[data_full.task[v_full_d5.starts]]

        # Median-budget sample-size-controlled Global MLR
        med_cap = int(round(float(np.median([srv_counts[s] for s in a["servers"]]))))
        med_dir = work / "med"
        med_dir.mkdir()
        med_net, med_cost = fit_mlr_variant(dict(j, study="global_matched_median"), [data_full], med_dir, caps=[med_cap])
        med_ev, med_st = evaluate_model_on_view(med_net, v_full_d5, keys, sids, "cpu", batch)

        # Accumulate combined per-server stats across all 100 servers for local & exact-matched global
        def empty_block(cohort):
            n_s = len(sids)
            return dict(
                server_ids=np.asarray(sids),
                targets=np.asarray(PAIR),
                cohort=np.asarray([cohort]),
                counts=np.zeros(n_s, dtype=np.int64),
                abs_hc=np.zeros((n_s, 6, 2), dtype=np.float64),
                sq_hc=np.zeros((n_s, 6, 2), dtype=np.float64),
                peak_abs=np.zeros((n_s, 2), dtype=np.float64),
                peak_sq=np.zeros((n_s, 2), dtype=np.float64),
                peak_under_cnt=np.zeros((n_s, 2), dtype=np.int64),
                peak_under_sum=np.zeros((n_s, 2), dtype=np.float64),
                peak_over_sum=np.zeros((n_s, 2), dtype=np.float64),
            )

        def merge_block(dst, src):
            for field in ("counts", "abs_hc", "sq_hc", "peak_abs", "peak_sq",
                          "peak_under_cnt", "peak_under_sum", "peak_over_sum"):
                dst[field] += src[field]

        cohort_all = med_ev["cohort"]
        local_block = empty_block(cohort_all)
        exact_block = empty_block(cohort_all)
        global_block = empty_block(cohort_all)

        per_server = []
        local_models_bytes = []
        tmp_srv = work / "srv"
        tmp_srv.mkdir()
        for idx_s, srv in enumerate(a["servers"]):
            d_srv = PhaseData(cache, srv)
            v_srv_d5 = day5(d_srv, j, 24)
            loc_net, loc_cost = fit_mlr_variant(dict(j, training_server=srv), [d_srv], tmp_srv)
            loc_bytes = (tmp_srv / "forecast.pt").read_bytes()
            local_models_bytes.append((srv, loc_bytes))
            loc_ev, loc_st = evaluate_model_on_view(loc_net, v_srv_d5, keys, sids, "cpu", batch)
            merge_block(local_block, loc_st)

            # Exact per-server sample-size-matched Global MLR
            gm_net, gm_cost = fit_mlr_variant(
                dict(j, study="global_matched_exact", matched_server=srv), [data_full], tmp_srv,
                caps=[loc_cost["train_count"]],
            )
            gm_ev, gm_st = evaluate_model_on_view(gm_net, v_srv_d5, keys, sids, "cpu", batch)
            merge_block(exact_block, gm_st)

            # Global full sliced on exact same server windows
            srv_mask_idx = np.flatnonzero(d5_srv_names == srv).astype(np.int64)
            require(np.array_equal(v_full_d5.starts[srv_mask_idx], v_srv_d5.starts),
                    f"Server Day 5 cohort misalignment for {srv}")
            gl_ev, gl_st = evaluate_prediction_array(global_pred_path, v_srv_d5, keys, sids, subset_indices=srv_mask_idx)
            merge_block(global_block, gl_st)

            per_server.append(dict(
                server=srv,
                train_count=loc_cost["train_count"],
                eval_count=loc_ev["count"],
                cohort=loc_ev["cohort"],
                local_mae=loc_ev["micro_mae"],
                local_rmse=loc_ev["micro_rmse"],
                local_cpu_mae=loc_ev["metrics"]["cpu_mean"]["mae"],
                local_mem_mae=loc_ev["metrics"]["mem_mean"]["mae"],
                local_train_seconds=loc_cost["training_seconds"],
                local_inference_seconds=loc_ev["inference_seconds"],
                local_checkpoint_bytes=len(loc_bytes),
                local_parameters=loc_cost["torch_parameters"],
                global_mae=gl_ev["micro_mae"],
                global_rmse=gl_ev["micro_rmse"],
                global_matched_exact_mae=gm_ev["micro_mae"],
                global_matched_exact_rmse=gm_ev["micro_rmse"],
                global_matched_exact_train_seconds=gm_cost["training_seconds"],
            ))

        with zipfile.ZipFile(work / "locals.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for i, (srv, raw) in enumerate(local_models_bytes):
                z.writestr(f"server-{i}-{srv}.pt", raw)
            z.writestr("servers.json", json_bytes(a["servers"]))
        save_server_stats(work / "server_stats.npz", {
            "local": local_block,
            "global_matched_exact": exact_block,
            "global_matched_median": med_st,
            "global_full": global_block,
        })
        return dict(
            dataset=ds, model="mlr", seed=None,
            median_server_cap=med_cap,
            global_matched_median={**med_cost, **med_ev},
            per_server=per_server,
        )

    # 4. B1 Local Neural (20-server batch with per-server checkpoint recovery in resume.pt!)
    if kind == "bm1_local_neural":
        cache = caches(ds)
        data_full = PhaseData(cache)
        keys, sids = _load_keys_servers(cache)
        j = _make_job(a, anchor)
        mode = a.get("mode", "local")

        state = recovery or dict(completed=[], models=[], stats_blocks=[], current=None)
        tmp_srv = work / "srv"
        tmp_srv.mkdir()
        for srv in a["servers"][len(state["completed"]):]:
            d_srv = PhaseData(cache, srv)
            v_srv_d5 = day5(d_srv, j, 24)
            def snapshot(cur):
                save(dict(state, current=cur))
            if mode == "local":
                net, cost = train_variant(dict(j, training_server=srv), [d_srv], dev, tmp_srv, state["current"], snapshot)
            else:
                # Exact per-server N_s sample-size-matched Global
                n_s = len(d_srv.view([1, 2, 3], 24, 6, PAIR, PAIR, None, j["sample_seed"]))
                net, cost = train_variant(
                    dict(j, matched_server=srv, study="global_matched_exact"), [data_full], dev, tmp_srv,
                    state["current"], snapshot, caps=[n_s],
                )
            ckpt_bytes = (tmp_srv / "forecast.pt").read_bytes()
            ev, st = evaluate_model_on_view(net, v_srv_d5, keys, sids, dev, batch)
            rec = dict(
                server=srv,
                mode=mode,
                train_count=cost["train_count"],
                eval_count=ev["count"],
                cohort=ev["cohort"],
                micro_mae=ev["micro_mae"],
                micro_rmse=ev["micro_rmse"],
                workload_macro_mae=ev["workload_macro_mae"],
                workload_macro_rmse=ev["workload_macro_rmse"],
                cpu_mae=ev["metrics"]["cpu_mean"]["mae"],
                cpu_rmse=ev["metrics"]["cpu_mean"]["rmse"],
                mem_mae=ev["metrics"]["mem_mean"]["mae"],
                mem_rmse=ev["metrics"]["mem_mean"]["rmse"],
                training_seconds=cost["training_seconds"],
                training_peak_gpu_bytes=cost["training_peak_gpu_bytes"],
                inference_seconds=ev["inference_seconds"],
                inference_peak_gpu_bytes=ev["inference_peak_gpu_bytes"],
                checkpoint_bytes=len(ckpt_bytes),
                torch_parameters=ev["torch_parameters"],
                peak=ev["peak"],
            )
            state["completed"].append(rec)
            state["models"].append(ckpt_bytes)
            # Store compact per-server row (only this server's index) inside state for resume safety
            s_idx = sids.index(srv)
            state["stats_blocks"].append(dict(
                s_idx=s_idx,
                counts=int(st["counts"][s_idx]),
                abs_hc=st["abs_hc"][s_idx].tolist(),
                sq_hc=st["sq_hc"][s_idx].tolist(),
                peak_abs=st["peak_abs"][s_idx].tolist(),
                peak_sq=st["peak_sq"][s_idx].tolist(),
                peak_under_cnt=st["peak_under_cnt"][s_idx].tolist(),
                peak_under_sum=st["peak_under_sum"][s_idx].tolist(),
                peak_over_sum=st["peak_over_sum"][s_idx].tolist(),
            ))
            state["current"] = None
            save(state)

        with zipfile.ZipFile(work / "locals.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for i, (srv, raw) in enumerate(zip(a["servers"], state["models"], strict=True)):
                z.writestr(f"server-{i}-{srv}.pt", raw)
            z.writestr("servers.json", json_bytes(a["servers"]))

        # Assemble partial 100-server block (disjoint across batches)
        n_s = len(sids)
        v_full_d5 = _verified_day5_view(cache, data_full, j, 24)
        from bm1_metrics import cohort_digest
        cohort_full = cohort_digest(v_full_d5.starts, 24)
        block = dict(
            server_ids=np.asarray(sids),
            targets=np.asarray(PAIR),
            cohort=np.asarray([cohort_full]),
            counts=np.zeros(n_s, dtype=np.int64),
            abs_hc=np.zeros((n_s, 6, 2), dtype=np.float64),
            sq_hc=np.zeros((n_s, 6, 2), dtype=np.float64),
            peak_abs=np.zeros((n_s, 2), dtype=np.float64),
            peak_sq=np.zeros((n_s, 2), dtype=np.float64),
            peak_under_cnt=np.zeros((n_s, 2), dtype=np.int64),
            peak_under_sum=np.zeros((n_s, 2), dtype=np.float64),
            peak_over_sum=np.zeros((n_s, 2), dtype=np.float64),
        )
        for sb in state["stats_blocks"]:
            i = sb["s_idx"]
            block["counts"][i] = sb["counts"]
            block["abs_hc"][i] = sb["abs_hc"]
            block["sq_hc"][i] = sb["sq_hc"]
            block["peak_abs"][i] = sb["peak_abs"]
            block["peak_sq"][i] = sb["peak_sq"]
            block["peak_under_cnt"][i] = sb["peak_under_cnt"]
            block["peak_under_sum"][i] = sb["peak_under_sum"]
            block["peak_over_sum"][i] = sb["peak_over_sum"]
        save_server_stats(work / "server_stats.npz", {mode: block})
        return dict(
            dataset=ds, model=a["model"], seed=a["seed"], mode=mode,
            batch_index=a["batch_index"], servers=a["servers"], per_server=state["completed"],
        )

    # 5. Unified Train + Eval (B1 global_matched_median, B2 U/M, B3 Pooled, B4 History & Features)
    if kind == "bm1_train_eval":
        sources = list(a["sources"])
        eval_targets = list(a["eval_targets"])
        common_h = int(a.get("eval_common_history", 24))
        j = _make_job(a, anchor)
        caps = _budget_caps(a["sample_budget"], caches, sources, j["history"])
        domains = [PhaseData(caches(s)) for s in sources]
        if a["model"] == "mlr":
            net, cost = fit_mlr_variant(j, domains, work, caps=caps)
        else:
            net, cost = train_variant(j, domains, dev, work, recovery, save, caps=caps)
            cost["checkpoint_bytes"] = (work / "forecast.pt").stat().st_size
            cost["checkpoint_sha256"] = file_sha256(work / "forecast.pt")

        evals = {}
        stats_pack = {}
        for tgt_ds in eval_targets:
            t_cache = caches(tgt_ds)
            t_data = PhaseData(t_cache)
            keys, sids = _load_keys_servers(t_cache)
            v = _verified_day5_view(t_cache, t_data, j, common_h)
            ev, st = evaluate_model_on_view(net, v, keys, sids, dev, batch)
            evals[tgt_ds] = ev
            stats_pack[tgt_ds] = st
        save_server_stats(work / "server_stats.npz", stats_pack)
        return dict(
            phase=a["phase"], rq=a["rq"], study=a["study"],
            dataset=ds, model=a["model"], seed=a["seed"],
            sources=sources, sample_budget=a["sample_budget"], caps=caps,
            history=j["history"], inputs=j["inputs"], targets=j["targets"],
            eval_common_history=common_h,
            training=cost, evaluations=evals,
        )

    # 6. B3 Cross-domain (strictly uses source checkpoint & source stats — zero target refit/renorm!)
    if kind == "bm1_cross":
        src_ds, tgt_ds = a["source_domain"], a["target_domain"]
        if a["model"] == "mlr":
            dep_key, = node["deps"]
            ckpt_path = parent_file(dep_key, "forecast")
        else:
            ckpt_path = artifact(anchor["task_id"], "forecast", anchor["sha256"])
        net = load_forecast(ckpt_path, dev)
        t_cache = caches(tgt_ds)
        t_data = PhaseData(t_cache)
        keys, sids = _load_keys_servers(t_cache)
        j = dict(history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR))
        v = _verified_day5_view(t_cache, t_data, j, 24)
        ev, st = evaluate_model_on_view(net, v, keys, sids, dev, batch)
        save_server_stats(work / "server_stats.npz", {tgt_ds: st})
        return dict(
            dataset=ds, source_domain=src_ds, target_domain=tgt_ds,
            model=a["model"], seed=a["seed"],
            checkpoint_sha256=file_sha256(ckpt_path),
            checkpoint_bytes=ckpt_path.stat().st_size,
            evaluation=ev,
        )

    # 7. B5 Model 2 Interface Export (Day 4 m2_train — strictly unseen by Model 1!)
    if kind == "bm1_m2_export":
        cache = caches(ds)
        if a["model"] == "persistence":
            net = build(dict(model="persistence", history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR)))
            lineage = dict(origin="deterministic-baseline", checkpoint_sha256=None)
        elif a["model"] == "mlr":
            dep_key, = node["deps"]
            ckpt_path = parent_file(dep_key, "forecast")
            net = load_forecast(ckpt_path, "cpu")
            lineage = dict(origin="B0-OLS-MLR", parent_task_id=payload["parents"][dep_key]["task_id"],
                           checkpoint_sha256=file_sha256(ckpt_path))
        else:
            ckpt_path = artifact(anchor["task_id"], "forecast", anchor["sha256"])
            net = load_forecast(ckpt_path, dev)
            lineage = dict(origin=anchor["origin"], source_task_id=anchor["task_id"],
                           source_commit=anchor["commit"], checkpoint_sha256=anchor["sha256"])
        lineage["bm1_revision"] = payload["identity"]["revision"]
        lineage["bm1_token"] = payload["identity"]["token"]
        return export_m2_predictions(
            net, cache, a["split"],
            dataset=ds, model_name=a["model"], seed=a["seed"],
            device=dev, batch_size=batch, work=work, lineage=lineage,
        )

    # 8. B5 Day 5 Peak 30-min Analysis + B0/B1-Global/B4-h24-Common Server Stats + MLR RQ7 Strata
    if kind == "bm1_peak_analysis":
        cache = caches(ds)
        data = PhaseData(cache)
        keys, sids = _load_keys_servers(cache)
        v24 = _verified_day5_view(cache, data, dict(history=24, horizon=6, inputs=PAIR, targets=PAIR), 24)
        v48, idx48 = _subset_h48_in_h24(cache)

        b0_key, = node["deps"]
        mlr_pred_path = parent_file(b0_key, "predictions")

        pred_paths = {("mlr", None): mlr_pred_path}
        for label, ref in a["ax_predictions"].items():
            m_name, s_str = label.split("|")
            seed_val = None if s_str == "" else int(s_str)
            pred_paths[m_name, seed_val] = artifact(ref["task_id"], "predictions", ref["predictions_sha256"])

        models_h24 = {}
        models_h48 = {}
        stats_pack = {}
        for (m_name, seed_val), p_path in sorted(pred_paths.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
            tag = f"{m_name}_{'det' if seed_val is None else seed_val}"
            ev24, st24 = evaluate_prediction_array(p_path, v24, keys, sids)
            ev48, st48 = evaluate_prediction_array(p_path, v48, keys, sids, subset_indices=idx48)
            models_h24[tag] = dict(model=m_name, seed=seed_val, **ev24)
            models_h48[tag] = dict(model=m_name, seed=seed_val, **ev48)
            stats_pack[f"h24__{tag}"] = st24
            stats_pack[f"h48__{tag}"] = st48

        # Compute MLR Day 5 workload strata using verified A-X Day 1-3 features.npz (for RQ7 completeness!)
        feat_ref = a["ax_features"]
        feat_path = artifact(feat_ref["task_id"], "features", feat_ref["features_sha256"])
        mlr_arr = np.load(mlr_pred_path, mmap_mode="r", allow_pickle=False)
        truth = np.empty((len(v24), 6, 2), dtype=np.float32)
        for lo in range(0, len(v24), 16384):
            sl = slice(lo, min(len(v24), lo + 16384))
            truth[sl] = v24.batch(sl)[1]
        err = mlr_arr - truth
        win_ae = np.abs(err).mean((1, 2), dtype=np.float64)
        win_se = np.square(err).mean((1, 2), dtype=np.float64)
        tasks = data.task[v24.starts].astype(np.int32)
        t2s_idx = np.asarray([{str(s): i for i, s in enumerate(sids)}[str(k[0])] for k in keys], dtype=np.int32)
        srvs = t2s_idx[tasks]
        from ax_analysis import strata as ax_strata
        mlr_strata = []
        with np.load(feat_path, allow_pickle=False) as codes:
            for gname, ids in ax_strata(codes, len(v24)):
                s_cnt = np.bincount(srvs[ids], minlength=len(sids))
                t_cnt = np.bincount(tasks[ids], minlength=len(keys))
                s_ok = s_cnt > 0
                t_ok = t_cnt > 0
                s_ae = np.bincount(srvs[ids], weights=win_ae[ids], minlength=len(sids))
                s_se = np.bincount(srvs[ids], weights=win_se[ids], minlength=len(sids))
                t_ae = np.bincount(tasks[ids], weights=win_ae[ids], minlength=len(keys))
                t_se = np.bincount(tasks[ids], weights=win_se[ids], minlength=len(keys))
                mlr_strata.append(dict(
                    dataset=ds, model="mlr", stratum=gname,
                    windows=int(len(ids)), tasks=int(t_ok.sum()), servers=int(s_ok.sum()),
                    micro_mae=float(win_ae[ids].mean()),
                    micro_rmse=float(np.sqrt(win_se[ids].mean())),
                    cpu_mae=float(np.abs(err[ids, :, 0]).mean(dtype=np.float64)),
                    mem_mae=float(np.abs(err[ids, :, 1]).mean(dtype=np.float64)),
                    workload_macro_mae=float(np.mean(t_ae[t_ok] / t_cnt[t_ok])),
                    workload_macro_rmse=float(np.mean(np.sqrt(t_se[t_ok] / t_cnt[t_ok]))),
                    server_macro_mae=float(np.mean(s_ae[s_ok] / s_cnt[s_ok])),
                    server_macro_rmse=float(np.mean(np.sqrt(s_se[s_ok] / s_cnt[s_ok]))),
                ))

        save_server_stats(work / "server_stats.npz", stats_pack)
        return dict(
            dataset=ds,
            cohort_h24=v24.audit,
            cohort_h48_common=v48.audit,
            models_h24=models_h24,
            models_h48_common=models_h48,
            mlr_strata=mlr_strata,
        )

    raise ValueError(f"Unknown B-M1 worker kind: {kind}")


if __name__ == "__main__":
    import sys
    from post_worker import main
    main(sys.modules[__name__])
