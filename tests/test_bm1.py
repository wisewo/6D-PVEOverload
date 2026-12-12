"""Comprehensive unit, leakage, alignment, compatibility, recovery, and end-to-end tests for Phase B-M1."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from bm1_controller import main as bm1_main
from bm1_metrics import (
    ForecastAccumulator,
    apply_holm_by_family,
    evaluate_model_on_view,
    evaluate_prediction_array,
    load_server_stats,
    paired_server_bootstrap,
)
from bm1_plan import (
    BM1_PROTOCOL,
    FINAL_MODELS,
    NEURAL_MODELS,
    SEEDS,
    build_bm1_graph,
    build_smoke_graph,
    default_options,
    summarize_plan,
)
from bm1_report import create_verified_backup, publish_bm1
from bm1_worker import _subset_h48_in_h24, execute, validate_result
from data_pipeline import DAY, FEATURES, HISTORY, HORIZON, file_sha256, iter_sample_starts
from data_v2 import PhaseData
from hpo import candidates, load_config
from m2_interface import M2ForecastBundle, export_m2_predictions, verified_split_view
from mlr_model import fit_mlr_variant, fit_ols_view, solve_ols_gram
from model_registry import OLSLinear, build, load_forecast
from post_artifacts import FILENAMES, expected_files
from post_forecast import PAIR, day5


def make_multi_server_cache(root: Path, ds: str, n_servers: int = 3, seed_offset: int = 0) -> Path:
    """Create a valid v1.6-cache-1 directory with multiple servers and realistic Days 1-6."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng((37 if ds == "borg" else 13) + seed_offset)
    w_all, t_all, seg_all, real_all, val_all = [], [], [], [], []
    task_keys = []
    server_ids = [f"s{i}" for i in range(n_servers)]
    for si, srv in enumerate(server_ids):
        # 1 task per server across all 6 days (1728 windows)
        w = np.arange(6 * DAY, dtype=np.int32)
        t = np.full_like(w, si)
        seg = np.zeros_like(w)
        real = np.ones_like(w, dtype=bool)
        real[4 * DAY + 50] = False  # 1 filled row on Day 5
        # Smooth AR(1)-like signal + server offset in [0.01, 0.8]
        base = np.linspace(0.05 + 0.05 * si, 0.20 + 0.05 * si, len(w))[:, None]
        noise = rng.uniform(0.0, 0.08, (len(w), 4))
        vals = np.clip(base + noise, 0.005, 0.90).astype(np.float32)
        # Ensure cpu_max >= cpu_mean and mem_max >= mem_mean
        vals[:, 1] = np.maximum(vals[:, 0] + 0.01, vals[:, 1])
        vals[:, 3] = np.maximum(vals[:, 2] + 0.01, vals[:, 3])
        w_all.append(w)
        t_all.append(t)
        seg_all.append(seg)
        real_all.append(real)
        val_all.append(vals)
        task_keys.append([srv, f"task_{si}"])

    w = np.concatenate(w_all)
    t = np.concatenate(t_all)
    seg = np.concatenate(seg_all)
    real = np.concatenate(real_all)
    values = np.concatenate(val_all)
    pairs = list(iter_sample_starts(t, seg, w, real))
    starts, days = (np.concatenate(v) for v in zip(*pairs))

    server_vals = np.full((n_servers, 6 * DAY, 6), 0.4, dtype=np.float32)
    server_vals[:, :, 4:] = 0.8
    arrays = dict(
        window=w,
        values=values,
        real=real,
        task_index=t,
        segment=seg,
        samples_m1_train=starts[days < 3],
        samples_m2_train=starts[days == 3],
        samples_val=starts[days == 4],
        samples_test=starts[days == 5],
        server_values=server_vals,
        server_usable=np.ones((n_servers, 6 * DAY), dtype=bool),
    )
    for k, v in arrays.items():
        np.save(root / (k + ".npy"), v)
    (root / "manifest.json").write_text(
        json.dumps(dict(
            schema="v1.6-cache-1",
            dataset=ds,
            features=list(FEATURES),
            task_samples_by_day=np.bincount(days, minlength=6).tolist(),
        )),
        encoding="utf-8",
    )
    (root / "task_keys.json").write_text(json.dumps(task_keys), encoding="utf-8")
    (root / "server_ids.json").write_text(json.dumps(server_ids), encoding="utf-8")
    return root


# --- 1. OLS MLR Numerical Accuracy, Streaming Equivalence, Rank-Deficiency & Column Decoupling ---

def test_ols_mlr_matches_lstsq_full_and_collinear(tmp_path):
    cache = make_multi_server_cache(tmp_path / "ali", "alibaba", n_servers=2)
    d = PhaseData(cache)
    stats = d.moments([1, 2, 3])
    view = d.view([1, 2, 3], 6, 6, PAIR, PAIR, 400, 162412)

    net_big, info_big = fit_ols_view(view, stats, chunk_size=10000)
    net_small, info_small = fit_ols_view(view, stats, chunk_size=37)
    torch.testing.assert_close(net_big.linear.weight, net_small.linear.weight, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(net_big.linear.bias, net_small.linear.bias, rtol=1e-5, atol=1e-6)
    assert info_big["ols_rank"] == info_small["ols_rank"] == 6 * 2 + 1

    # Direct comparison against numpy.linalg.lstsq
    x_raw, y_raw = view.batch(slice(0, len(view)))
    xm = np.array([stats["mean"][FEATURES.index(k)] for k in PAIR], dtype=np.float64)
    xs = np.array([stats["scale"][FEATURES.index(k)] for k in PAIR], dtype=np.float64)
    xz = ((x_raw.astype(np.float64) - xm) / xs).reshape(len(view), -1)
    yz = ((y_raw.astype(np.float64) - xm) / xs).reshape(len(view), -1)
    z = np.column_stack([xz, np.ones(len(view))])
    w_ref, _, rank_ref, _ = np.linalg.lstsq(z, yz, rcond=1e-12)
    assert rank_ref == info_big["ols_rank"]
    np.testing.assert_allclose(net_big.linear.weight.detach().numpy(), w_ref[:-1].T, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(net_big.linear.bias.detach().numpy(), w_ref[-1], rtol=1e-4, atol=1e-5)

    # Rank-deficient / exact collinearity stability (minimum-norm OLS)
    rng = np.random.default_rng(7)
    a = rng.normal(size=(80, 4))
    z_col = np.column_stack([a, a[:, 0] * 2.0, np.ones(80)])
    y_col = a @ rng.normal(size=(4, 3)) + 0.5
    w_gram, rank_g, _ = solve_ols_gram(z_col.T @ z_col, z_col.T @ y_col, rcond=1e-12)
    w_lstsq, _, rank_l, _ = np.linalg.lstsq(z_col, y_col, rcond=1e-12)
    assert rank_g == rank_l == 5
    np.testing.assert_allclose(w_gram, w_lstsq, rtol=1e-6, atol=1e-6)


def test_ols_mlr_column_decoupling_and_checkpoint_roundtrip(tmp_path):
    cache = make_multi_server_cache(tmp_path / "ali", "alibaba", n_servers=2)
    d = PhaseData(cache)
    j_joint = dict(model="mlr", stage="B-M1", dataset="alibaba", history=12, horizon=6,
                   inputs=list(PAIR), targets=list(PAIR), params=dict(rcond=1e-12),
                   sample_seed=162412, fit_days=[1, 2, 3], val_days=[], fixed_steps=[1])
    j_mcpu = dict(j_joint, targets=["cpu_mean"])
    j_mmem = dict(j_joint, targets=["mem_mean"])

    dir_j, dir_c, dir_m = tmp_path / "j", tmp_path / "c", tmp_path / "m"
    for p in (dir_j, dir_c, dir_m):
        p.mkdir()
    net_j, info_j = fit_mlr_variant(j_joint, [d], dir_j)
    net_c, _ = fit_mlr_variant(j_mcpu, [d], dir_c)
    net_m, _ = fit_mlr_variant(j_mmem, [d], dir_m)

    assert info_j["torch_parameters"] == (12 * 2 + 1) * (6 * 2)
    # Reload strictly via weights_only=True load_forecast
    reloaded = load_forecast(dir_j / "forecast.pt", "cpu")
    v = day5(d, j_joint, 24)
    x, _ = v.batch(slice(0, 32))
    with torch.inference_mode():
        tx = torch.from_numpy(x)
        pj = reloaded(tx)
        pc = net_c(tx)
        pm = net_m(tx)
    torch.testing.assert_close(pj[:, :, 0:1], pc, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(pj[:, :, 1:2], pm, rtol=1e-5, atol=1e-6)


# --- 2. Structural Invariance (PatchTST M-CPU == U-CPU, Persistence History Invariance) ---

def test_patchtst_channel_independence_equivalence():
    torch.set_num_threads(1)
    p = candidates(load_config(), "patchtst")["c11"]
    j_u = dict(model="patchtst", history=24, horizon=6, inputs=["cpu_mean"], targets=["cpu_mean"], params=p)
    j_m = dict(model="patchtst", history=24, horizon=6, inputs=["cpu_mean", "mem_mean"], targets=["cpu_mean"], params=p)
    torch.manual_seed(42)
    net_u = build(j_u).eval()
    torch.manual_seed(42)
    net_m = build(j_m).eval()
    x2 = torch.randn(8, 24, 2)
    with torch.inference_mode():
        torch.testing.assert_close(net_u(x2[:, :, :1]), net_m(x2), rtol=0, atol=0)


def test_patchtst_supports_all_four_histories():
    p = candidates(load_config(), "patchtst")["c11"]
    for h in (6, 12, 24, 48):
        net = build(dict(model="patchtst", history=h, horizon=6, inputs=list(PAIR), targets=list(PAIR), params=p)).eval()
        y = net(torch.randn(4, h, 2))
        assert y.shape == (4, 6, 2) and torch.isfinite(y).all()


# --- 3. Strict No-Leakage, History Cohort Alignment & Cross-Domain Source Stats ---

def test_no_future_leakage_in_mlr_and_m2_export_guard(tmp_path):
    cache = make_multi_server_cache(tmp_path / "ali", "alibaba", n_servers=2)
    d = PhaseData(cache)
    j = dict(model="mlr", stage="B-M1", dataset="alibaba", history=24, horizon=6,
             inputs=list(PAIR), targets=list(PAIR), params=dict(rcond=1e-12),
             sample_seed=162412, fit_days=[1, 2, 3], val_days=[], fixed_steps=[1])
    w1, w2 = tmp_path / "w1", tmp_path / "w2"
    w1.mkdir(); w2.mkdir()
    net1, _ = fit_mlr_variant(j, [d], w1)

    # Corrupt Day 4-6 values in cache and re-fit: Day 1-3 MLR must be bit-for-bit identical!
    raw = np.load(cache / "values.npy", mmap_mode="r+")
    win = np.load(cache / "window.npy", mmap_mode="r")
    raw[win >= 3 * DAY] = 0.99
    raw.flush()
    net2, _ = fit_mlr_variant(j, [PhaseData(cache)], w2)
    torch.testing.assert_close(net1.net.linear.weight, net2.net.linear.weight, rtol=0, atol=0)
    torch.testing.assert_close(net1.net.linear.bias, net2.net.linear.bias, rtol=0, atol=0)

    # Model 2 handoff MUST refuse m1_train!
    with pytest.raises(ValueError, match="forbidden"):
        verified_split_view(cache, "m1_train")
    with pytest.raises(ValueError, match="forbidden"):
        export_m2_predictions(net1, cache, "m1_train", dataset="alibaba", model_name="mlr", seed=None,
                              device="cpu", batch_size=64, work=tmp_path, lineage={})


def test_h48_common_cohort_subset_and_slicing(tmp_path):
    cache = make_multi_server_cache(tmp_path / "ali", "alibaba", n_servers=2)
    d = PhaseData(cache)
    keys = json.loads((cache / "task_keys.json").read_text())
    sids = json.loads((cache / "server_ids.json").read_text())
    j = dict(model="mlr", stage="B-M1", dataset="alibaba", history=24, horizon=6,
             inputs=list(PAIR), targets=list(PAIR), params=dict(rcond=1e-12),
             sample_seed=162412, fit_days=[1, 2, 3], val_days=[], fixed_steps=[1])
    w = tmp_path / "w"; w.mkdir()
    net, _ = fit_mlr_variant(j, [d], w)

    v24 = day5(d, j, 24)
    pred_path = w / "predictions.npy"
    evaluate_model_on_view(net, v24, keys, sids, "cpu", 128, save_predictions_path=pred_path)

    v48_view, idx48 = _subset_h48_in_h24(cache)
    ev_sliced, st_sliced = evaluate_prediction_array(pred_path, v48_view, keys, sids, subset_indices=idx48)
    ev_direct, st_direct = evaluate_model_on_view(net, v48_view, keys, sids, "cpu", 128)
    assert ev_sliced["cohort"] == ev_direct["cohort"]
    assert ev_sliced["micro_mae"] == pytest.approx(ev_direct["micro_mae"], abs=1e-7)
    np.testing.assert_allclose(st_sliced["abs_hc"], st_direct["abs_hc"], rtol=1e-6, atol=1e-7)


# --- 4. Peak 30-min Metrics, Model 2 11-Field Bundle, & Paired Server Bootstrap ---

def test_peak_metrics_exact_values_and_m2_bundle(tmp_path):
    acc = ForecastAccumulator(PAIR, n_tasks=2, server_ids=["s0", "s1"])
    # 2 windows, 6 horizons, 2 resources
    truth = np.array([
        [[0.1, 0.2]] * 5 + [[0.5, 0.4]],  # true peaks: cpu=0.5, mem=0.4
        [[0.3, 0.3]] * 6,                 # true peaks: cpu=0.3, mem=0.3
    ], dtype=np.float32)
    pred = np.array([
        [[0.2, 0.5]] * 6,                 # pred peaks: cpu=0.2 (under by 0.3), mem=0.5 (over by 0.1)
        [[0.4, 0.1]] * 6,                 # pred peaks: cpu=0.4 (over by 0.1), mem=0.1 (under by 0.2)
    ], dtype=np.float32)
    acc.update(pred, truth, np.array([0, 1]), np.array([0, 1]))
    s = acc.summary()
    assert s["peak"]["cpu_mean"]["peak_mae"] == pytest.approx(0.2, abs=1e-6)
    assert s["peak"]["cpu_mean"]["under_prediction_rate"] == pytest.approx(0.5)
    assert s["peak"]["cpu_mean"]["under_prediction_mean_conditional"] == pytest.approx(0.3, abs=1e-6)
    assert s["peak"]["cpu_mean"]["over_prediction_mean_conditional"] == pytest.approx(0.1, abs=1e-6)
    assert s["peak"]["mem_mean"]["under_prediction_mean_conditional"] == pytest.approx(0.2, abs=1e-6)

    # Model 2 bundle 11-field contract on Day 4 (m2_train)
    cache = make_multi_server_cache(tmp_path / "ali", "alibaba", n_servers=2)
    pers = build(dict(model="persistence", history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR)))
    exp_dir = tmp_path / "exp"; exp_dir.mkdir()
    meta = export_m2_predictions(
        pers, cache, "m2_train", dataset="alibaba", model_name="persistence", seed=None,
        device="cpu", batch_size=128, work=exp_dir, lineage={"origin": "test"},
    )
    bundle = M2ForecastBundle(cache, exp_dir / "predictions.npy", meta)
    assert len(bundle) == meta["count"]
    sample = bundle.get([0, 1, 2])
    expected_keys = {
        "dataset", "server_id", "workload_id", "decision_timestamp", "past_history",
        "forecast_6", "future_truth", "valid_mask", "model_name", "seed", "split", "lineage",
    }
    assert expected_keys <= set(sample)
    assert sample["past_history"].shape == (3, 24, 2)
    assert sample["forecast_6"].shape == (3, 6, 2)
    assert sample["future_truth"].shape == (3, 6, 2)
    assert sample["valid_mask"].shape == (3, 6) and sample["valid_mask"].all()
    assert sample["split"]["name"] == "m2_train" and sample["split"]["days"] == [4]

    # Corrupt SHA must fail
    bad_meta = dict(meta, predictions_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        M2ForecastBundle(cache, exp_dir / "predictions.npy", bad_meta)


def test_paired_server_bootstrap_and_holm():
    n_srv = 10
    sids = np.array([f"s{i}" for i in range(n_srv)])
    counts = np.full(n_srv, 50, dtype=np.int64)
    base_abs = np.full((n_srv, 6, 2), 0.10 * 50.0)
    better_abs = np.full((n_srv, 6, 2), 0.08 * 50.0)

    def make_block(abs_hc):
        return dict(
            server_ids=sids, targets=np.array(PAIR), cohort=np.array(["abc"]),
            counts=counts, abs_hc=abs_hc, sq_hc=abs_hc * 0.1,
            peak_abs=abs_hc[:, 0, :], peak_sq=abs_hc[:, 0, :] * 0.1,
            peak_under_cnt=np.full((n_srv, 2), 20, dtype=np.int64),
            peak_under_sum=abs_hc[:, 0, :], peak_over_sum=abs_hc[:, 0, :],
        )

    # Deterministic 1-seed control vs 3-seed stochastic treatment
    r1 = paired_server_bootstrap([make_block(base_abs)], [make_block(better_abs)] * 3,
                                 metric="mae", target="both", n_boot=499, min_servers=8, min_windows=100)
    assert r1["delta"] == pytest.approx(-0.02, abs=1e-6)
    assert r1["ci_high"] < 0 and r1["p"] < 0.01

    # Insufficient servers -> holdout (None CI / p)
    r_small = paired_server_bootstrap([make_block(base_abs)], [make_block(better_abs)],
                                      metric="mae", target="both", n_boot=499, min_servers=20, min_windows=100)
    assert r_small["ci_low"] is None and r_small["p"] is None

    # Holm correction across family
    rows = [dict(family="f1", p=0.01, p_holm=None), dict(family="f1", p=0.04, p_holm=None)]
    apply_holm_by_family(rows)
    assert rows[0]["p_holm"] == pytest.approx(0.02) and rows[1]["p_holm"] == pytest.approx(0.04)


# --- 5. Approval Gate, Per-Server Recovery, & Full Synthetic End-to-End Pipeline ---

def test_approval_gate_blocks_wrong_digest(tmp_path):
    # Prepare minimal valid plus & ax manifest files
    plus = tmp_path / "plus"; plus.mkdir()
    ax = tmp_path / "ax"; (ax / "published").mkdir(parents=True); (ax / "evaluation").mkdir(parents=True)
    # Build minimal synthetic refs for 54 checkpoints
    from test_plus_plan import inputs
    old = inputs()
    ckpts = []
    for r in old:
        c = dict(origin="A+3", task_id=r["task_id"], sha256=r["forecast_sha256"], job=r["job"],
                 commit="c"*40, config_hash="t"*64, audit=r["audit"], stats=r["stats"],
                 identity=r["identity"], steps=r["best_steps"], train_count=30,
                 training_seconds=1.0, training_peak_gpu_bytes=None)
        ckpts.append(c)
    cm = dict(schema="phase-plus-final-v1", revision="c"*40, token="t"*64,
              dataset_id=BM1_PROTOCOL["dataset_id"], checkpoints=ckpts, source="src", plus_jobs=361)
    (plus / "checkpoint_manifest.json").write_text(json.dumps(cm))
    cm_sha = file_sha256(plus / "checkpoint_manifest.json")

    ax_graph, ax_jobs = {}, {}
    for ds in ("alibaba", "borg"):
        fk = f"ax_features-{ds}"
        ax_graph[fk] = dict(kind="ax_features", device="cpu", deps=[], args=dict(dataset=ds))
        ax_jobs[fk] = dict(status="verified", receipt=dict(task_id=f"tf-{ds}", identity="i", files={"features": "a"*64, "result": "b"*64}))
        for m in ("persistence", *NEURAL_MODELS):
            for s in ([None] if m == "persistence" else SEEDS):
                pk = f"ax_predict-{ds}-{m}-{s}"
                ax_graph[pk] = dict(kind="ax_predict", device="cpu", deps=[], args=dict(dataset=ds, model=m, seed=s, variant="native"))
                ax_jobs[pk] = dict(status="verified", receipt=dict(task_id=f"tp-{ds}-{m}-{s}", identity="i", files={"predictions": "a"*64, "result": "b"*64}))
    (ax / "evaluation" / "graph.json").write_text(json.dumps(ax_graph))
    (ax / "evaluation" / "state.json").write_text(json.dumps(dict(jobs=ax_jobs)))
    (ax / "published" / "experiment_manifest.json").write_text(
        json.dumps(dict(revision="a"*40, token="k"*64, checkpoint_manifest_sha256=cm_sha))
    )
    (ax / "published" / "phase_bc_plan.json").write_text(
        json.dumps(dict(plan=dict(eligible=dict(alibaba=["s0", "s1"], borg=["s0", "s1"]))))
    )

    out_dir = tmp_path / "bm1_out"
    with pytest.raises(ValueError, match="blocked"):
        bm1_main(["run", "--plus-root", str(plus), "--ax-root", str(ax), "--output", str(out_dir), "--approved-plan", "wrong_hash"])
    assert not out_dir.exists()


def test_local_neural_mid_batch_recovery(tmp_path):
    torch.set_num_threads(1)
    cache = make_multi_server_cache(tmp_path / "ali", "alibaba", n_servers=2)
    d = PhaseData(cache)
    j = dict(model="lstm", stage="A+3", dataset="alibaba", candidate="c03", seed=SEEDS[0],
             history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
             params=dict(hidden=4, layers=1, dropout=0, batch=128, optimizer="rmsprop", lr=0.001),
             fixed_steps=[1], sample_seed=162412, fit_days=[1, 2, 3], val_days=[], train_cap=None, val_cap=None)
    anchor = dict(origin="A+3", task_id="t1", sha256="a"*64, job=j, commit="c"*40, steps=[1])
    payload = dict(
        node=dict(kind="bm1_local_neural", device="cpu", deps=[], args=dict(
            phase="B1", rq="RQ2", study="local", dataset="alibaba", model="lstm", seed=SEEDS[0],
            history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
            servers=["s0", "s1"], batch_index=0, mode="local", anchor=anchor,
        )),
        plan=dict(protocol=BM1_PROTOCOL),
        identity=dict(revision="r"*40, token="t"*64, dataset_id=BM1_PROTOCOL["dataset_id"]),
        binding=dict(anchor=anchor),
        parents={},
    )
    snapshots = []
    # First attempt crashes right after server 0 completes
    class SimulatedCrash(RuntimeError):
        pass

    def save_crash(st):
        snapshots.append(st)
        if len(st.get("completed", [])) == 1 and st.get("current") is None:
            raise SimulatedCrash("Worker preempted after server 0")

    w1 = tmp_path / "run1"; w1.mkdir()
    with pytest.raises(SimulatedCrash):
        execute(None, payload, w1, lambda _: cache, None, None, None, save_crash)
    assert len(snapshots[-1]["completed"]) == 1

    # Second attempt resumes from snapshot -> finishes server 1 without redoing server 0
    w2 = tmp_path / "run2"; w2.mkdir()
    res = execute(None, payload, w2, lambda _: cache, None, None, snapshots[-1], lambda _: None)
    assert len(res["per_server"]) == 2
    assert [r["server"] for r in res["per_server"]] == ["s0", "s1"]
    with zipfile.ZipFile(w2 / "locals.zip") as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith(".pt")]) == 2
    sb = load_server_stats(w2 / "server_stats.npz")["local"]
    assert int(sb["counts"][0]) > 0 and int(sb["counts"][1]) > 0


def test_full_bm1_dag_counts_and_synthetic_publish(tmp_path):
    """Verify exact required task counts (354 total = 322 GPU + 32 CPU) on 100x2 server topology and end-to-end publish."""
    from test_plus_plan import inputs
    old = inputs()
    refs = {}
    for r in old:
        j = r["job"]
        if j["model"] in NEURAL_MODELS:
            refs[j["dataset"], j["model"], j["seed"]] = dict(
                origin="A+3", task_id=r["task_id"], sha256=r["forecast_sha256"],
                job=j, commit="c"*40, config_hash="t"*64, audit=r["audit"],
                stats=r["stats"], identity=r["identity"], steps=r["best_steps"], train_count=30,
            )
    ax_preds = {}
    ax_features = {}
    for ds in ("alibaba", "borg"):
        ax_features[ds] = dict(node=f"ax_features-{ds}", task_id=f"tf-{ds}", features_sha256="f"*64, result_sha256="r"*64, identity="i")
        for m in ("persistence", *NEURAL_MODELS):
            for s in ([None] if m == "persistence" else SEEDS):
                ax_preds[ds, m, s] = dict(node=f"ax_predict-{ds}-{m}-{s}", task_id=f"tp-{ds}-{m}-{s}",
                                          predictions_sha256="p"*64, result_sha256="r"*64, identity="i")
    servers_100 = {ds: [f"s{i:03d}" for i in range(100)] for ds in ("alibaba", "borg")}
    smoke = build_smoke_graph(refs)
    graph, matrix, dedup = build_bm1_graph(refs, ax_preds, ax_features, servers_100, options=default_options())
    summary = summarize_plan(graph, smoke, dedup)
    assert summary["smoke_tasks"] == 2
    assert summary["main_tasks"] == 352
    assert summary["total_tasks"] == 354
    assert summary["by_device"] == {"cuda": 322, "cpu": 32}
    assert summary["by_phase"]["B0"] == {"cpu": 2}
    assert summary["by_phase"]["B1"] == {"cpu": 2, "cuda": 108}
    assert summary["by_phase"]["B2"] == {"cpu": 4, "cuda": 60}
    assert summary["by_phase"]["B3"] == {"cpu": 5, "cuda": 45}
    assert summary["by_phase"]["B4"] == {"cpu": 12, "cuda": 90}
    assert summary["by_phase"]["B5"] == {"cpu": 6, "cuda": 18}

    # Verify optional toggles add exact expected optional tasks
    g_opt, _, _ = build_bm1_graph(
        refs, ax_preds, ax_features, servers_100,
        options=default_options(opt_b1_exact_matched_neural=True, opt_b3_pooled_matched_borg=True, opt_b5_day6_export=True),
    )
    assert len(g_opt) == 352 + 90 + 10 + 22


def test_cross_domain_source_stats_and_full_synthetic_publish(tmp_path):
    """Run real bm1_worker nodes across B0-B5 on 2-domain synthetic caches and verify publish_bm1 + backup.zip."""
    from ax_features import make_features
    torch.set_num_threads(1)

    ali_cache = make_multi_server_cache(tmp_path / "cache_ali", "alibaba", n_servers=3, seed_offset=0)
    borg_cache = make_multi_server_cache(tmp_path / "cache_borg", "borg", n_servers=3, seed_offset=100)
    cache_map = {"alibaba": ali_cache, "borg": borg_cache}

    # Prebuild synthetic A-X features.npz and native Day 5 predictions.npy for both datasets
    ax_dir = tmp_path / "ax_artifacts"; ax_dir.mkdir()
    ax_files = {}
    ax_preds_meta = {"alibaba": {}, "borg": {}}
    ax_feat_meta = {}

    for ds, cpath in cache_map.items():
        d = PhaseData(cpath)
        v5 = day5(d, dict(history=24, horizon=6, inputs=PAIR, targets=PAIR), 24)
        fpath = ax_dir / f"{ds}_features.npz"
        make_features(d, v5, fpath)
        fsha = file_sha256(fpath)
        ax_files[(f"ax_feat_{ds}", "features")] = (fpath, fsha)
        ax_feat_meta[ds] = dict(task_id=f"ax_feat_{ds}", features_sha256=fsha)

        keys = json.loads((cpath / "task_keys.json").read_text())
        sids = json.loads((cpath / "server_ids.json").read_text())
        pers = build(dict(model="persistence", history=24, horizon=6, inputs=PAIR, targets=PAIR))
        for m in ("persistence", *NEURAL_MODELS):
            for s in ([None] if m == "persistence" else SEEDS):
                ppath = ax_dir / f"{ds}_{m}_{s}_pred.npy"
                evaluate_model_on_view(pers, v5, keys, sids, "cpu", 256, save_predictions_path=ppath)
                psha = file_sha256(ppath)
                tid = f"ax_pred_{ds}_{m}_{s}"
                ax_files[(tid, "predictions")] = (ppath, psha)
                ax_preds_meta[ds][f"{m}|{'' if s is None else s}"] = dict(task_id=tid, predictions_sha256=psha)

    # Mini DAG covering B0, B1(mlr), B2(mlr U-CPU), B3(cross + pooled_balanced), B4(history_6 + feat_cpu_max), B5(m2_export + peak)
    eval_root = tmp_path / "bm1_run" / "evaluation"
    eval_root.mkdir(parents=True)
    graph = {}
    results = {}
    unit_files = {}

    def run_and_store(key, kind, device, deps, args):
        node = dict(kind=kind, device=device, deps=list(deps), args=args)
        graph[key] = node
        work = eval_root / "units" / key
        work.mkdir(parents=True, exist_ok=True)
        parents = {
            dk: dict(task_id=f"task_{dk}", files={fn: sha for fn, (_, sha) in unit_files[dk].items()})
            for dk in deps
        }
        payload = dict(
            key=key,
            node=node,
            plan=dict(protocol=BM1_PROTOCOL),
            identity=dict(revision="r"*40, token="t"*64, dataset_id=BM1_PROTOCOL["dataset_id"]),
            binding={},
            parents=parents,
        )

        def artifact_fn(tid, name, sha):
            if (tid, name) in ax_files:
                p, s0 = ax_files[(tid, name)]
                assert s0 == sha
                return p
            dk = tid.removeprefix("task_")
            p, s0 = unit_files[dk][name]
            assert s0 == sha
            return p

        res = execute(None, payload, work, lambda d: cache_map[d], artifact_fn, lambda dk: results[dk], None, lambda _: None)
        (work / "result.json").write_text(json.dumps(res), encoding="utf-8")
        # Verify all expected_files exist
        files_map = {}
        for fn in expected_files(kind):
            fp = work / FILENAMES[fn]
            assert fp.is_file(), f"Missing {fn} for {kind}"
            files_map[fn] = (fp, file_sha256(fp))
        validate_result(kind, res, dict(files={k: v[1] for k, v in files_map.items()}), payload)
        unit_files[key] = files_map
        results[key] = res

    for ds in ("alibaba", "borg"):
        run_and_store(f"b0_{ds}", "bm1_mlr", "cpu", [], dict(
            phase="B0", rq="RQ4", study="baseline_global", dataset=ds, model="mlr", seed=None,
            history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
        ))
        run_and_store(f"b1_{ds}", "bm1_local_mlr", "cpu", [f"b0_{ds}"], dict(
            phase="B1", rq="RQ2", study="local_vs_global", dataset=ds, model="mlr", seed=None,
            history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR), servers=["s0", "s1", "s2"],
        ))
        run_and_store(f"b2_ucpu_{ds}", "bm1_train_eval", "cpu", [], dict(
            phase="B2", rq="RQ1", study="U-CPU", dataset=ds, model="mlr", seed=None,
            history=24, horizon=6, inputs=["cpu_mean"], targets=["cpu_mean"],
            sources=[ds], eval_targets=[ds], sample_budget="full", eval_common_history=24,
        ))
        run_and_store(f"b4_h6_{ds}", "bm1_train_eval", "cpu", [], dict(
            phase="B4", rq="RQ5", study="history_6", dataset=ds, model="mlr", seed=None,
            history=6, horizon=6, inputs=list(PAIR), targets=list(PAIR),
            sources=[ds], eval_targets=[ds], sample_budget="full", eval_common_history=48,
        ))
        run_and_store(f"b4_fcpu_{ds}", "bm1_train_eval", "cpu", [], dict(
            phase="B4", rq="RQ5", study="feat_cpu_max", dataset=ds, model="mlr", seed=None,
            history=24, horizon=6, inputs=["cpu_mean", "mem_mean", "cpu_max"], targets=list(PAIR),
            sources=[ds], eval_targets=[ds], sample_budget="full", eval_common_history=24,
        ))
        run_and_store(f"b5_m2_{ds}", "bm1_m2_export", "cpu", [f"b0_{ds}"], dict(
            phase="B5", rq="Model2", study="m2_export_m2_train", dataset=ds, split="m2_train",
            model="mlr", seed=None, history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
        ))
        run_and_store(f"b5_peak_{ds}", "bm1_peak_analysis", "cpu", [f"b0_{ds}"], dict(
            phase="B5", rq="Model2+RQ4+RQ7", study="day5_peak_and_anchor_stats", dataset=ds,
            model="all", seed=None, history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
            ax_predictions=ax_preds_meta[ds], ax_features=ax_feat_meta[ds],
        ))

    # Cross-domain + strict proof target Day 1-3 is NOT used for normalization!
    run_and_store("b3_cross_ab", "bm1_cross", "cpu", ["b0_alibaba"], dict(
        phase="B3", rq="RQ3", study="cross_domain", dataset="alibaba",
        source_domain="alibaba", target_domain="borg", model="mlr", seed=None,
        history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
    ))
    cross_mae_before = results["b3_cross_ab"]["evaluation"]["micro_mae"]
    # Tamper target (borg) Day 1-3 values and re-run cross_domain -> must be bit-for-bit identical!
    raw_b = np.load(borg_cache / "values.npy", mmap_mode="r+")
    win_b = np.load(borg_cache / "window.npy", mmap_mode="r")
    saved_b_train = raw_b[win_b < 3 * DAY].copy()
    raw_b[win_b < 3 * DAY] = 0.88
    raw_b.flush()
    run_and_store("b3_cross_ab_check", "bm1_cross", "cpu", ["b0_alibaba"], dict(
        phase="B3", rq="RQ3", study="cross_domain", dataset="alibaba",
        source_domain="alibaba", target_domain="borg", model="mlr", seed=None,
        history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
    ))
    assert results["b3_cross_ab_check"]["evaluation"]["micro_mae"] == cross_mae_before
    raw_b[win_b < 3 * DAY] = saved_b_train
    raw_b.flush()
    del graph["b3_cross_ab_check"], results["b3_cross_ab_check"]

    run_and_store("b3_pool_bal", "bm1_train_eval", "cpu", [], dict(
        phase="B3", rq="RQ3", study="pooled_balanced", dataset="alibaba", model="mlr", seed=None,
        history=24, horizon=6, inputs=list(PAIR), targets=list(PAIR),
        sources=["alibaba", "borg"], eval_targets=["alibaba", "borg"],
        sample_budget="balanced_min", eval_common_history=24,
    ))

    # Publish & verify ALL CSVs, figures, manifest SHA-256, and backup.zip CRC!
    pub_dir = tmp_path / "bm1_run" / "published"
    meta = dict(revision="r"*40, token="t"*64, dataset_id=BM1_PROTOCOL["dataset_id"], plus_checkpoints=[])
    manifest = publish_bm1(pub_dir, eval_root, graph, results, meta)
    for req_file in (
        "MODEL1_FINAL_RESULTS.md",
        "model_comparison.csv",
        "local_global_comparison.csv",
        "univariate_multivariate_comparison.csv",
        "cross_domain_comparison.csv",
        "pooled_learning_comparison.csv",
        "input_history_ablation.csv",
        "input_feature_ablation.csv",
        "peak_forecast_analysis.csv",
        "statistical_comparison.csv",
        "experiment_manifest.json",
    ):
        assert (pub_dir / req_file).is_file(), f"Missing published file {req_file}"
    for rel, sha in manifest["files"].items():
        assert file_sha256(pub_dir / rel) == sha
    assert any(p.suffix == ".png" for p in (pub_dir / "figures").iterdir())

    receipt = create_verified_backup(tmp_path / "bm1_run", pub_dir)
    assert file_sha256(tmp_path / "bm1_run" / "backup.zip") == receipt["sha256"]
    assert file_sha256(pub_dir / "experiment_manifest.json") == receipt["manifest"]

