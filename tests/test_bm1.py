"""B-M1 numerical, split, statistical and interface contracts."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from forecasting.common import PAIR
from forecasting.data import PhaseData, day5
from forecasting.data_pipeline import DAY, FEATURES, iter_sample_starts
from forecasting.evaluation import ForecastAccumulator, apply_holm_by_family, paired_server_bootstrap
from forecasting.m2_interface import M2ForecastBundle, export_m2_predictions, verified_split_view
from forecasting.models import build, load_forecast
from forecasting.ols import fit_mlr_variant, fit_ols_view, solve_ols_gram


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


def test_patchtst_channel_independence_equivalence():
    from forecasting.inference import select

    job = select("alibaba", "patchtst")
    torch.manual_seed(42)
    net_u = build(dict(job, inputs=["cpu_mean"], targets=["cpu_mean"])).eval()
    torch.manual_seed(42)
    net_m = build(dict(job, targets=["cpu_mean"])).eval()
    x = torch.randn(8, 24, 2)
    with torch.inference_mode():
        torch.testing.assert_close(net_u(x[:, :, :1]), net_m(x), rtol=0, atol=0)


def test_cli_export_and_read(tmp_path, monkeypatch):
    from forecasting import __main__ as cli

    cache = make_multi_server_cache(tmp_path / "cache", "alibaba", n_servers=2)
    monkeypatch.setattr(cli, "cache_path", lambda assets, dataset: cache)
    monkeypatch.delenv("M1_BACKUP", raising=False)
    folder = str(tmp_path / "handoff")
    common = ["--dataset", "alibaba", "--model", "persistence", "--assets", str(cache)]
    export = cli.parser().parse_args(["export", *common, "--out", folder])
    result = cli.main(export)
    sample = cli.main(cli.parser().parse_args(["bundle", *common, "--folder", folder]))
    assert sample["count"] == result["count"] > 0
    assert sample["shape"] == (1, 6, 2)
    with pytest.raises(FileExistsError):
        cli.main(export)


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
