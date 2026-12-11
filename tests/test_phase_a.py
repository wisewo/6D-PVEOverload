import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from collect_results import collect, validate, same_cohort
from data_pipeline import DAY, FEATURES, iter_sample_starts
from data_v2 import PhaseData, phase_views
from hpo import COUNTS, candidates, job_key, load_config, make_stage, package_pins
from model1 import build_model
from model_registry import MODELS, build, load_forecast
from orchestrator import checkpoint, open_state, submit, tick, transient, worker_failure
from train_model1_v2 import fit


def cache(root):
    n = 6 * DAY
    w = np.arange(n, dtype=np.int32)
    task = np.zeros(n, dtype=np.int32)
    real = np.ones(n, dtype=bool)
    real[7] = False
    vals = np.random.default_rng(12).random((n, 4), dtype=np.float32)
    vals[w >= 2*DAY] = .9
    vals[w >= 3*DAY] = np.nan
    vals[7] = .99
    parts = list(iter_sample_starts(task, task, w, real))
    starts, days = (np.concatenate(items) for items in zip(*parts))
    for name, a in (("values", vals), ("real", real), ("window", w), ("segment", task),
                    ("task_index", task), ("samples_m1_train", starts[days < 3])):
        np.save(root / (name + ".npy"), a)
    (root / "manifest.json").write_text(json.dumps(dict(schema="v1.6-cache-1", dataset="alibaba",
        features=list(FEATURES), task_samples_by_day=np.bincount(days).tolist(),
        stats={"mean": [-7]*4, "scale": [0]*4})))
    (root / "task_keys.json").write_text('[["s1","t1"]]')
    return PhaseData(root)


def job(model="lstm"):
    cfg = load_config()
    return next(j for j in make_stage(cfg, "A1") if j["model"] == model and j["dataset"] == "alibaba")


class PhaseATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_architectures_and_original_weights(self):
        cfg = load_config()
        x = torch.randn(4, 24, 4)
        for model in MODELS:
            j = dict(job(), model=model, inputs=list(FEATURES))
            j["params"] = candidates(cfg, model)["c00"] if model in cfg["models"] else {}
            net = build(j).eval()
            if model == "lightgbm":
                continue  # exercised with fitted heads below
            y = net(x)
            self.assertEqual(tuple(y.shape), (4, 6, 2), model)
            self.assertTrue(torch.isfinite(y).all())
            if model in ("lstm", "transformer"):
                old = build_model(model, 4, 2).eval()
                net.load_state_dict(old.state_dict(), strict=True)
                torch.testing.assert_close(net(x), old(x))
            if model == "persistence":
                torch.testing.assert_close(y[:, 0], x[:, -1, [0, 2]])
            if model == "moving_average":
                torch.testing.assert_close(y[:, 0], x[:, :, [0, 2]].mean(1))

    def test_guarded_rows_fixed_samples_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = cache(Path(tmp))
            j = dict(job(), train_cap=41, val_cap=37)
            a, v, s, audit = phase_views(d, j)
            self.assertEqual(s["rows"], 2*DAY-1)
            np.testing.assert_allclose(s["mean"], d.values[:2*DAY][d.real[:2*DAY]].mean(0, dtype=np.float64))
            other = phase_views(d, dict(j, seed=321, model="patchtst"))[-1]
            self.assertEqual(audit, other)
            self.assertTrue(np.all(d.windows[a.starts+29] < 2*DAY))
            self.assertTrue(np.all(d.windows[v.starts+24] >= 2*DAY))
            self.assertTrue(np.isfinite(v.batch(slice(None))[1]).all())
            self.assertEqual(d.view([1, 2], 12, 6, ["cpu_mean"], ["cpu_mean"], 10, 3).batch([0])[0].shape, (1,12,1))
            with self.assertRaises(ValueError):
                phase_views(d, dict(j, val_days=[4]))
            with self.assertRaises(ValueError):
                d.moments([1, 2, 3, 4])
            _, valid, final, _ = phase_views(d, dict(j, stage="A4", fit_days=[1,2,3], val_days=[]))
            self.assertIsNone(valid)
            self.assertGreater(final["mean"][0], s["mean"][0])
            del d, a, v, _

    def test_recovery_replays_exact_forecast(self):
        for name in ("dlinear", "lightgbm"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                d = cache(root)
                j = dict(job(name), train_cap=256, val_cap=64, max_steps=3, tree_threads=1)
                j["params"] = dict(j["params"], **({"batch": 32} if name != "lightgbm" else {}))
                device = torch.device("cpu")
                params = (j, d, root, "abc", "conf", "task", device)
                path, ref = fit(*params)
                x = torch.from_numpy(d.values[:24, [0, 2]].copy())[None]
                expected = load_forecast(path)(x)
                def interrupt(s):
                    torch.save(s, root / "resume.pt")
                    raise InterruptedError()
                with self.assertRaises(InterruptedError):
                    fit(*params, save=interrupt)
                resume = torch.load(root / "resume.pt", weights_only=True)
                path, got = fit(*params, restore=resume)
                self.assertEqual(ref["trace"], got["trace"])
                self.assertEqual(ref["score"], got["score"])
                torch.testing.assert_close(load_forecast(path)(x), expected, rtol=0, atol=0)
                with self.assertRaisesRegex(ValueError, "Recovery identity"):
                    fit(dict(j, seed=11), *params[1:], restore=resume)
                # An A4 retrain uses exactly the selected step counts without a validation view.
                end = dict(j, stage="A4", fixed_steps=got["best_steps"], fit_days=[1,2,3], val_days=[], max_steps=None)
                _, final = fit(end, *params[1:])
                self.assertIsNone(final["score"])
                self.assertEqual(final["best_steps"], end["fixed_steps"])
                del d, params

    def test_selection_budget_and_prerequisites(self):
        cfg, previous = load_config(), []
        for stage, size in COUNTS.items():
            jobs = make_stage(cfg, stage, previous)
            self.assertEqual(len({job_key(j) for j in jobs}), size)
            if stage == "A3":
                self.assertEqual({j["candidate"] for j in jobs}, {"c00", "c01"})
            if stage == "A4":
                self.assertEqual({tuple(j["fixed_steps"]) for j in jobs}, {(3,)})
            previous = [dict(job=j, score=float(int(j["candidate"][1:])), task_id=job_key(j),
                             best_steps=[2 if j["seed"] == 20261209 else 3]) for j in jobs]
        with self.assertRaises(ValueError):
            make_stage(cfg, "A3", [])

    def test_v1_checkpoint_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            net = build_model("lstm", 2, 2).eval()
            x = torch.randn(2, 24, 2)
            stats = dict(features=list(FEATURES), mean=[.1]*4, scale=[.5]*4)
            r = dict(schema="model1-v1", config={"model": "lstm"}, inputs=["cpu_mean","mem_mean"],
                     targets=["cpu_mean","mem_mean"], history=24, horizon=6, train_stats=stats)
            torch.save(dict(report=r, state_dict=net.state_dict()), path)
            torch.testing.assert_close(load_forecast(path)(x), (net((x-.1)/.5)*.5+.1).clamp(0,1))

    def test_artifact_replay_cohort_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = cache(root)
            j = dict(job("lightgbm"), train_cap=96, val_cap=36, tree_threads=1)
            path, r = fit(j, data, root, "abc", "conf", "task", torch.device("cpu"))
            r["packages"] = package_pins()
            run = dict(commit="abc", config_hash="conf", dataset_id=r["dataset_id"], cohorts={})
            raw = root / "metrics.json"
            raw.write_text(json.dumps(r))
            task = Mock(id="task")
            task.artifacts = {"metrics": Mock(), "forecast": Mock()}
            task.artifacts["metrics"].get_local_copy.return_value = str(raw)
            task.artifacts["forecast"].get_local_copy.return_value = str(path)
            with patch.dict("collect_results.EXPECTED", {"alibaba": {"task_days":data.counts}}):
                collect(task, j, run, root / "collected")
                wrong = copy.deepcopy(r)
                wrong["metrics"]["cpu_mean"]["mae_by_horizon"][0] = 9
                with self.assertRaises(ValueError):
                    validate(wrong, j, run, "task")
                wrong = copy.deepcopy(r)
                wrong["audit"]["train"]["sha256"] = "1"*64
                with self.assertRaises(ValueError):
                    same_cohort(run, wrong)
                path.write_bytes(b"truncated")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    collect(task, j, run, root / "collected")
            del data

    def test_controller_resume_and_failure_gate(self):
        cfg = load_config()
        j = job()
        entry = dict(job=j, status="submitting", attempts=[{"id": "existing", "name": "existing-name"}])
        state = dict(commit="c", config_hash="f", dataset_id=cfg["dataset_id"], jobs={job_key(j): entry},
                     stages=["A1"], finished=[], cohorts={}, halt=None, preflight={"workers":["a"]})
        fake = Mock()
        fake.statuses.return_value = {"existing": ("created", "")}
        fake.reconcile.return_value = "queued"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(tick(cfg, root, state, fake), "running")
            self.assertEqual(len(entry["attempts"]), 1)
            fake.statuses.return_value = {"existing": ("failed", "ModuleNotFoundError")}
            fake.failure.return_value = "ModuleNotFoundError: lightgbm"
            self.assertEqual(tick(cfg, root, state, fake), "halted")
            self.assertEqual(state["stages"], ["A1"])
            persisted = open_state(root, {"commit":"c"})
            self.assertTrue(persisted["halt"])
            checkpoint(root, state)
            (root / "state.json").write_bytes(b"{")
            self.assertEqual(open_state(root, {"commit":"c"})["halt"], state["halt"])
        self.assertTrue(transient("worker lost"))
        self.assertFalse(transient("connection reset, No matching distribution found"))

    def test_new_attempt_uses_last_checkpoint(self):
        entry = dict(job=job(), status="pending", attempts=[{"id":"previous","name":"attempt1",
                                                            "failure":"pip-wheel-cache-memory"}])
        fake = Mock()
        fake.reconcile.return_value = "queued"
        submit(entry, fake, {"commit":"a"*40,"config_hash":"f"*64}, lambda: None)
        self.assertEqual(len(entry["attempts"]), 2)
        self.assertEqual(fake.reconcile.call_args.args[3], ["previous"])
        self.assertEqual(entry["attempts"][-1]["requirements"], "requirements.txt")
        self.assertEqual(worker_failure("pip/_vendor/msgpack/fallback.py\nMemoryError\n"
                                        "ERROR: installing pip requirements failed"), "pip-wheel-cache-memory")
        self.assertEqual(worker_failure("MemoryError in training"), "permanent")
