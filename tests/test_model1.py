import unittest
import numpy as np
import torch

from model1 import (baseline, build_model, feature_names, pooled_stats,
                    Metrics, mixed_batches)


class Model1Tests(unittest.TestCase):
    def test_feature_modes(self):
        self.assertEqual(feature_names("cpu"), (("cpu_mean",), ("cpu_mean",)))
        self.assertEqual(feature_names("mem"), (("mem_mean",), ("mem_mean",)))
        self.assertEqual(feature_names("joint", True),
                         (("cpu_mean", "cpu_max", "mem_mean", "mem_max"),
                          ("cpu_mean", "mem_mean")))

    def test_baselines(self):
        x = torch.arange(24*4, dtype=torch.float32).reshape(1, 24, 4)
        for name, expected in [("persistence", x[0, -1, [0, 2]]),
                               ("moving_average", x[0, -4:, [0, 2]].mean(0))]:
            p = baseline(x, name, [0, 2], 4)
            self.assertEqual(tuple(p.shape), (1, 6, 2))
            torch.testing.assert_close(p[0], expected.expand(6, 2))

    def test_neural_forward_backward(self):
        for name in ("lstm", "transformer"):
            for inputs, targets in ((1, 1), (2, 2), (4, 2)):
                net = build_model(name, inputs, targets)
                opt = torch.optim.Adam(net.parameters(), lr=0.001)
                p = net(torch.randn(3, 24, inputs))
                self.assertEqual(tuple(p.shape), (3, 6, targets))
                loss = p.square().mean()
                loss.backward()
                self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all()
                                    for v in net.parameters()))
                opt.step()

    def test_pooled_stats(self):
        m = [{"stats": {"rows": 2, "mean": [1.], "std": [1.]}},
             {"stats": {"rows": 2, "mean": [3.], "std": [1.]}}]
        mean, scale = pooled_stats(m)
        np.testing.assert_allclose(mean, [2.])
        np.testing.assert_allclose(scale, [np.sqrt(2.)])

    def test_metrics(self):
        m = Metrics(["cpu", "mem"])
        y = np.zeros((2, 6, 2))
        p = np.broadcast_to([0.2, 0.4], y.shape)
        m.update(p[:1], y[:1])
        m.update(p[1:], y[1:])
        r = m.result()
        self.assertAlmostEqual(r["cpu"]["mae"], 0.2)
        self.assertAlmostEqual(r["mem"]["rmse"], 0.4)

    def test_mixed_batches(self):
        class D:
            def __init__(self, values):
                self.values = np.array(values)
            def __len__(self):
                return len(self.values)
            def batch(self, i):
                return self.values[i, None], self.values[i, None]+1
        ds = [D([0, 1, 2]), D([3, 4, 5, 6])]
        pairs = list(mixed_batches(ds, 3, 123))
        x, y = [np.concatenate([pair[i] for pair in pairs]) for i in (0, 1)]
        np.testing.assert_array_equal(np.sort(x[:, 0]), np.arange(7))
        np.testing.assert_array_equal(y, x+1)
        np.testing.assert_array_equal(x, np.concatenate([p[0] for p in mixed_batches(ds, 3, 123)]))


if __name__ == "__main__":
    unittest.main()
