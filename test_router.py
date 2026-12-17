import unittest
import numpy as np
from router import reference


class RoutingTest(unittest.TestCase):
    def test_bias_selects_but_does_not_reweight(self):
        x = np.zeros((4, 512), dtype=np.float32)
        bias = np.zeros(512, dtype=np.float32)
        bias[-1] = 10
        ids, weights = reference(x, bias)
        np.testing.assert_array_equal(ids, np.tile([511, *range(9)], (4, 1)))
        np.testing.assert_allclose(weights, 0.316, rtol=2e-6)

    def test_different_rows(self):
        x = np.zeros((2, 512), dtype=np.float32)
        x[0, 100] = x[1, 200] = 2
        ids, weights = reference(x, np.zeros(512, dtype=np.float32))
        np.testing.assert_array_equal(ids[:, 0], [100, 200])
        np.testing.assert_allclose(weights.sum(axis=1), 3.16, rtol=2e-6)
        self.assertTrue((weights[:, 0] > weights[:, 1]).all())
