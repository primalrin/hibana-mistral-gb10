import os
import unittest
import numpy as np
from speculate import append_verified
from native import kernels, layout


class Verification(unittest.TestCase):
    def test_partial_commit_and_eos(self):
        rows = [[1], [1], [2], [1]]
        mask = append_verified(rows, [4,5,6,2], [4,7,6,2,8,9,10,11], 3)
        self.assertEqual(rows, [[1,4,8],[1,7],[2],[1,2]])
        self.assertEqual(mask.tolist(), [1,0,0,0])
        self.assertFalse(append_verified(rows, [3]*4, [3]*8, 3).any())
        self.assertEqual(rows, [[1,4,8],[1,7,3],[2],[1,2]])

    def test_layout(self):
        self.assertNotIn('mtp_linear.weight', layout())
        self.assertEqual(layout(True)['mtp_linear.weight'][1], (3072,6144))

    @unittest.skipUnless(os.getenv('NANO_CUDA'), 'requires CUDA')
    def test_signed_nibbles(self):
        import cupy as cp
        mod = kernels(cp)
        rng = np.random.default_rng(42)
        w = rng.integers(-7,8,(8,512)).astype('f')
        w[:,::64] = -7
        raw = cp.asarray((w.view('I') >> 16).astype('H'))
        q = cp.empty((8,256),'B')
        scales = cp.empty((8,8),'f')
        mod.get_function('pack4')((16,), (128,), (raw,q,scales))
        x = rng.integers(-127,128,(4,512),dtype=np.int8)
        out = cp.empty((4,8),'f')
        mod.get_function('nib4')((2,), (128,), (q,scales,cp.asarray(x),cp.ones((4,4),'f'),out,
                                               np.int32(8),np.int32(512),np.int32(0)))
        np.testing.assert_array_equal(out.get(), x @ w.T)
