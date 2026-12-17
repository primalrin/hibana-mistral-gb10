import os
import unittest
import numpy as np
from speculate import append_verified, verify_prefix
from native import kernels, layout


class Verification(unittest.TestCase):
    def test_prefix(self):
        rows = [[1] for _ in range(4)]
        guesses = np.full((3,4), 1001)
        target = np.full((4,4), 1001)
        target[np.arange(4), np.arange(4)] = 1002
        mask, reached, soft = verify_prefix(rows, guesses, target, 5)
        self.assertEqual(mask.tolist(), [0,1,2,3])
        self.assertEqual(reached.tolist(), [4,3,2])
        self.assertEqual(rows, [[1]+[1001]*i+[1002] for i in range(4)])
        self.assertEqual(soft, 0)

    def test_soft_and_special(self):
        rows = [[1], [1], [1], [1,5]]
        guesses = np.array([[1002,1002,2,1002]])
        target = np.array([[1001,2,1001,1001],[2,3,4,5]])
        mask, _, soft = verify_prefix(rows, guesses, target, 3, np.ones_like(guesses))
        self.assertEqual(rows, [[1,1002,2],[1,2],[1,1001],[1,5,1001]])
        self.assertEqual(soft, 1)

    @unittest.skipUnless(os.getenv('NANO_CUDA'), 'requires CUDA')
    def test_rank_and_gap(self):
        import cupy as cp
        z = cp.zeros((4,262144), 'f')
        z[:, :4] = cp.asarray([4,3.9,3.8,3.7], 'f')
        ok = cp.empty(4, 'i')
        kernels(cp).get_function('close_rank')((4,), (256,),
            (z, cp.arange(4, dtype='i'), ok, np.float32(.5)))
        self.assertEqual(ok.get().tolist(), [1,1,1,0])
        kernels(cp).get_function('close_rank')((4,), (256,),
            (z, cp.arange(4, dtype='i'), ok, np.float32(.15)))
        self.assertEqual(ok.get().tolist(), [1,1,0,0])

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
