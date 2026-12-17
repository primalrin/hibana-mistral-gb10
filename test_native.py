"""CPU coverage by default. Set NANO_CUDA=1 for numerical checks on the target GPU."""
import os
import unittest
import numpy as np
import native


class Structure(unittest.TestCase):
    def test_blocks(self):
        blocks = list(native.blocks())
        self.assertEqual(len(native.PATTERN), 72)
        self.assertEqual(blocks[:4], [('M', 'layers.0.', 'layers.1.'), ('M', 'layers.2.', 'layers.3.'),
                                      ('M', 'layers.4.', None), ('*', 'layers.5.', 'layers.5.')])
        self.assertEqual(sum(f == p for _, p, f in blocks), native.PATTERN.count('E'))
        self.assertEqual(native.layout()['layers.5.experts.w2.weight_scale'], ('U8', (512, 768, 128)))

    def test_counts_only_live_decode(self):
        class Fake:
            def step(self, ids, predict):
                return next(outputs) if predict else None
        outputs = iter([(2, 20), (0, 21), (0, 2)])
        result = native.generate(Fake(), [[1, 3], [1, 5]], 6)
        self.assertEqual(result['ids'], [[2], [20, 21, 2]])
        self.assertEqual(result['decode_tokens'], 2)


def bf(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def as_float(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


@unittest.skipUnless(os.getenv('NANO_CUDA') == '1', 'set NANO_CUDA=1 on the GPU')
class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cls.module = native.kernels(cp)

    def setUp(self):
        self.rng = np.random.default_rng(42)

    def rand(self, *shape):
        return self.rng.standard_normal(shape, dtype=np.float32)

    def run_kernel(self, name, grid, threads, *args):
        args = tuple(np.int32(a) if isinstance(a, int) else a for a in args)
        self.module.get_function(name)(grid, (threads,), args)

    def test_int8(self):
        cp = self.cp
        w = bf(self.rand(73, 3072))
        w[0] = 0
        q, s = cp.empty(w.shape, cp.int8), cp.empty(len(w), cp.float32)
        self.run_kernel('pack8', (len(w),), 256, cp.asarray(w), q, s, w.shape[1])
        scale = np.abs(as_float(w)).max(axis=1) / 127
        scale[0] = 1
        np.testing.assert_allclose(s.get(), scale, rtol=2e-7)
        ref = np.rint(as_float(w) / scale[:, None])
        np.testing.assert_array_equal(q.get(), ref)
        for b in (1, 2, 4):
            x = self.rand(b, w.shape[1])
            out = cp.empty((b, len(w)), cp.float32)
            self.run_kernel(f'qdense{b}', (19,), 128, q, s, cp.asarray(x), out, len(w), w.shape[1], 0)
            np.testing.assert_allclose(out.get(), (x @ ref.T) * scale, rtol=2e-5, atol=1e-4)

    def test_dense_graph(self):
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            for b in (1, 2, 4):
                w, x = bf(self.rand(72, 3072)), self.rand(b, 3072)
                dw, dx, dy = cp.asarray(w), cp.asarray(x), cp.empty((b, 72), cp.float32)
                fn = self.module.get_function(f'dense{b}')
                stream.synchronize()
                stream.begin_capture()
                fn((18,), (128,), (dw, dx, dy, np.int32(72), np.int32(3072), np.int32(0)))
                graph = stream.end_capture()
                graph.launch()
                np.testing.assert_allclose(dy.get(), x @ as_float(w).T, rtol=2e-5, atol=1e-4)

    def test_expert(self):
        cp = self.cp
        levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
        ids = np.array([2, 0, 1]*6+[1, 0], np.int32)
        for first, n in [(True, 768), (False, 4096)]:
            m = 16
            w = self.rng.integers(0, 256, (3, m, n//2), np.uint8)
            scale = self.rng.integers(119, 124, (3, m, n//32), np.uint8)
            x = self.rand(2 if first else 20, n)
            out = cp.empty((20, m), cp.float32)
            self.run_kernel('expert', (m//4, 20), 128, cp.asarray(w), cp.asarray(scale), cp.asarray(ids),
                            cp.asarray(x), out, m, n, first)
            codes = np.stack([w & 15, w >> 4], -1).reshape(3, m, n)
            vals = levels[codes & 7] * np.where(codes < 8, 1., -1.)
            vals *= np.exp2(scale.astype(float)-127).repeat(32, axis=2)
            expected = np.array([vals[idx] @ x[j//10 if first else j] for j, idx in enumerate(ids)])
            if first:
                expected = np.maximum(16*np.tanh(expected/16), 0)**2
            np.testing.assert_allclose(out.get(), expected, rtol=3e-5, atol=2e-5)

    @unittest.skipUnless(os.getenv('NANO_MODEL'), 'set NANO_MODEL for a real first-shard test')
    def test_first_shard_expert(self):
        import json
        cp = self.cp
        root = native.Path(os.environ['NANO_MODEL'])
        with next(root.glob('consolidated-00001-*.safetensors')).open('rb') as f:
            h = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
            base = f.tell()

            def read(name):
                entry = h['layers.12.experts.0.' + name]
                lo, hi = entry['data_offsets']
                f.seek(base+lo)
                return np.frombuffer(f.read(hi-lo), np.uint8).reshape(entry['shape'])

            x = self.rand(1, 768)
            dx = cp.asarray(x)
            for i, key in enumerate(('w1', 'w2')):
                w, sc = read(key + '.weight'), read(key + '.weight_scale')
                m, n = len(w), w.shape[1]*2
                dy = cp.empty((1, m), cp.float32)
                self.run_kernel('expert', (m//4, 1), 128, cp.asarray(w), cp.asarray(sc),
                                cp.zeros(1, cp.int32), dx, dy, m, n, i == 0)
                codes = np.stack([w & 15, w >> 4], -1).reshape(m, n)
                levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float64)
                vals = levels[codes & 7] * np.where(codes < 8, 1., -1.)
                vals *= np.exp2(sc.astype(float)-127).repeat(32, axis=1)
                x = x @ vals.T
                if i == 0:
                    x = np.maximum(16*np.tanh(x/16), 0)**2
                np.testing.assert_allclose(dy.get(), x, rtol=3e-5, atol=2e-5)
                dx = dy

    def test_gdp_sequence(self):
        cp = self.cp
        h = 48
        state = self.rand(h, 64, 128).astype(float)
        ds = cp.asarray(state, cp.float32)
        A, dt, gain = bf(self.rand(24)), bf(self.rand(24)), bf(self.rand(24, 64))
        histories = [np.zeros((n, 3), np.float32) for n in (h*128, h*3*128, h*3*64)]
        filters = [bf(self.rand(len(a)//2, 4)) for a in histories]
        gpu_hist = [cp.asarray(a) for a in histories]
        for _ in range(4):
            cpu, gpu = [], []
            for i, (hist, filt) in enumerate(zip(histories, filters)):
                x = self.rand(len(hist))
                dx = cp.asarray(x)
                self.run_kernel('conv', (len(hist)//256, 2), 128, dx, cp.asarray(filt), gpu_hist[i], i != 2)
                window = np.column_stack((hist, x))
                hist[:] = window[:, 1:]
                y = (window * np.tile(as_float(filt), (2, 1))).sum(-1)
                y = (y/(1 + np.exp(-y))).reshape(-1, 128 if i < 2 else 64)
                if i < 2:
                    y /= np.sqrt((y*y).sum(-1, keepdims=True) + 1e-6)
                np.testing.assert_allclose(dx.get(), y.ravel(), rtol=1e-5, atol=2e-6)
                cpu.append(y.astype(float))
                gpu.append(dx)
            q, k, v = cpu
            beta, decay, gate = self.rand(h, 3), self.rand(h), self.rand(h, 64)
            out = cp.empty((h, 64), cp.float32)
            self.run_kernel('gdp', (16, h), 128, *gpu, cp.asarray(beta), cp.asarray(decay), cp.asarray(A),
                            cp.asarray(dt), ds, cp.asarray(gate), out)
            self.run_kernel('gated_norm', (h,), 64, out, cp.asarray(gain))
            log_g = -np.exp(np.tile(as_float(A), 2))*np.logaddexp(0, decay+np.tile(as_float(dt), 2))
            state *= np.exp(log_g)[:, None, None]
            for u in range(3):
                key = k[u::3]
                err = v[u::3] - np.einsum('hvk,hk->hv', state, key)
                state += (err/(1+np.exp(-beta[:, u:u+1])))[:, :, None]*key[:, None, :]
            y = np.einsum('hvk,hk->hv', state, q)/np.sqrt(128)*gate/(1+np.exp(-gate))
            y = y/np.sqrt((y*y).mean(-1, keepdims=True)+1e-5)*np.tile(as_float(gain), (2, 1))
            np.testing.assert_allclose(ds.get(), state, atol=4e-6, rtol=2e-5)
            np.testing.assert_allclose(out.get(), y, atol=3e-5, rtol=3e-5)

    def test_mqa(self):
        cp = self.cp
        n = 301
        q, cache = self.rand(2, 16, 256), self.rand(2, n, 512)
        dc = cp.asarray(cache)
        out = cp.empty(q.shape, cp.float32)
        for i in [0, 13, n-1]:
            pos = cp.asarray([i, i], cp.int32)
            cache[:, i] = self.rand(2, 512)
            self.run_kernel('append_rows', (2,), 256, cp.asarray(cache[:, i, :256].copy()),
                            cp.asarray(cache[:, i, 256:].copy()), dc, pos, n)
            self.run_kernel('attend_rows', (32,), 256, cp.asarray(q), dc, pos, n, out)
            score = q @ cache[:, :i+1, :256].transpose(0, 2, 1)/16
            prob = np.exp(score - score.max(-1, keepdims=True))
            expected = (prob/prob.sum(-1, keepdims=True)) @ cache[:, :i+1, 256:]
            np.testing.assert_allclose(out.get(), expected, rtol=1e-5, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
