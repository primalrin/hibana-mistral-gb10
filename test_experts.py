import os
import unittest
import numpy as np
import native


@unittest.skipUnless(os.getenv('NANO_CUDA') == '1', 'requires CUDA')
class Experts(unittest.TestCase):
    def test_packed(self):
        import cupy as cp
        mod = native.kernels(cp)
        rng = np.random.default_rng(42)
        ids = cp.asarray([0,1,2,1,0,1,0,0,1,1,2,1,2,0,0,1,0,1,2,0], cp.int32)
        pairs = cp.empty_like(ids)
        order = cp.empty_like(ids)
        mod.get_function('pair_slots')((1,), (20,), (ids, pairs))
        for n in (768, 4096):
            m = 16
            raw = rng.integers(0, 256, (3,m,n//2), dtype=np.uint8)
            w = cp.asarray(raw)
            sc = cp.full(w.size//16, 123, cp.uint8)
            x = cp.asarray(rng.normal(size=(2 if n == 768 else 20,n)), cp.float32)
            y = cp.empty((20,m), cp.float32)
            z = cp.full_like(y, cp.nan)
            dims = tuple(map(np.int32, (m,n,n==768)))
            mod.get_function('expert')((4,20), (128,), (w,sc,ids,x,y,*dims))
            mod.get_function('paired_expert')((4,20), (128,), (w,sc,ids,x,z,*dims,pairs))
            np.testing.assert_array_equal(y.get(), z.get())
            q = cp.empty(3*w.size//4, cp.uint8)
            s = cp.empty_like(sc, dtype=cp.uint16)
            importance = cp.asarray(rng.integers(1,10,n), cp.float32)
            mod.get_function('fit3')((w.size//512,), (128,), (w,sc,importance,q,s,np.int32(n)))
            a = np.stack((raw&15, raw>>4), axis=-1).reshape(-1,32)
            v = np.array([0,.5,1,1.5,2,3,4,6])[a&7]*np.where(a&8,-1,1)
            steps = np.arange(1,9)[:,None,None]/4
            approx = np.clip(np.rint(v/steps),-3,3)*steps
            cost = (((approx-v)**2)*np.tile(importance.get(),3*m).reshape(-1,32)).sum(-1)
            ref = approx[cost.argmin(0),np.arange(len(v))].reshape(3,m,n)/16
            xi = cp.empty_like(x,dtype=cp.int8)
            xs = cp.empty(x.size//128, cp.float32)
            mod.get_function('pack_x')((x.size//256,), (64,), (x,xi,xs))
            mod.get_function('slot_order')((1,), (20,), (ids,order))
            np.testing.assert_array_equal(order.get(),np.argsort(ids.get(),kind='stable'))
            mod.get_function('expert3')((4,20), (128,), (q,s,ids,xi,z,*dims,xs,np.int32(q.size//3),order,np.int32(1)))
            inputs = (xi.get().reshape(-1,128)*xs.get()[:,None]).reshape(-1,n)
            if n == 768:
                inputs = inputs.repeat(10,axis=0)
            out = np.einsum('ijk,ik->ij',ref[ids.get()],inputs)
            if n == 768:
                out = (16*np.tanh(np.maximum(out,0)/16))**2
            np.testing.assert_allclose(z.get(),out,atol=2e-4,rtol=2e-5)


class Measurements(unittest.TestCase):
    def test_extracts(self):
        import json
        from pathlib import Path
        from statistics import median

        def rows(name):
            path = Path(__file__).with_name('gx10-'+name+'.jsonl')
            return [json.loads(line) for line in path.read_text().splitlines()]

        refs = {}
        for r in rows('experts'):
            if 'trials' not in r:
                continue
            k = r['depth'], r['translation']
            refs[r['experts'], k] = r
            self.assertAlmostEqual(median(n/t for n,t in r['trials']), r['median_tok_s'])
            if r['experts'] == 'paired':
                self.assertEqual(refs['tiled', k]['sha256'], r['sha256'])
            if r['depth'] == 1:
                self.assertEqual(refs[r['experts'], (0,False)]['sha256'], r['sha256'])
        self.assertEqual(len(refs),12)
        runs = rows('schedule')
        self.assertEqual(len(runs),8)
        for r in runs:
            self.assertAlmostEqual(r['decode_tokens']/median(r['decode_s']), r['median_tok_s'])
            if not r['translation']:
                self.assertEqual(len(r['control_s']),3)
                self.assertEqual(r['decode_tokens'],252)
                mode = 'w3' if r['experts'] == 'sorted' else r['experts']
                ref = refs[mode, (r['depth'],False)]
                self.assertEqual(ref['sha256'],r['sha256'])
                self.assertEqual(ref['passes'],r['rounds'])
