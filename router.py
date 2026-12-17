"""Experimental FP32 score-space routing for finite inputs; no weight download."""
from pathlib import Path
import numpy as np


def reference(logits, bias, xp=np):
    scores = 1 / (1 + xp.exp(-logits))
    rank = -(scores + bias)
    order = np.argsort(rank, axis=1, kind="stable") if xp is np else xp.argsort(rank, axis=1)
    ids = order[:, :10].astype(xp.int32)
    selected = xp.take_along_axis(scores, ids, axis=1)
    total = selected.sum(axis=1, keepdims=True)
    return ids, 3.16 * (selected / xp.where(total > 0, total, 1))


def prepare(logits, bias):
    """Return a graph-capturable launch closure. Each launch reuses its outputs."""
    import cupy as cp
    for x in (logits, bias):
        if not isinstance(x, cp.ndarray) or x.dtype != cp.float32 or not x.flags.c_contiguous:
            raise TypeError('expected C-contiguous CuPy float32 arrays')
        if x.device.id != cp.cuda.runtime.getDevice():
            raise ValueError('inputs must be on the current GPU')
    if logits.ndim != 2 or not 1 <= len(logits) <= 65535 or logits.shape[1] != 512 or bias.shape != (512,):
        raise ValueError('expected [1..65535, 512] logits and [512] bias')
    kernel = cp.RawKernel(Path(__file__).with_name('route.cu').read_text(), 'route')
    ids = cp.empty((len(logits), 10), dtype=cp.int32)
    weights = cp.empty_like(ids, dtype=cp.float32)
    device = logits.device.id

    def launch():
        if cp.cuda.runtime.getDevice() != device:
            raise ValueError('GPU changed after preparation')
        kernel((len(logits),), (32,), (logits, bias, ids, weights))
        return ids, weights
    return launch


def measure(fn, cp):
    for _ in range(10):
        fn()
    start, end = cp.cuda.Event(), cp.cuda.Event()
    samples = []
    for _ in range(9):
        start.record()
        for _ in range(100):
            fn()
        end.record()
        end.synchronize()
        samples.append(cp.cuda.get_elapsed_time(start, end) * 10)
    return round(float(np.median(samples)), 3)


if __name__ == '__main__':
    import cupy as cp
    import json
    rng = np.random.default_rng(42)
    print(json.dumps(dict(gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())['name'].decode(),
                          cupy=cp.__version__, runtime=cp.cuda.runtime.runtimeGetVersion())))
    for n in (1, 2, 4, 16):
        x = rng.standard_normal((n, 512), dtype=np.float32)
        b = rng.standard_normal(512, dtype=np.float32) * np.float32(0.1)
        logits, bias = cp.asarray(x), cp.asarray(b)
        fused = prepare(logits, bias)
        for fn in (fused, lambda: reference(logits, bias, cp)):
            idx, w = fn()
            expected, weights = reference(x, b)
            np.testing.assert_array_equal(idx.get(), expected)
            np.testing.assert_allclose(w.get(), weights, rtol=2e-6)
        print(json.dumps(dict(rows=n, fused_us=measure(fused, cp),
                              eager_sort_us=measure(lambda: reference(logits, bias, cp), cp))))
