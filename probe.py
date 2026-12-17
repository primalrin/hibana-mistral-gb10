"""Probe layer 5 with real gate tensors and synthetic hidden states."""
import argparse
import hashlib
from urllib.request import Request, urlopen

import numpy as np
from router import reference, prepare

BASE = ('https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/'
        'resolve/ebe02149e9b716be26b00563031bbeed35c69ba2/')


def tensor(shard, offset, size, digest):
    # Absolute offsets = 8 + safetensors header length + data_offsets[0].
    url = BASE + f'consolidated-{shard:05d}-of-00004.safetensors'
    span = f'{offset}-{offset + size - 1}'
    with urlopen(Request(url, headers={'Range': 'bytes=' + span}), timeout=90) as r:
        if r.status != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes {span}/'):
            raise ValueError('server did not honor the tensor range')
        data = r.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('unexpected checkpoint bytes')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true', help='also validate the CuPy kernel')
    args = parser.parse_args()
    bias = np.frombuffer(tensor(1, 95752352, 2048,
        '0f5b678334374278f1da0c3eec32dba987ce610e84b3e2a84e0970804a1b5b63'), '<f4')
    raw = tensor(2, 1093101432, 3145728,
        'ddb4e762c3acced3fdec43cdf2f92a5f61f8e9ef1850b0c3bb56fe759de19207')
    gate = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32).reshape(512, 3072)
    x = np.random.default_rng(42).standard_normal((4, 3072), dtype=np.float32)
    logits = x @ gate.T
    ids, weights = reference(logits, bias)
    np.testing.assert_allclose(weights.sum(axis=1), 3.16, rtol=2e-6)
    for row in ids:
        if len(set(row)) != 10:
            raise ValueError('duplicate expert')
    print('CPU: 4 x 10 routes; first row:', ids[0].tolist())
    if args.cuda:
        import cupy as cp
        actual, w = prepare(cp.asarray(logits), cp.asarray(bias))()
        np.testing.assert_array_equal(actual.get(), ids)
        np.testing.assert_allclose(w.get(), weights, rtol=2e-6)
        print('CUDA matches CPU')


if __name__ == '__main__':
    main()
