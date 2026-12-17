"""CPU logits for one short Nano sequence, using only NumPy and local shards.

OPENBLAS_NUM_THREADS=2 python oracle.py MODEL --ids 1 3 4 --out logits.npy
Each row predicts the token following that prefix. This is a math cross-check
of the BF16 + MXFP4 path, not an emulation of Mistral's FP8 runtime. See
Mistral5-NemoChonk-Preview@16916ca8, mistral_large5/nvidia/{gdp,moe,mlp,
wide_residual,model}.py. Activations, cache and reductions here are FP32.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


class Shards:
    """Index offsets only. Map a row range, never a persistent whole shard."""
    def __init__(self, root):
        self.index = {}
        for path in sorted(root.glob('consolidated-*.safetensors')):
            size = path.stat().st_size
            with path.open('rb') as f:
                n = int.from_bytes(f.read(8), 'little')
                if not 0 < n <= min(size - 8, 100_000_000):
                    raise ValueError(f'bad header size: {path}')
                header = json.loads(f.read(n))
            for name, info in header.items():
                if name == '__metadata__':
                    continue
                lo, hi = info['data_offsets']
                if name in self.index or not 0 <= lo <= hi <= size - 8 - n:
                    raise ValueError(f'bad or duplicate entry: {name}')
                self.index[name] = path, 8 + n + lo, hi - lo, info['dtype'], tuple(info['shape'])
            del header

    def __call__(self, name, start=0, stop=None):
        path, offset, length, kind, shape = self.index[name]
        dtype = np.dtype({'BF16': '<u2', 'U8': 'u1', 'F32': '<f4'}[kind])
        stride = math.prod(shape[1:]) * dtype.itemsize
        stop = shape[0] if stop is None else stop
        if (stride * shape[0] != length or not 0 <= start < stop <= shape[0]
                or (stop - start) * stride > 128 << 20):
            raise ValueError(f'invalid or oversized read: {name}[{start}:{stop}]')
        data = np.memmap(path, dtype, 'r', offset + start * stride, (stop - start, *shape[1:]))
        if kind == 'BF16':
            bits = np.asarray(data, dtype=np.uint32)
            bits <<= 16
            return bits.view(np.float32)
        return np.array(data)


def linear(w, name, x, chunk=2048):
    key = name + '.weight'
    rows, cols = w.index[key][-1]
    if cols != x.shape[-1]:
        raise ValueError(f'input width mismatch: {key}')
    y = np.empty((len(x), rows), np.float32)
    for i in range(0, rows, chunk):
        y[:, i:i+chunk] = x @ w(key, i, min(i + chunk, rows)).T
    return y


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def rms(x, gain):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5) * gain


def read(w, s, reader, norm):
    return rms(sigmoid(w(reader + '.read_logit')) @ s, w(norm + '.weight'))


def write(w, s, writer, y):
    retain = 1 - .1 * sigmoid(-w(writer + '.discount.retention_logit'))
    amount = 2 * sigmoid(w(writer + '.write_logit'))
    return s * retain[:, None] + y[:, None, :] * amount[:, None]


def activate(x):
    return np.square(16 * np.tanh(np.maximum(x, 0) / 16))


def unpack(packed, scales):
    # OCP E2M1 pairs, then expand E8M0 powers of two over groups of 32.
    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    lut = np.concatenate((lut, -lut))
    out = np.empty((len(packed), packed.shape[1] * 2), np.float32)
    out[:, 0::2] = lut[packed & 15]
    out[:, 1::2] = lut[packed >> 4]
    if np.any(scales == 255):
        raise ValueError('NaN E8M0 scale')
    out.reshape(len(out), -1, 32)[:] *= np.exp2(scales.astype(np.float32) - 127)[..., None]
    return out


def route(logits, bias):
    scores = sigmoid(logits)
    ids = np.argsort(-(scores + bias), kind='stable', axis=-1)[:, :10]
    selected = np.take_along_axis(scores, ids, axis=-1)
    return ids, 3.16 * selected / selected.sum(axis=-1, keepdims=True)


def shortcut(w, p, s):
    x = read(w, s, p + 'shortcut_moe_reader', p + 'shortcut_moe_pre_norm')
    ids, weights = route(linear(w, p + 'gate', x), w(p + 'router_biases'))
    latent = linear(w, p + 'routed_expert_down_proj', x)
    mixed = np.zeros_like(latent)
    for expert in np.unique(ids):
        rows, slots = np.nonzero(ids == expert)
        z = latent[rows]
        for layer in ('w1', 'w2'):
            key = f'{p}experts.{expert}.{layer}.weight'
            z = z @ unpack(w(key), w(key + '_scale')).T
            if layer == 'w1':
                z = activate(z)
        mixed[rows] += weights[rows, slots, None] * z
    return linear(w, p + 'routed_expert_up_proj', rms(mixed, w(p + 'routed_expert_norm.weight')))


def convolve(x, kernel):
    padded = np.pad(x, ((kernel.shape[1] - 1, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape[1], axis=0)
    y = np.einsum('tck,ck->tc', windows, kernel)
    return y * sigmoid(y)


def recurrence(q, k, v, beta, decay):
    # [time, head, key, value] history reduced to one matrix per head.
    state = np.zeros((q.shape[1], q.shape[2], v.shape[-1]), np.float32)
    out = np.empty((len(q), q.shape[1], v.shape[-1]), np.float32)
    for t in range(len(q)):
        state *= decay[t, :, None, None]
        for j in range(k.shape[2]):
            key = k[t, :, j]
            error = v[t, :, j] - np.einsum('hk,hkv->hv', key, state)
            state += np.einsum('hk,hv->hkv', key, error * beta[t, :, j, None])
        out[t] = np.einsum('hk,hkv->hv', q[t], state) / math.sqrt(q.shape[-1])
    return out


def gdp(w, p, x, projections):
    q, k, v = [convolve(z, w(p + c + '_conv1d.weight')) for c, z in zip('qkv', projections)]
    q = q.reshape(-1, 24, 128)
    k = k.reshape(-1, 24, 3, 128)
    for z in (q, k):
        z /= np.sqrt((z*z).sum(axis=-1, keepdims=True) + 1e-6)
    beta = sigmoid(linear(w, p + 'w_beta', x)).reshape(-1, 24, 3)
    dt = linear(w, p + 'w_decay', x) + w(p + 'decay.dt_bias')
    decay = np.exp(-np.exp(w(p + 'decay.A_log')) * np.logaddexp(0., dt))
    y = recurrence(q, k, v.reshape(-1, 24, 3, 64), beta, decay)
    gate = linear(w, p + 'wo_gate', x).reshape(y.shape)
    return rms(y * gate * sigmoid(gate), w(p + 'o_norm.weight').reshape(24, 64)).reshape(len(x), -1)


def mqa(q, k, v):
    scores = q.reshape(len(q), -1, k.shape[-1]) @ k.T / math.sqrt(k.shape[-1])
    scores = np.where(np.tri(len(q), dtype=bool)[:, None, :], scores, -np.inf)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return (probs @ v).reshape(len(q), -1)


def forward(root, ids):
    config = json.loads((root / 'params.json').read_bytes())
    if not 1 <= len(ids) <= min(64, config['dsa']['topk']) or min(ids) < 0 or max(ids) >= config['vocab_size']:
        raise ValueError('expected 1..64 valid token IDs')
    w = Shards(root)
    x = np.concatenate([w('tok_embeddings.weight', i, i+1) for i in ids])
    s = np.repeat(x[:, None], 3, axis=1)
    pattern = config['hybrid_layer_pattern']
    for i, kind in enumerate(pattern):
        p = f'layers.{i}.'
        if kind in 'M*':
            if pattern[i+1:i+2] == 'E':
                routed = shortcut(w, p, s)  # Reads the pre-mixer streams.
            x = read(w, s, p + 'attention_connection.reader', p + 'attention_norm')
            a = p + 'attention.'
            qkv = [linear(w, a + 'w' + c, x) for c in 'qkv']
            y = gdp(w, a, x, qkv) if kind == 'M' else mqa(*qkv)
            s = write(w, s, p + 'attention_connection.writer', linear(w, a + 'wo', y))
        elif kind in '-E':
            if kind == 'E':
                p = f'layers.{i-1}.'  # MoE shares its mixer's checkpoint prefix.
            x = read(w, s, p + 'ffn_connection.reader', p + 'ffn_norm')
            f = p + ('shared_experts.' if kind == 'E' else 'ffn.ffn.')
            y = linear(w, f + 'w2', activate(linear(w, f + 'w1', x)))
            if kind == 'E':
                y += routed
            s = write(w, s, p + 'ffn_connection.writer', y)
        else:
            raise ValueError(f'unsupported layer {kind}')
    logits = linear(w, 'output', read(w, s, 'wide_residual_readout', 'norm'))
    if not np.isfinite(logits).all():
        raise FloatingPointError('non-finite logits')
    return logits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--ids', nargs='+', type=int, default=[1, 3, 4])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = forward(args.model, args.ids)
    np.save(args.out, result, allow_pickle=False)
    print(json.dumps({'shape': result.shape, 'argmax': result.argmax(axis=1).tolist()}))
