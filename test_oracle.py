import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import oracle


def shard(path, tensors):
    header, data = {}, bytearray()
    for key, x in tensors.items():
        start = len(data)
        if x.dtype == np.uint8:
            kind = 'U8'
            data.extend(x.tobytes())
        else:
            kind = 'BF16'
            data.extend((x.astype('<f4').view('<u4') >> 16).astype('<u2').tobytes())
        header[key] = dict(dtype=kind, shape=x.shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, 'little') + raw + data)


class OracleTests(unittest.TestCase):
    def test_file_backed_forward(self):
        # Tiny MQA + shortcut MoE with zero expert outputs. Every residual
        # stream is identical; the MQA values are the running prefix means.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'params.json').write_text(json.dumps(dict(
                dsa={'topk': 2048}, vocab_size=32, hybrid_layer_pattern='*E')))
            eye = np.eye(32, dtype=np.float32)
            shard(root / 'consolidated-1.safetensors', {
                'tok_embeddings.weight': eye, 'output.weight': eye,
                'wide_residual_readout.read_logit': np.zeros(3), 'norm.weight': np.ones(32)})
            tensors = {}
            for name in ('attention', 'ffn'):
                tensors[name + '_norm.weight'] = np.ones(32)
                for key in ('reader.read_logit', 'writer.write_logit', 'writer.discount.retention_logit'):
                    tensors[name + '_connection.' + key] = np.zeros(3)
            for key in ('q', 'k', 'v', 'o'):
                tensors['attention.w' + key + '.weight'] = eye if key in 'vo' else eye*0
            tensors.update({'shortcut_moe_reader.read_logit': np.zeros(3),
                            'shortcut_moe_pre_norm.weight': np.ones(32),
                            'router_biases': np.zeros(10), 'gate.weight': eye[:10],
                            'routed_expert_norm.weight': np.ones(32),
                            'routed_expert_up_proj.weight': eye, 'routed_expert_down_proj.weight': eye,
                            'shared_experts.w1.weight': eye*0, 'shared_experts.w2.weight': eye})
            for i in range(10):
                for key in ('w1', 'w2'):
                    base = f'experts.{i}.{key}.weight'
                    tensors[base] = np.zeros((32, 16), np.uint8)
                    tensors[base + '_scale'] = np.full((32, 1), 127, np.uint8)
            shard(root / 'consolidated-2.safetensors', {'layers.0.' + k: v for k, v in tensors.items()})
            ids = [1, 3, 4]
            y = oracle.forward(root, ids)
            x = eye[ids]
            values = 1.5*x / np.sqrt(2.25/32 + 1e-5)
            stream = .95 * (.95*x + values.cumsum(0) / np.arange(1, 4)[:, None])
            expected = 1.5*stream / np.sqrt((2.25*stream**2).mean(-1, keepdims=True) + 1e-5)
            np.testing.assert_allclose(y, expected, rtol=2e-6)
            np.testing.assert_array_equal(y[:1], oracle.forward(root, [1]))
            w = oracle.Shards(root)
            np.testing.assert_array_equal(oracle.linear(w, 'output', x, chunk=3), x)

    def test_order_and_decay(self):
        q = np.ones((2, 1, 1), np.float32)
        k = np.ones((2, 1, 3, 1), np.float32)
        v = np.array([2, 6, 8, 0, 0, 0], np.float32).reshape(k.shape)
        beta = np.full(k.shape[:-1], .5, np.float32)
        beta[1] = 0
        actual = oracle.recurrence(q, k, v, beta, np.full((2, 1), .25))
        np.testing.assert_allclose(actual.ravel(), [5.75, 5.75/4])
        x = np.arange(1, 6, dtype=np.float32)[:, None]
        filtered = np.convolve(x[:, 0], [4, 3, 2, 1])[:5]
        np.testing.assert_allclose(oracle.convolve(x, np.array([[1., 2., 3., 4.]])).ravel(),
                                   filtered / (1 + np.exp(-filtered)))

    def test_unpack_and_route(self):
        packed = np.array([[0xa1, 0xf7] * 16], np.uint8)
        actual = oracle.unpack(packed, np.array([[127, 128]], np.uint8))
        np.testing.assert_array_equal(actual[0], [.5, -1, 6, -6]*8 + [1, -2, 12, -12]*8)
        bias = np.zeros(12, np.float32)
        bias[11] = 1
        ids, weights = oracle.route(np.zeros((1, 12), np.float32), bias)
        np.testing.assert_array_equal(ids[0], [11, *range(9)])
        np.testing.assert_allclose(weights, .316)
