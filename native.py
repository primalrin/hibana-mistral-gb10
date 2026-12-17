"""Short-context greedy text decoder for the consolidated Nano MXFP4 checkpoint."""
import argparse
import base64
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

PATTERN = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'


class Tekken:
    """Use the checkpoint byte ranks and split pattern, without executing model code."""
    def __init__(self, path):
        import regex
        t = json.loads(path.read_bytes())
        self.split = regex.compile(t['config']['pattern'])
        self.offset = t['config']['default_num_special_tokens']
        self.ranks = {base64.b64decode(v['token_bytes']): v['rank'] for v in t['vocab']
                      if v['rank'] < 262144 - self.offset}
        self.words = {rank + self.offset: word for word, rank in self.ranks.items()}
        self.words.update({v['rank']: v['token_str'].encode() for v in t['special_tokens']})
        if [self.words[i] for i in range(1, 5)] != [b'<s>', b'</s>', b'[INST]', b'[/INST]']:
            raise ValueError('unexpected Tekken special tokens')

    def encode(self, text, raw=False):
        ids = [1] if raw else [1, 3]
        for match in self.split.finditer(text):
            data = match.group().encode()
            if data in self.ranks:
                ids.append(self.offset + self.ranks[data])
                continue
            parts = [data[i:i+1] for i in range(len(data))]
            while len(parts) > 1:
                rank, i = min((self.ranks.get(a+b, math.inf), i)
                              for i, (a, b) in enumerate(zip(parts, parts[1:])))
                if rank == math.inf:
                    break
                parts[i:i+2] = [parts[i] + parts[i+1]]
            ids.extend(self.offset + self.ranks[p] for p in parts)
        return ids if raw else ids + [4]

    def decode(self, ids):
        return b''.join(self.words.get(i, f'<{i}>'.encode()) for i in ids if i != 2).decode(errors='replace')


def blocks():
    for i, kind in enumerate(PATTERN):
        if kind in 'M*':
            ff = PATTERN[i+1:i+2]
            # In this release E tensors share the mixer prefix. Dense FFNs do not.
            yield kind, f'layers.{i}.', f'layers.{i+1}.' if ff == '-' else f'layers.{i}.' if ff == 'E' else None


def layout(mtp=False):
    """GPU allocations; grouped expert arrays are ordered by numeric ID, not file offset."""
    spec = {}

    def bf(name, *shape):
        spec[name] = ('BF16', shape)

    def connection(p, name):
        bf(p + name + '_norm.weight', 3072)
        c = p + name + '_connection.'
        for suffix in ('reader.read_logit', 'writer.write_logit', 'writer.discount.retention_logit'):
            bf(c + suffix, 3)

    bf('tok_embeddings.weight', 262144, 3072)
    bf('output.weight', 262144, 3072)
    bf('norm.weight', 3072)
    bf('wide_residual_readout.read_logit', 3)
    for kind, p, f in blocks():
        connection(p, 'attention')
        a = p + 'attention.'
        widths = (3072, 9216, 4608) if kind == 'M' else (4096, 256, 256)
        for key, width in zip('qkv', widths):
            bf(a + 'w' + key + '.weight', width, 3072)
            if kind == 'M':
                bf(a + key + '_conv1d.weight', width, 4)
        bf(a + 'wo.weight', 3072, 1536 if kind == 'M' else 4096)
        if kind == 'M':
            for key, n in [('wo_gate', 1536), ('w_beta', 72), ('w_decay', 24)]:
                bf(a + key + '.weight', n, 3072)
            bf(a + 'decay.A_log', 24)
            bf(a + 'decay.dt_bias', 24)
            bf(a + 'o_norm.weight', 1536)
        if f is None:
            continue
        connection(f, 'ffn')
        moe = f == p
        name, hidden = ('shared_experts.', 4096) if moe else ('ffn.ffn.', 12288)
        bf(f + name + 'w1.weight', hidden, 3072)
        bf(f + name + 'w2.weight', 3072, hidden)
        if moe:
            bf(f + 'shortcut_moe_reader.read_logit', 3)
            bf(f + 'shortcut_moe_pre_norm.weight', 3072)
            bf(f + 'gate.weight', 512, 3072)
            spec[f + 'router_biases'] = ('F32', (512,))
            bf(f + 'routed_expert_down_proj.weight', 768, 3072)
            bf(f + 'routed_expert_norm.weight', 768)
            bf(f + 'routed_expert_up_proj.weight', 3072, 768)
            for key, m, n in [('w1', 4096, 768), ('w2', 768, 4096)]:
                base = f + 'experts.' + key + '.weight'
                spec[base] = ('U8', (512, m, n//2))
                spec[base + '_scale'] = ('U8', (512, m, n//32))
    if mtp:
        for k, value in list(spec.items()):
            if k.startswith('layers.5.') and '_connection.' not in k and 'shortcut_moe_reader' not in k:
                spec[k.replace('layers.5.', 'mtp_layers.0.')] = value
        for norm in ('mtp_norm', 'mtp_norm_h', 'mtp_norm_e'):
            bf(norm + '.weight', 3072)
        bf('mtp_linear.weight', 3072, 6144)
    return spec


def read_plan(root, mtp=False):
    config = json.loads((root / 'params.json').read_bytes())
    if config['hybrid_layer_pattern'] != PATTERN or config['dsa']['topk'] != 2048:
        raise ValueError('expected Nano with 2048-token DSA top-k')
    spec = layout(mtp)
    wanted = {}
    for name, (dtype, shape) in spec.items():
        if '.experts.' in name:
            for i in range(512):
                key = name.replace('.experts.', f'.experts.{i}.')
                wanted[key] = (name, dtype, shape[1:], i)
        else:
            wanted[name] = (name, dtype, shape, 0)
    plan = []
    for path in sorted(root.glob('consolidated-*.safetensors')):
        with path.open('rb') as file:
            size = int.from_bytes(file.read(8), 'little')
            if not 0 < size < 100_000_000:
                raise ValueError(f'bad header in {path}')
            header = json.loads(file.read(size))
        total = path.stat().st_size
        copies = []
        for key, entry in header.items():
            if key not in wanted:
                continue
            name, dtype, shape, i = wanted.pop(key)
            lo, hi = entry['data_offsets']
            length = math.prod(shape) * {'BF16': 2, 'F32': 4, 'U8': 1}[dtype]
            if (entry['dtype'] != dtype or tuple(entry['shape']) != shape or hi-lo != length
                    or lo < 0 or 8+size+hi > total):
                raise ValueError(f'invalid tensor {key}: {entry}; wanted {dtype} {shape}')
            copies.append((8+size+lo, name, i*length, length))
        plan.append((path, sorted(copies)))
    if wanted:
        raise ValueError(f'missing {len(wanted)} tensors, first: {next(iter(wanted))}')
    return plan


def load(cp, plan, int8=False, mtp=False):
    # Use one bounded CPU staging area, not a second model-sized host copy on UMA.
    types = {'BF16': cp.uint16, 'U8': cp.uint8, 'F32': cp.float32}
    weights = {k: cp.empty(shape, types[t]) for k, (t, shape) in layout(mtp).items()}
    buf = np.empty(16 << 20, np.uint8)
    for path, copies in plan:
        print(f'Loading {path.name}', file=sys.stderr, flush=True)
        with path.open('rb', buffering=0) as file:
            for offset, name, start, length in copies:
                file.seek(offset)
                for j in range(0, length, len(buf)):
                    n = min(length-j, len(buf))
                    if file.readinto(buf[:n]) != n:
                        raise EOFError(path)
                    cp.cuda.runtime.memcpy(weights[name].data.ptr + start+j, buf.ctypes.data, n,
                                           cp.cuda.runtime.memcpyHostToDevice)
    return quantize(cp, weights) if int8 else weights


def quantize(cp, weights, int4=False):
    pack = kernels(cp).get_function('pack8')
    for key in list(weights):
        w = weights[key]
        if w.ndim != 2 or w.shape[1] < 768 or w.dtype != cp.uint16 or key == 'tok_embeddings.weight':
            continue
        rows, cols = w.shape
        if int4 and cols % 512 == 0 and rows >= 1024:
            q = cp.empty((rows, cols//2), cp.uint8)
            scale = cp.empty((rows, cols//64), cp.float32)
            kernels(cp).get_function('pack4')((w.size//256,), (128,), (w, q, scale))
            weights[key] = q
            weights[key + '.scale4'] = scale
            continue
        q = cp.empty(w.shape, cp.int8)
        scale = cp.empty(rows, cp.float32)
        pack((rows,), (256,), (w, q, scale, np.int32(cols)))
        weights[key] = q
        weights[key + '.scale8'] = scale
    cp.cuda.get_current_stream().synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    return weights


def kernels(cp):
    base = Path(__file__).parent
    return cp.RawModule(code='\n'.join((base / p).read_text() for p in ('native.cu', 'route.cu')))


class Decoder:
    """Compile a fixed-address launch list. Graphs and eager mode use the same list."""
    pair_experts = False
    sort_w3 = False

    def __init__(self, cp, weights, batch, limit, graph=True, *, steps=1, dp4a=False):
        if batch not in (1, 2, 4) or not 1 <= limit <= 2048:
            raise ValueError('unsupported batch or sequence length')
        self.cp, self.batch, self.w = cp, batch, weights
        self.dp4a = dp4a
        if steps != 1:
            batch *= steps
            self.batch = batch
        self.remaining = limit
        self.module = kernels(cp)
        self.calls = []
        self.pos = cp.zeros(batch, cp.int32)
        self.ids = cp.empty(batch, cp.int32)
        self.s = self.temp(9216)
        self.launch('embed', (12, batch), 256, weights['tok_embeddings.weight'], self.ids, self.s)
        for kind, p, f in blocks():
            x = self.read(p + 'attention')
            routed = self.moe(p) if p == f else None
            a = p + 'attention.'
            qkv = [self.dense(a + 'w' + key, x) for key in 'qkv']
            y = self.gdp(a, qkv, x) if kind == 'M' else self.mqa(qkv, limit)
            self.write(p + 'attention', self.dense(a + 'wo', y))
            if f:
                x = self.read(f + 'ffn')
                mlp = f + ('shared_experts.' if p == f else 'ffn.ffn.')
                y = self.dense(mlp + 'w1', x, True)
                self.write(f + 'ffn', self.dense(mlp + 'w2', y), routed)
        x = self.norm('wide_residual_readout.read_logit', 'norm.weight')
        self.hidden = x
        if steps == 1:
            self.launch('advance', (1,), batch, self.pos)
        self.logits = self.dense('output', x)
        self.head = self.calls.pop()  # No need to unembed intermediate prompt tokens.
        self.capture(graph)

    def capture(self, graph):
        cp = self.cp
        self.graph = None
        if graph:
            stream = cp.cuda.get_current_stream()
            stream.synchronize()
            stream.begin_capture()
            self.trunk()
            self.graph = stream.end_capture()

    def temp(self, width):
        return self.cp.empty((self.batch, width), self.cp.float32)

    def launch(self, name, grid, threads, *args):
        args = tuple(np.int32(a) if isinstance(a, int) else a for a in args)
        self.calls.append((self.module.get_function(name), (grid, (threads,), args)))

    def dense(self, name, x, activate=False):
        w = self.w[name + '.weight']
        rows, cols = w.shape
        nib = w.dtype == self.cp.uint8
        if nib:
            cols *= 2
        if x.shape != (self.batch, cols):
            raise ValueError(name)
        out = self.temp(rows)
        if nib or (self.dp4a and w.dtype == self.cp.int8 and cols % 512 == 0):
            q = self.cp.empty(x.shape, self.cp.int8)
            scales = self.temp(cols//128)
            self.launch('pack_x', (x.size//512,), 128, x, q, scales)
            op, suffix = ('nib', '.weight.scale4') if nib else ('dots', '.weight.scale8')
            self.launch(f'{op}{self.batch}', ((rows+3)//4,), 128, w,
                        self.w[name + suffix], q, scales, out, rows, cols, activate)
        elif w.dtype == self.cp.int8:
            self.launch(f'qdense{self.batch}', ((rows+3)//4,), 128, w,
                        self.w[name + '.weight.scale8'], x, out, rows, cols, activate)
        else:
            self.launch(f'dense{self.batch}', ((rows+3)//4,), 128, w, x, out, rows, cols, activate)
        return out

    def norm(self, logit, gain):
        out = self.temp(3072)
        self.launch('wide_read', (self.batch,), 256, self.s, self.w[logit], self.w[gain], out)
        return out

    def read(self, name):
        return self.norm(name + '_connection.reader.read_logit', name + '_norm.weight')

    def write(self, name, y, extra=None):
        p = name + '_connection.writer.'
        self.launch('wide_write', (12, self.batch), 256, self.s, self.w[p + 'write_logit'],
                    self.w[p + 'discount.retention_logit'], y, y if extra is None else extra, extra is not None)

    def moe(self, p, shortcut=None):
        if shortcut is None:
            shortcut = self.norm(p + 'shortcut_moe_reader.read_logit', p + 'shortcut_moe_pre_norm.weight')
        logits = self.dense(p + 'gate', shortcut)
        ids = self.cp.empty((self.batch, 10), self.cp.int32)
        weights = self.temp(10)
        self.launch('route', (self.batch,), 32, logits, self.w[p + 'router_biases'], ids, weights)
        if self.pair_experts:
            partners = self.cp.empty_like(ids)
            self.launch('pair_slots', (1,), ids.size, ids, partners)
        order = ids
        if self.sort_w3:
            order = self.cp.empty_like(ids)
            self.launch('slot_order', (1,), ids.size, ids, order)
        x = self.dense(p + 'routed_expert_down_proj', shortcut)
        for key, m, n in [('w1', 4096, 768), ('w2', 768, 4096)]:
            w = p + 'experts.' + key + '.weight'
            out = self.temp(m*10)
            tile = 16 if self.batch >= 2 else m//4
            op, extra = ('paired_expert', (partners,)) if self.pair_experts else ('expert', ())
            if self.w[w + '_scale'].dtype == self.cp.uint16:
                q = self.cp.empty(x.shape, self.cp.int8)
                scales = self.temp(x.shape[1]//128)
                self.launch('pack_x', (x.size//256,), 64, x, q, scales)
                x, op, extra = q, 'expert3', (scales, self.w[w].size//3, order, self.sort_w3)
            self.launch(op, (tile, self.batch*10, m//(4*tile)), 128, self.w[w], self.w[w + '_scale'],
                        ids, x, out, m, n, key == 'w1', *extra)
            x = out
        mixed = self.temp(768)
        self.launch('mix', (self.batch,), 768, x, weights, self.w[p + 'routed_expert_norm.weight'], mixed)
        return self.dense(p + 'routed_expert_up_proj', mixed)

    def gdp(self, a, qkv, x):
        for key, z in zip('qkv', qkv):
            history = self.cp.zeros((z.size, 3), self.cp.float32)
            self.launch('conv', (z.shape[1]//128, self.batch), 128, z, self.w[a + key + '_conv1d.weight'],
                        history, key != 'v')
        state = self.cp.zeros((self.batch*24, 64, 128), self.cp.float32)
        y = self.temp(1536)
        self.launch('gdp', (16, self.batch*24), 128, *qkv, self.dense(a + 'w_beta', x),
                    self.dense(a + 'w_decay', x), self.w[a + 'decay.A_log'], self.w[a + 'decay.dt_bias'],
                    state, self.dense(a + 'wo_gate', x), y)
        self.launch('gated_norm', (self.batch*24,), 64, y, self.w[a + 'o_norm.weight'])
        return y

    def mqa(self, qkv, limit):
        q, k, v = qkv
        cache = self.temp(limit*512)
        y = self.temp(4096)
        self.launch('append_rows', (self.batch,), 256, k, v, cache, self.pos, limit)
        self.launch('attend_rows', (self.batch*16,), 256, q, cache, self.pos, limit, y)
        return y

    def trunk(self):
        for kernel, args in self.calls:
            kernel(*args)

    def step(self, ids, predict):
        if self.remaining <= 0:
            raise ValueError('KV cache exhausted')
        self.remaining -= 1
        return self.step_unchecked(ids, predict)

    def step_unchecked(self, ids, predict):
        ids = np.asarray(ids, dtype=np.int32)
        if ids.shape != (self.batch,) or ids.min() < 0 or ids.max() >= len(self.w['tok_embeddings.weight']):
            raise ValueError('invalid token IDs')
        self.ids.set(ids)
        if self.graph is not None:
            self.graph.launch()
        else:
            self.trunk()
        if predict:
            kernel, args = self.head
            kernel(*args)
            best = self.logits.argmax(axis=1).get()
            if not self.cp.isfinite(self.logits).all().item():
                raise FloatingPointError('non-finite logits')
            return best


def generate(model, prompts, tokens):
    start = time.perf_counter()
    n = len(prompts[0])
    for i, row in enumerate(zip(*prompts, strict=True)):
        ids = model.step(row, i == n-1)
    first = time.perf_counter()
    results = [[int(t)] for t in ids]
    for _ in range(tokens-1):
        if all(r[-1] == 2 for r in results):
            break
        ids = model.step(ids, True)
        for r, token in zip(results, ids):
            if r[-1] != 2:
                r.append(int(token))
    elapsed = time.perf_counter()-first
    count = sum(len(r)-1 for r in results)
    return dict(prompt_tokens_per_row=n, prefill_to_first_s=first-start, decode_s=elapsed,
                decode_tokens=count, decode_tok_s=count/elapsed if count else None, ids=results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model', type=Path)
    ap.add_argument('--prompt', action='append', required=True, help='repeat for distinct equal-length rows')
    ap.add_argument('--batch', type=int, choices=[1, 2, 4], default=1)
    ap.add_argument('--tokens', type=int, default=32)
    ap.add_argument('--raw', action='store_true', help='BOS + text instead of BOS [INST] text [/INST]')
    ap.add_argument('--eager', action='store_true', help='disable CUDA graph capture')
    ap.add_argument('--check', action='store_true', help='validate tensor metadata and show prompt IDs only')
    ap.add_argument('--int8', action='store_true', help='lossy rowwise INT8 dense weights')
    ap.add_argument('--int4', action='store_true', help='experimental mixed W4A8 and INT8 dense layers')
    ap.add_argument('--mtp', action='store_true', help='enable greedy speculative verification')
    ap.add_argument('--depth', type=int, choices=[1,2,3], default=1)
    ap.add_argument('--margin', type=float, default=0., help='opt in to approximate top-3 acceptance by logit gap')
    args = ap.parse_args()
    if not math.isfinite(args.margin) or args.margin < 0 or (not args.mtp and (args.depth != 1 or args.margin)):
        ap.error('depth and nonnegative finite margin require --mtp')
    if args.int4 and args.int8 or args.mtp and (args.eager or not (args.int8 or args.int4)):
        ap.error('choose one weight format; MTP requires graphs and --int8 or --int4')
    tok = Tekken(args.model / 'tekken.json')
    texts = args.prompt * args.batch if len(args.prompt) == 1 else args.prompt
    prompts = [tok.encode(text, args.raw) for text in texts]
    lengths = [len(row) for row in prompts]
    if len(prompts) != args.batch or len(set(lengths)) != 1:
        ap.error(f'need {args.batch} equal-length rows; token counts {lengths}')
    limit = lengths[0]+args.tokens
    if args.tokens < 1 or limit > 2048:
        ap.error('need >= 1 output token and <= 2048 total tokens per sequence')
    plan = read_plan(args.model, args.mtp)
    if args.check:
        print(json.dumps(dict(tensors=sum(len(c) for _, c in plan), prompts=prompts)))
        return
    import cupy as cp
    weights = load(cp, plan, args.int8, mtp=args.mtp)
    if args.int4:
        quantize(cp, weights, int4=True)
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True):
        if args.mtp:
            from speculate import Pair, Draft, speculative_generate
            model = Pair(cp, weights, args.batch, limit, depth=args.depth)
            draft = Draft(cp, weights, args.batch, limit)
            result = speculative_generate(model, draft, prompts, args.tokens, margin=args.margin)
        else:
            model = Decoder(cp, weights, args.batch, limit, graph=not args.eager)
            result = generate(model, prompts, args.tokens)
        result.update(mtp=args.mtp, int4=args.int4)
        result.update(batch=args.batch, graph=not args.eager, int8=args.int8, text=[tok.decode(r) for r in result['ids']])
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
