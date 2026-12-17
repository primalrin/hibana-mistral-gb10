"""One-token Nano MTP draft, two-position greedy target verification."""
import time
import numpy as np
from native import Decoder, kernels


class Pair(Decoder):
    def __init__(self, cp, weights, batch, limit, dp4a=False):
        self.rows = batch
        self.mask = cp.zeros(batch, cp.int32)
        self.commits = []
        super().__init__(cp, weights, batch, limit, paired=True, dp4a=dp4a)
        stream = cp.cuda.get_current_stream()
        stream.begin_capture()
        for fn, args in self.commits:
            fn(*args)
        self.commit = stream.end_capture()

    def launch(self, name, grid, threads, *args):
        # Dense and expert layers see both time steps together. Only recurrent
        # operations must serialize; keep the prefix state until verification.
        if name not in ('conv', 'gdp'):
            return super().launch(name, grid, threads, *args)
        b = self.rows
        state_i = 2 if name == 'conv' else 7
        state = args[state_i].reshape(2, b, -1)
        width = state.shape[2]
        for t in (0, 1):
            part = list(args)
            for i in ([0] if name == 'conv' else [0, 1, 2, 3, 4, 8, 9]):
                part[i] = args[i][t*b:(t+1)*b]
            part[state_i] = state[t]
            if t:
                for reverse in (False, True):
                    super().launch('copy_rows', ((width+255)//256, b), 256,
                                   state[int(reverse)], state[int(not reverse)], self.mask, width, not reverse)
                    if reverse:
                        self.commits.append(self.calls.pop())
            super().launch(name, (grid[0], grid[1]//2), threads, *part)

    def mqa(self, qkv, limit):
        b = self.rows
        q, k, v = qkv
        cache = self.cp.empty((b, limit*512), self.cp.float32)
        y = self.temp(4096)
        for start in (0, b):
            self.launch('append_rows', (b,), 256, k[start:], v[start:], cache, self.pos[start:], limit)
            self.launch('attend_rows', (b*16,), 256, q[start:], cache, self.pos[start:], limit, y[start:])
        return y

    def step(self, ids, predict):
        raise TypeError('use speculative_generate for paired state')

    def verify(self, ids, proposal, positions, predict=True):
        if positions.min() < 0 or positions.max()+1 >= self.remaining:
            raise ValueError('paired cache exhausted')
        self.pos.set(np.concatenate((positions, positions+1)).astype(np.int32))
        return Decoder.step_unchecked(self, np.concatenate((ids, proposal)), predict)


class Draft(Decoder):
    def __init__(self, cp, weights, batch, limit):
        self.cp, self.batch, self.w = cp, batch, weights
        self.dp4a = False
        self.remaining = limit
        self.module, self.calls = kernels(cp), []
        self.pos = cp.zeros(batch, cp.int32)
        self.ids = cp.empty(batch, cp.int32)
        self.source = self.temp(3072)
        emb = self.temp(3072)
        self.launch('embed_one', (12, batch), 256, weights['tok_embeddings.weight'], self.ids, emb)
        pair = self.temp(6144)
        self.rms(emb, 'mtp_norm_e', dst=pair)
        self.rms(self.source, 'mtp_norm_h', dst=pair[:, 3072:])
        x = self.dense('mtp_linear', pair)
        p = 'mtp_layers.0.'
        routed = self.moe(p, self.rms(x, p+'shortcut_moe_pre_norm'))
        a = self.rms(x, p+'attention_norm')
        qkv = [self.dense(p+'attention.w'+k, a) for k in 'qkv']
        att = self.dense(p+'attention.wo', self.mqa(qkv, limit))
        self.launch('add_res', (batch*12,), 256, x, att)
        f = self.rms(x, p+'ffn_norm')
        shared = self.dense(p+'shared_experts.w2', self.dense(p+'shared_experts.w1', f, True))
        self.hidden = self.rms(x, 'mtp_norm', shared, routed)
        self.logits = self.dense('output', self.hidden)
        self.head = self.calls.pop()
        self.capture(True)

    def rms(self, x, name, *adds, dst=None):
        out = self.temp(3072) if dst is None else dst
        a, b = (adds+(x, x))[:2]
        self.launch('rms_add', (self.batch,), 256, x, a, b, self.w[name+'.weight'], out,
                    len(adds), out.strides[0]//4)
        return out

    def propose(self, ids, source, pos, predict=True):
        if pos.min() < 0 or pos.max() >= self.remaining:
            raise ValueError('draft cache exhausted')
        self.source[:] = source
        self.pos.set(pos.astype(np.int32))
        return self.step_unchecked(ids, predict)


def append_verified(results, proposal, target, cap):
    b = len(results)
    accepted = np.zeros(b, np.int32)
    for i, row in enumerate(results):
        if row[-1] == 2 or len(row) >= cap:
            continue
        row.append(int(target[i]))
        if row[-1] == proposal[i] and row[-1] != 2 and len(row) < cap:
            accepted[i] = 1
            row.append(int(target[b+i]))
    return accepted


def speculative_generate(model, draft, prompts, tokens):
    b = model.rows
    n = len(prompts[0])
    if n+tokens > model.remaining or tokens < 1 or len(prompts) != b:
        raise ValueError('invalid generation dimensions')
    positions = np.zeros(b, np.int32)
    start = time.perf_counter()
    for j, row in enumerate(zip(*prompts, strict=True)):
        ids = np.asarray(row, np.int32)
        if j:
            draft.propose(ids, model.hidden[:b], positions-1, False)
        best = model.verify(ids, ids, positions, j == n-1)
        positions += 1
    first = time.perf_counter()
    results = [[int(t)] for t in best[:b]]
    source = model.hidden[:b]
    accepted = attempts = rounds = 0
    while True:
        live = np.array([r[-1] != 2 and len(r) < tokens for r in results])
        if not live.any():
            break
        positions[~live] = 1
        ids = np.array([r[-1] for r in results], np.int32)
        guess = draft.propose(ids, source, positions-1)
        target = model.verify(ids, guess, positions)
        mask = append_verified(results, guess, target, tokens)
        accepted += int(mask.sum())
        attempts += int(live.sum())
        rounds += 1
        if mask.any():
            model.mask.set(mask)
            model.commit.launch()
            # Rejected lanes overwrite this speculative draft KV next round.
            draft.propose(guess, model.hidden[:b], positions, False)
            source = model.cp.where(model.mask[:, None], model.hidden[b:], model.hidden[:b])
        else:
            source = model.hidden[:b]
        positions += 1 + mask
    model.cp.cuda.get_current_stream().synchronize()
    elapsed = time.perf_counter()-first
    count = sum(len(r)-1 for r in results)
    return dict(prompt_tokens_per_row=n, prefill_to_first_s=first-start, decode_s=elapsed,
                decode_tokens=count, decode_tok_s=count/elapsed if count else None, ids=results,
                rounds=rounds, live_proposals=attempts, extra_tokens=accepted)
