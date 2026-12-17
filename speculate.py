"""Recursive Nano MTP draft with joint verification and per-row prefix commit."""
import time
import numpy as np
from native import Decoder, kernels


class Pair(Decoder):
    def __init__(self, cp, weights, batch, limit, dp4a=False, *, depth=1):
        if depth not in (1, 2, 3):
            raise ValueError('expected 1 to 3 proposals')
        self.depth = depth
        self.steps = depth + 1
        self.rows = batch
        self.mask = cp.zeros(batch, cp.int32)
        self.commits = []
        super().__init__(cp, weights, batch, limit, steps=self.steps, dp4a=dp4a)
        stream = cp.cuda.get_current_stream()
        stream.begin_capture()
        for fn, args in self.commits:
            fn(*args)
        self.commit = stream.end_capture()

    def launch(self, name, grid, threads, *args):
        # Dense and expert layers see all time steps together. Only recurrent
        # operations must serialize; keep the prefix state until verification.
        if name not in ('conv', 'gdp'):
            return super().launch(name, grid, threads, *args)
        b = self.rows
        state_i = 2 if name == 'conv' else 7
        state = args[state_i].reshape(self.steps, b, -1)
        width = state.shape[2]
        for t in range(self.steps):
            part = list(args)
            for i in ([0] if name == 'conv' else [0, 1, 2, 3, 4, 8, 9]):
                part[i] = args[i][t*b:(t+1)*b]
            part[state_i] = state[t]
            if t:
                super().launch('copy_rows', ((width+255)//256, b), 256, state[t-1], state[t], width)
            super().launch(name, (grid[0], grid[1]//self.steps), threads, *part)
        super().launch('commit_rows', ((width+255)//256, b), 256, state, self.mask, width)
        self.commits.append(self.calls.pop())

    def mqa(self, qkv, limit):
        b = self.rows
        q, k, v = qkv
        cache = self.cp.empty((b, limit*512), self.cp.float32)
        y = self.temp(4096)
        for start in range(0, self.batch, b):
            self.launch('append_rows', (b,), 256, k[start:], v[start:], cache, self.pos[start:], limit)
            self.launch('attend_rows', (b*16,), 256, q[start:], cache, self.pos[start:], limit, y[start:])
        return y

    def step(self, ids, predict):
        raise TypeError('use speculative_generate for paired state')

    def verify(self, ids, proposal, positions, predict=True):
        if positions.min() < 0 or positions.max()+1 >= self.remaining:
            raise ValueError('paired cache exhausted')
        # Padded suffixes may reuse the last slot only after all useful
        # positions have attended. They are never committed to a live row.
        pos = positions + np.arange(self.steps, dtype=np.int32)[:, None]
        self.pos.set(np.minimum(pos, self.remaining-1).astype(np.int32).ravel())
        return Decoder.step_unchecked(self, np.concatenate((ids, np.ravel(proposal))), predict)

    def close(self, margin):
        n = self.depth*self.rows
        ok = self.cp.empty(n, self.cp.int32)
        self.module.get_function('close_rank')((n,), (256,),
            (self.logits, self.ids[self.rows:], ok, np.float32(margin)))
        return ok.get().reshape(self.depth, self.rows)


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


def verify_prefix(results, guesses, target, cap, close=None):
    """Consume only a contiguous prefix and a bonus or correction per live row."""
    depth, b = guesses.shape
    accepted = np.zeros(b, np.int32)
    eligible = np.zeros(depth, np.int32)
    soft = 0
    for i, row in enumerate(results):
        if row[-1] == 2 or len(row) >= cap:
            continue
        for j in range(depth+1):
            best = int(target[j, i])
            if j == depth or len(row)+1 == cap or best == 2:
                row.append(best)
                break
            eligible[j] += 1
            guess = int(guesses[j, i])
            if best != guess:
                if close is None or min(best, guess) < 1000 or not close[j, i]:
                    row.append(best)
                    break
                soft += 1
            row.append(guess)
            accepted[i] += 1
    return accepted, eligible, soft


def append_verified(results, proposal, target, cap):
    return verify_prefix(results, np.asarray(proposal)[None, :], np.reshape(target, (2,-1)), cap)[0]


def speculative_generate(model, draft, prompts, tokens, margin=0.0):
    b, depth = model.rows, model.depth
    n = len(prompts[0])
    if not n or n+tokens > min(model.remaining, draft.remaining) or tokens < 1 or len(prompts) != b:
        raise ValueError('invalid generation dimensions')
    if not np.isfinite(margin) or not 0 <= margin <= np.finfo(np.float32).max:
        raise ValueError('invalid logit margin')
    positions = np.zeros(b, np.int32)
    start = time.perf_counter()
    for j, row in enumerate(zip(*prompts, strict=True)):
        ids = np.asarray(row, np.int32)
        if j:
            draft.propose(ids, model.hidden[:b], positions-1, False)
        best = model.verify(ids, np.tile(ids, depth), positions, j == n-1)
        positions += 1
    first = time.perf_counter()
    results = [[int(t)] for t in best[:b]]
    source = model.hidden[:b]
    attempts = rounds = soft = 0
    accepted = np.zeros(depth, np.int64)
    eligible = np.zeros(depth, np.int64)
    while True:
        live = np.array([r[-1] != 2 and len(r) < tokens for r in results])
        if not live.any():
            break
        positions[~live] = 1
        ids = np.array([r[-1] for r in results], np.int32)
        guesses = np.empty((depth,b), np.int32)
        for j in range(depth):
            guesses[j] = draft.propose(ids if not j else guesses[j-1], source if not j else draft.hidden,
                                       positions-1+j)
        target = model.verify(ids, guesses, positions).reshape(depth+1,b)
        mask, reached, changed = verify_prefix(results, guesses, target, tokens,
                                                model.close(margin) if margin else None)
        eligible += reached
        accepted += (mask > np.arange(depth)[:, None]).sum(axis=1)
        soft += changed
        attempts += int(live.sum())
        rounds += 1
        if mask.any():
            model.mask.set(mask)
            model.commit.launch()
            # Repair draft KV with true target features. Shorter rows will
            # overwrite their rejected suffix before it can be attended to.
            for j in range(int(mask.max())):
                draft.propose(guesses[j], model.hidden[j*b:(j+1)*b],
                              np.minimum(positions+j, draft.remaining-1), False)
            source = model.hidden[model.mask*b + model.cp.arange(b)]
        else:
            source = model.hidden[:b]
        positions += 1 + mask
    model.cp.cuda.get_current_stream().synchronize()
    elapsed = time.perf_counter()-first
    count = sum(len(r)-1 for r in results)
    return dict(prompt_tokens_per_row=n, prefill_to_first_s=first-start, decode_s=elapsed,
                decode_tokens=count, decode_tok_s=count/elapsed if count else None, ids=results,
                rounds=rounds, live_proposals=attempts, extra_tokens=int(accepted.sum()),
                accepted_by_depth=accepted.tolist(), eligible_by_depth=eligible.tolist(),
                soft_tokens=soft, depth=depth, margin=margin)
