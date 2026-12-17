"""Four-row expert ablation. JSONL contains only measurements, digests and final translations."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import numpy as np
from bench_multi import first_mismatch, emit
from native import Decoder, Tekken, blocks, generate, kernels, load, quantize, read_plan
from speculate import Pair, Draft, speculative_generate


class Probe:
    def launch(self, name, grid, threads, *args):
        super().launch(name, grid, threads, *args)
        if name == 'route':
            self.routes.append(args[2])
        if name == 'expert':
            self.inputs.append(args[3].reshape(-1, args[6]))
        if name == 'expert3':
            self.expert_calls.append(self.calls[-2])  # activation pack
        if name in ('expert', 'expert3', 'paired_expert', 'pair_slots', 'slot_order'):
            self.expert_calls.append(self.calls[-1])

    def __init__(self, *args, **kwargs):
        self.inputs, self.routes, self.expert_calls, self.trace = [], [], [], []
        super().__init__(*args, **kwargs)

    def step_unchecked(self, ids, predict):
        result = super().step_unchecked(ids, predict)
        if predict and self.record:
            self.trace.append(self.cp.stack(self.routes).get())
        return result

    record = False


class Plain(Probe, Decoder):
    pass


class Joint(Probe, Pair):
    pass


def calibrate(cp, w, tok):
    model = Plain(cp, w, 1, 256)
    importance = [cp.zeros(x.shape[1], cp.float32) for x in model.inputs]
    text = 'At sunset, the boat reached the shore. 旅人走过小桥，抬头看见一轮明月。 В саду зажглись фонари. How far is the station?'
    for t in tok.encode(text):
        model.step([t], False)
        for a, x in zip(importance, model.inputs, strict=True):
            a += (x*x).mean(axis=0)
    for a in importance:
        a += a.mean()*.1
    return importance


def compress(cp, w, importance):
    fit = kernels(cp).get_function('fit3')
    keys = [p+'experts.'+k+'.weight' for _,p,f in blocks() if p == f for k in ('w1','w2')]
    for key, a in zip(keys, importance, strict=True):
        src, scale = w[key], w[key+'_scale']
        assert src.shape[-1]*2 == a.size and src.dtype == cp.uint8
        q = cp.empty(src.size//4*3, cp.uint8)
        s = cp.empty_like(scale, dtype=cp.uint16)
        fit((src.size//512,), (128,), (src,scale,a,q,s,np.int32(a.size)))
        w[key], w[key+'_scale'] = q,s
        cp.cuda.get_current_stream().synchronize()
        del src, scale
        cp.get_default_memory_pool().free_all_blocks()


def profile(cp, model):
    stream = cp.cuda.get_current_stream()
    stream.begin_capture()
    for fn, args in model.expert_calls:
        fn(*args)
    graph = stream.end_capture()
    graph.launch()
    start,end = cp.cuda.Event(),cp.cuda.Event()
    start.record()
    for _ in range(20):
        graph.launch()
    end.record()
    end.synchronize()
    counts = [np.bincount(layer.ravel()) for step in model.trace[1:] for layer in step]
    return dict(expert_ms=cp.cuda.get_elapsed_time(start,end)/20,
                slots=sum(int(a.sum()) for a in counts), unique=sum(int(np.count_nonzero(a)) for a in counts),
                pairs=sum(int((a//2).sum()) for a in counts), passes=len(model.trace)-1)


def run(cp,w,tok,mode,refs,translation,depth,margin):
    texts = (['Переведи на русский без пояснений: '+s for s in ('今天下雨了。','他推开了门。','天快亮了。','她放下了剑。')]
             if translation else [f'List the first 30 multiples of {i}, separated by commas.' for i in range(2,6)])
    prompts = list(map(tok.encode,texts))
    assert len(set(map(len,prompts))) == 1 and len(set(map(tuple,prompts))) == 4
    cap = 448 if translation else 64
    limit = cap+len(prompts[0])
    draft_w = dict(w)
    for k in ('output.weight','output.weight.scale4'):
        draft_w[k] = w[k][:65536]
    trials, rates = [], []
    cls = Joint if depth else Plain
    class Target(cls):
        pair_experts = mode == 'paired'
    for i in range(2 if translation else 4):
        model = Target(cp,w,4,limit,**({'depth':depth} if depth else {}))
        model.record = not i and not translation
        if depth:
            draft = Draft(cp,draft_w,4,limit)
        cp.cuda.get_current_stream().synchronize()
        result = (speculative_generate(model,draft,prompts,cap,margin) if depth else generate(model,prompts,cap))
        ids = result.pop('ids')
        key = translation,depth,margin
        baseline = refs.setdefault(key,ids)
        if mode == 'paired' and ids != baseline:
            raise RuntimeError('paired expert mismatch')
        if i == 0:
            warm = ids
            diag = profile(cp,model) if model.record else {}
        else:
            if ids != warm or (depth and not margin and ids != refs[mode,translation]):
                raise RuntimeError('inconsistent greedy IDs')
            trials.append([result['decode_tokens'],result['decode_s']])
            rates.append(result['decode_tok_s'])
        if depth:
            del draft
        del model
    if not depth:
        refs[mode,translation] = ids
    if translation:
        diag['answers'] = [tok.decode(r).partition('[/THINK]')[2].strip() if r[-1]==2 else None for r in ids]
    emit(experts=mode,translation=translation,depth=depth,margin=margin,trials=trials,
         median_tok_s=median(rates),first_mismatch=[first_mismatch(a,b) for a,b in zip(baseline,ids)],
         sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), **diag)


def main():
    import cupy as cp
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    args = ap.parse_args()
    tok = Tekken(args.model/'tekken.json')
    w = quantize(cp,load(cp,read_plan(args.model,True),mtp=True),int4=True)
    refs = {}
    with cp.cuda.Stream(non_blocking=True):
        for mode in ('tiled','paired','w3'):
            if mode == 'w3':
                compress(cp,w,calibrate(cp,w,tok))
            emit(experts=mode,dense_bytes=sum(a.nbytes for k,a in w.items() if not k.startswith('mtp') and
                 (a.dtype == cp.int8 or '.scale4' in k or k+'.scale4' in w or '.scale8' in k)))
            for depth,margin in ((0,0),(1,0),(2,.5)):
                run(cp,w,tok,mode,refs,False,depth,margin)
            run(cp,w,tok,mode,refs,True,0,0)


if __name__ == '__main__':
    main()
