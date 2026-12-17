"""Measure sorted W3 and replay the same schedule with target expert products removed.
The control computes invalid logits. It is not inference; never count its tokens as throughput.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from bench_experts import Joint, calibrate, compress, emit
from native import Tekken, load, quantize, read_plan
from speculate import Draft, speculative_generate


def instrument(model, tape, replay):
    # Keep every synchronization and actual head launch. Override only returned
    # choices on the CPU to reproduce the same proposals and acceptance masks.
    def wrap(fn):
        def call(*args, **kwargs):
            value = fn(*args, **kwargs)
            if value is not None:
                if replay:
                    return next(tape)
                tape.append(value)
            return value
        return call
    model.step_unchecked = wrap(model.step_unchecked)
    if isinstance(model, Joint):
        model.close = wrap(model.close)


def measure(cp,w,tok,mode,depth,translation):
    texts = (['Переведи на русский без пояснений: '+s for s in ('今天下雨了。','他推开了门。','天快亮了。','她放下了剑。')]
             if translation else [f'List the first 30 multiples of {i}, separated by commas.' for i in range(2,6)])
    prompts = list(map(tok.encode,texts))
    cap = 448 if translation else 64
    limit = cap+len(prompts[0])
    draft_w = dict(w)
    for k in ('output.weight','output.weight.scale4'):
        draft_w[k] = w[k][:65536]
    margin = .5 if depth == 2 else 0.
    tape, times, control = [], [], []
    class Target(Joint):
        sort_w3 = mode == 'sorted'

        def capture(self, graph):
            if replay:
                skip = set(map(id,self.expert_calls))
                for _, (_,_,args) in self.expert_calls:
                    if len(args)>=8:
                        args[4].fill(0)
                self.calls = [c for c in self.calls if id(c) not in skip]
            super().capture(graph)

    for replay in ([False] if translation else [False,True]):
        for trial in range(2 if translation else 4):
            target = Target(cp,w,4,limit,depth=depth)
            draft = Draft(cp,draft_w,4,limit)
            if replay or not trial:
                events = iter(tape) if replay else tape
                instrument(target,events,replay)
                instrument(draft,events,replay)
            cp.cuda.get_current_stream().synchronize()
            result = speculative_generate(target,draft,prompts,cap,margin)
            if not replay and not trial:
                ref = result['ids']
                rounds = result['rounds']
            if ref != result['ids'] or rounds != result['rounds'] or (replay and next(events,None) is not None):
                raise RuntimeError('schedule changed')
            if trial:
                (control if replay else times).append(result['decode_s'])
            if replay or not trial:
                del target.step_unchecked, target.close, draft.step_unchecked
            del target,draft
    count = sum(len(r)-1 for r in ref)
    emit(experts=mode,depth=depth,margin=margin,translation=translation,rounds=rounds,
         decode_tokens=count,decode_s=times,median_tok_s=count/median(times),
         control_s=control,sha256=hashlib.sha256(json.dumps(ref).encode()).hexdigest(),
         answers=[tok.decode(r).partition('[/THINK]')[2].strip() if r[-1]==2 else None for r in ref] if translation else None)


def main():
    import cupy as cp
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    args = ap.parse_args()
    tok = Tekken(args.model/'tekken.json')
    w = quantize(cp,load(cp,read_plan(args.model,True),mtp=True),int4=True)
    with cp.cuda.Stream(non_blocking=True):
        for mode in ('tiled','w3','sorted'):
            if mode == 'w3':
                compress(cp,w,calibrate(cp,w,tok))
            for depth in (1,2):
                measure(cp,w,tok,mode,depth,False)
            if mode != 'w3':
                measure(cp,w,tok,mode,2,True)


if __name__ == '__main__':
    main()
