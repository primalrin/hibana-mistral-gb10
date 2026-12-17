"""Matched Nano experiments. Emit JSONL; no rejected tokens or finished padding counted."""
import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from native import Decoder, Tekken, generate, load, quantize, read_plan
from speculate import Pair, Draft, speculative_generate


def emit(**data):
    print(json.dumps(data), flush=True)


def profile(cp, w, prompts, mode):
    class Trace(Decoder):
        def launch(self, name, *args):
            names.append(name)
            super().launch(name, *args)
    names = []
    d = Trace(cp, w, 4, 512, dp4a=mode == 'dp4a')
    groups = {'dense': [], 'expert': [], 'other': [], 'head': [d.head]}
    routes = []
    for name, call in zip(names, d.calls):
        if name == 'route':
            routes.append(call[1][2][2])
        key = 'dense' if name.startswith(('qdense', 'dots', 'nib', 'pack_x')) else 'expert' if name == 'expert' else 'other'
        groups[key].append(call)
    for row in zip(*prompts, strict=True):
        ids = d.step(row, True)
    unique = []
    for _ in range(63):
        ids = d.step(ids, True)
        unique.append(sum(len(np.unique(a)) for a in cp.stack(routes).get()))
    # Isolated replay on already populated buffers, not additive or end-to-end.
    stream = cp.cuda.get_current_stream()
    times = {}
    for key, calls in groups.items():
        stream.begin_capture()
        for fn, args in calls:
            fn(*args)
        graph = stream.end_capture()
        graph.launch()
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        for _ in range(20):
            graph.launch()
        end.record()
        end.synchronize()
        times[key] = cp.cuda.get_elapsed_time(start, end)/20
    emit(mode=mode, isolated_ms=times, unique_per_step=unique,
         dense_bytes=sum(a.nbytes for k,a in w.items() if not k.startswith('mtp') and (a.dtype == cp.int8 or '.scale4' in k or k+'.scale4' in w)))


def main():
    import cupy as cp
    ap = argparse.ArgumentParser()
    ap.add_argument('model', type=Path)
    ap.add_argument('--oracle', type=Path, required=True)
    ap.add_argument('--tokens', type=int, default=64)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--modes', nargs='+', choices=['bf16','int8','mtp','dp4a','int4'], default=['bf16','int8','mtp','dp4a'])
    ap.add_argument('--draft-vocab', type=int, default=262144, help='prefix size for draft head only')
    args = ap.parse_args()
    if 'int4' in args.modes and set(args.modes) - {'int4','mtp'}:
        ap.error('int4 requires a separate load; use --modes int4')
    tok = Tekken(args.model/'tekken.json')
    prompts = [tok.encode(f'List the first 30 multiples of {i}, separated by commas.') for i in range(2,6)]
    limit = len(prompts[0])+args.tokens
    if not 2 <= args.tokens or limit > 2048 or args.runs < 1:
        ap.error('invalid trial size')
    ref = np.load(args.oracle, allow_pickle=False)
    if ref.shape != (3,262144):
        ap.error('expected oracle for IDs 1 3 4')
    mtp = 'mtp' in args.modes
    w = load(cp, read_plan(args.model, mtp), mtp=mtp)
    if not 1 <= args.draft_vocab <= 262144:
        ap.error('invalid draft vocabulary')
    targets = {}
    with cp.cuda.Stream(non_blocking=True) as stream:
        for mode in ('bf16','int8','mtp','dp4a'):
            if mode == 'int8':
                if args.modes == ['bf16']:
                    break
                quantize(cp, w, int4='int4' in args.modes)
                if 'int4' in args.modes:
                    mode = 'int4'
            if mode not in args.modes and not (mode == 'int8' and mtp):
                continue
            dp = mode == 'dp4a'
            if mode != 'mtp':
                d = Decoder(cp,w,1,3,dp4a=dp)
                for j, t in enumerate([1,3,4]):
                    top = int(d.step([t],True)[0])
                    a, b = d.logits.get()[0].astype(float), ref[j].astype(float)
                    emit(mode=mode, position=j, top=top, reference=int(b.argmax()),
                         max_abs=float(abs(a-b).max()), rms=float(np.mean((a-b)**2)**.5),
                         cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))
                del d
                for text in ['At dawn the ferry crossed the river. Only one person was waiting on the other side.',
                             'На рассвете паром пересёк реку. На другом берегу его ждал только один человек.',
                             '天亮时，渡船过了河。对岸只有一个人在等。']:
                    seq = tok.encode(text, True)
                    d = Decoder(cp,w,1,len(seq),dp4a=dp)
                    losses, tops = [], []
                    for prev, label in zip(seq,seq[1:]):
                        tops.append(int(d.step([prev],True)[0]))
                        z = d.logits.get()[0].astype(float)
                        losses.append(float(np.log(np.exp(z-z.max()).sum())+z.max()-z[label]))
                    emit(mode=mode, passage=text, nll=sum(losses), predictions=tops)
                    del d
            if mode in ('int8','dp4a','int4'):
                profile(cp,w,prompts,mode)
            for batch in (1,2,4):
                rates = []
                for i in range(args.runs+1):
                    if mode == 'mtp':
                        draft_w = dict(w)
                        for k in ('output.weight', 'output.weight.scale4' if 'int4' in args.modes else 'output.weight.scale8'):
                            draft_w[k] = w[k][:args.draft_vocab]
                        d, draft = Pair(cp,w,batch,limit), Draft(cp,draft_w,batch,limit)
                        stream.synchronize()
                        r = speculative_generate(d,draft,prompts[:batch],args.tokens)
                        r['draft_vocab'] = args.draft_vocab
                        del draft
                    else:
                        d = Decoder(cp,w,batch,limit,dp4a=dp)
                        stream.synchronize()
                        r = generate(d,prompts[:batch],args.tokens)
                    if mode == 'mtp' and batch == 4 and i == 0:
                        # One untimed replay for the target weight traffic model.
                        class Count(Pair):
                            def launch(self, name, grid, threads, *a):
                                if name == 'route':
                                    routes.append(a[2])
                                super().launch(name, grid, threads, *a)

                            def verify(self, ids, proposal, positions, predict=True):
                                result = super().verify(ids, proposal, positions, predict)
                                if positions.max() >= len(prompts[0]):
                                    unique.append(sum(len(np.unique(a)) for a in cp.stack(routes).get()))
                                return result
                        routes, unique = [], []
                        replay = speculative_generate(Count(cp,w,batch,limit), Draft(cp,draft_w,batch,limit),
                                                      prompts, args.tokens)
                        if replay['ids'] != r['ids'] or len(unique) != r['rounds']:
                            raise RuntimeError('invalid route replay')
                        emit(mode=mode, target_unique_per_round=unique)
                    del d
                    if mode in ('int4','int8'):
                        targets.setdefault(batch,r['ids'])
                    emit(mode=mode,batch=batch,trial=i,**r)
                    if mode in ('int4','int8','mtp') and targets[batch] != r['ids']:
                        raise RuntimeError('greedy token mismatch')
                    if i:
                        rates.append(r['decode_tok_s'])
                emit(mode=mode,batch=batch,median=median(rates))
            if mode != 'mtp':
                for text in ['What is 2+2? Answer with one digit.', 'Capital of France? One word.',
                             'Переведи на русский без пояснений: 今天下雨了。']:
                    d = Decoder(cp,w,1,512,dp4a=dp)
                    row = generate(d,[tok.encode(text)],384)['ids'][0]
                    emit(mode=mode,prompt=text,eos=row[-1]==2,answer=tok.decode(row).partition('[/THINK]')[2])
                    del d


if __name__ == '__main__':
    main()
