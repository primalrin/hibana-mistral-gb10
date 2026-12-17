"""Compare greedy decode with exact and optional soft MTP. JSONL mismatch indices are zero-based."""
import argparse
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
from statistics import median


def first_mismatch(expected, actual):
    return next((i for i, (x, y) in enumerate(zip_longest(expected, actual)) if x != y), None)


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model', type=Path)
    ap.add_argument('--batches', type=int, nargs='+', choices=(1, 2, 4), default=[1, 2, 4])
    ap.add_argument('--depths', type=int, nargs='+', choices=(1, 2, 3), default=[1, 2, 3])
    ap.add_argument('--tokens', type=int, default=64)
    ap.add_argument('--trials', type=int, default=3, help='measured trials after one warmup per configuration')
    ap.add_argument('--margin', type=float, default=0.0, help='positive value adds a soft run at each depth')
    ap.add_argument('--int4', action='store_true', help='mixed INT4 instead of INT8')
    ap.add_argument('--draft-vocab', type=int, default=65536)
    ap.add_argument('--translation', action='store_true', help='four short Chinese to Russian prompts; report final text')
    args = ap.parse_args()
    if args.tokens < 2 or args.trials < 1 or not 1 <= args.draft_vocab <= 262144:
        ap.error('need >=2 tokens, >=1 trial and draft vocabulary in [1, 262144]')
    if not math.isfinite(args.margin) or args.margin < 0:
        ap.error('margin must be finite and nonnegative')

    from native import Decoder, Tekken, generate, load, quantize, read_plan
    from speculate import Pair, Draft, speculative_generate
    tok = Tekken(args.model / 'tekken.json')
    texts = [f'List the first 30 multiples of {i}, separated by commas.' for i in range(2, 6)]
    if args.translation:
        texts = ['Переведи на русский без пояснений: ' + s for s in
                 ('今天下雨了。', '他推开了门。', '天快亮了。', '她放下了剑。')]
    prompts = [tok.encode(text) for text in texts]
    if len(set(map(len, prompts))) != 1 or len(set(map(tuple, prompts))) != 4:
        ap.error('expected four distinct equal-length prompts')
    limit = len(prompts[0]) + args.tokens
    if limit > 2048:
        ap.error('prompt and output must fit 2048 positions')

    import cupy as cp
    w = load(cp, read_plan(args.model, mtp=True), mtp=True)
    quantize(cp, w, int4=args.int4)
    draft_w = dict(w)
    for key in ('output.weight', 'output.weight.scale4' if args.int4 else 'output.weight.scale8'):
        draft_w[key] = w[key][:args.draft_vocab]
    configs = [(0, 0.0)] + [(d, 0.0) for d in args.depths]
    if args.margin:
        configs.extend((d, args.margin) for d in args.depths)
    with cp.cuda.Stream(non_blocking=True) as stream:
        for b in args.batches:
            baseline = None
            for depth, margin in configs:
                meta = dict(precision='int4' if args.int4 else 'int8', batch=b, tokens=args.tokens,
                            mode='soft' if margin else 'exact' if depth else 'plain', depth=depth,
                            margin=margin, draft_vocab=args.draft_vocab if depth else None)
                rates = []
                for trial in range(args.trials + 1):
                    if depth:
                        model = Pair(cp, w, b, limit, depth=depth)
                        draft = Draft(cp, draft_w, b, limit)
                        stream.synchronize()
                        result = speculative_generate(model, draft, prompts[:b], args.tokens, margin=margin)
                        del draft
                    else:
                        model = Decoder(cp, w, b, limit)
                        stream.synchronize()
                        result = generate(model, prompts[:b], args.tokens)
                    del model
                    ids = result.pop('ids')
                    if args.translation:
                        result['answers'] = [tok.decode(row).partition('[/THINK]')[2].strip()
                                             if row[-1] == 2 else None for row in ids]
                        result['lengths'] = list(map(len, ids))
                    if depth:
                        if result.pop('depth') != depth or result.pop('margin') != margin:
                            raise RuntimeError('wrong speculative configuration')
                    if len(ids) != b or not result['decode_tokens']:
                        raise RuntimeError('invalid result size or no tokens after prefill')
                    if baseline is None:
                        baseline = ids
                    mismatches = [first_mismatch(x, y) for x, y in zip(baseline, ids, strict=True)]
                    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    emit(**meta, trial=trial, warmup=trial == 0, ids_sha256=digest,
                         first_mismatch=mismatches, **result)
                    if not margin and ids != baseline:
                        raise RuntimeError(f'greedy mismatch: {meta}, trial={trial}, positions={mismatches}')
                    if trial:
                        rates.append(result['decode_tok_s'])
                emit(**meta, trials=len(rates), median_decode_tok_s=median(rates), prompts=texts[:b])


if __name__ == '__main__':
    main()
