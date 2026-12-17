"""One weight load, fresh recurrent state per trial, distinct rows, no HTTP."""
import argparse
import json
from pathlib import Path
import statistics

from native import Decoder, Tekken, generate, load, read_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--int8', action='store_true')
    args = parser.parse_args()
    tok = Tekken(args.model / 'tekken.json')
    texts = [f'List the first 30 multiples of {i}, separated by commas.' for i in range(2, 6)]
    prompts = [tok.encode(text) for text in texts]
    if len(set(map(len, prompts))) != 1:
        parser.error('unexpected tokenizer: prompt lengths differ')
    limit = len(prompts[0]) + args.tokens
    if args.tokens < 2 or limit > 2048 or args.runs < 1:
        parser.error('need >=2 tokens, <=2048 total per row and >=1 run')
    import cupy as cp
    weights = load(cp, read_plan(args.model), args.int8)
    cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Stream(non_blocking=True) as stream:
        for b in (1, 2, 4):
            rates = []
            for i in range(args.runs + 1):
                decoder = Decoder(cp, weights, b, limit, graph=not args.eager)
                stream.synchronize()
                result = generate(decoder, prompts[:b], args.tokens)
                if not result['decode_tokens']:
                    raise RuntimeError('no tokens after prefill')
                if i:
                    rates.append(result['decode_tok_s'])
                result.update(batch=b, trial=i, warmup=i == 0, graph=not args.eager, int8=args.int8,
                              prompts=texts[:b], text=[tok.decode(r) for r in result['ids']])
                print(json.dumps(result), flush=True)
                del decoder
            print(json.dumps(dict(batch=b, median_decode_tok_s=statistics.median(rates))), flush=True)


if __name__ == '__main__':
    main()
