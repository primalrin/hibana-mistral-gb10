"""Check timing extracts and calculate a conditional target-only bandwidth estimate."""
import json
from pathlib import Path
from statistics import median


def audit(rows):
    groups, targets = {}, {}
    dense = routes = None
    for row in rows:
        mode = row['mode']
        if 'dense_bytes' in row:
            dense = row['dense_bytes']
        if 'target_unique_per_round' in row:
            routes = row['target_unique_per_round']
        if 'trial' in row:
            batch = row['batch']
            seq = groups.setdefault((mode, batch), [])
            assert row['trial'] == len(seq)
            assert row['decode_tokens'] == 63 * batch
            assert row['decode_tok_s'] == row['decode_tokens']/row['decode_s']
            if mode in ('int4', 'int8'):
                targets.setdefault(batch, row['ids_sha256'])
            if mode in ('int4', 'int8', 'mtp'):
                assert targets[batch] == row['ids_sha256']
            if mode == 'mtp':
                assert row['live_proposals'] + row['extra_tokens'] == row['decode_tokens']
            seq.append(row)
        if 'median' in row:
            batch = row['batch']
            seq = groups[mode, batch]
            assert len(seq) == 4
            assert median(r['decode_tok_s'] for r in seq[1:]) == row['median']
            print(mode, batch, round(row['median'], 2))
            if mode == 'mtp' and batch == 4 and routes is not None:
                assert all(len(routes) == r['rounds'] for r in seq)
                traffic = dense * len(routes) + sum(routes) * 3342336
                print('target GB, projected tok/s at 273 GB/s:', traffic/1e9, 252*273e9/traffic)
    assert groups and all(len(seq) == 4 for seq in groups.values())


def audit_multi(name):
    groups, baseline = {}, {}
    for line in Path(__file__).with_name(name).read_text().splitlines():
        r = json.loads(line)
        key = r['precision'], r['batch']
        config = (*key, r['depth'], r['margin'])
        if 'trials' in r:
            rates = groups.pop(config)
            assert len(rates) == 1 + r['trials']
            assert median(rates[1:]) == r['median_decode_tok_s']
            print(name, *config, round(r['median_decode_tok_s'], 2))
            continue
        rates = groups.setdefault(config, [])
        assert r['trial'] == len(rates) and r['warmup'] == (not rates)
        count = sum(n-1 for n in r.get('lengths', [r['tokens']]*r['batch']))
        assert count == r['decode_tokens'] and count/r['decode_s'] == r['decode_tok_s']
        rates.append(r['decode_tok_s'])
        if not r['depth']:
            baseline.setdefault(key, r['ids_sha256'])
        else:
            assert count == r['live_proposals'] + sum(r['accepted_by_depth'])
            assert all(a <= e for a,e in zip(r['accepted_by_depth'], r['eligible_by_depth'], strict=True))
        if not r['margin']:
            assert baseline[key] == r['ids_sha256'] and not r.get('soft_tokens')
    assert baseline and not groups


if __name__ == '__main__':
    for filename in ('gx10-multi.jsonl', 'gx10-translation.jsonl'):
        audit_multi(filename)
    data = json.loads(Path(__file__).with_name('gx10-pair.json').read_text())
    for key, rows in data.items():
        print(key)
        audit(rows)
    for name, mode in [('q8','bf16'), ('q8','int8'), ('q4','int4')]:
        rows = [r for r in data['short/'+name] if r['mode'] == mode and 'nll' in r]
        pred = [t for r in rows for t in r['predictions']]
        if mode == 'bf16':
            ref = pred
        print(mode, len(pred), sum(x == y for x,y in zip(pred, ref, strict=True)),
              sum(r['nll'] for r in rows)/len(pred))
