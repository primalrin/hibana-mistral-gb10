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


if __name__ == '__main__':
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
