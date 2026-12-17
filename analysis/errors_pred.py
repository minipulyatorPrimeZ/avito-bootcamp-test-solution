"""Error breakdown of a prediction file (cv_pred_*.csv / val_pred_*.csv) + examples.

usage: python errors_pred.py DATA PRED_CSV [kind] [n] [vertical]
kinds: extra (price for NONE), missed (NONE for price), wrong (other price), boundary (one contains the other)
"""
import json, random, sys, collections
import pandas as pd

DATA, PRED = sys.argv[1], sys.argv[2]
KIND = sys.argv[3] if len(sys.argv) > 3 else None
N = int(sys.argv[4]) if len(sys.argv) > 4 else 10
VERT = sys.argv[5] if len(sys.argv) > 5 else None
full = pd.concat([pd.read_csv(f'{DATA}/{s}.csv', dtype=str, keep_default_na=False) for s in ('train', 'val')], ignore_index=True)
pr = pd.read_csv(PRED, dtype=str, keep_default_na=False)
full = full[full.chat_id.isin(set(pr.chat_id))].drop_duplicates('chat_id').set_index('chat_id')
cnt = collections.Counter()
ex = collections.defaultdict(list)
for r in pr.itertuples():
    t, p = r.target, r.pred
    if t == p:
        continue
    if t == 'NONE':
        k = 'extra'
    elif p == 'NONE':
        k = 'missed'
    elif p in t or t in p:
        k = 'boundary'
    else:
        k = 'wrong'
    cnt[k] += 1
    cnt[(r.vertical, k)] += 1
    if VERT is None or r.vertical == VERT:
        ex[k].append(r)
for k, v in sorted(cnt.items(), key=str):
    print(k, v)
random.seed(0)
if KIND:
    for r in random.sample(ex[KIND], min(N, len(ex[KIND]))):
        print(f'===== {r.vertical} T: {r.target!r} P: {r.pred!r}')
        for m in json.loads(full.at[r.chat_id, 'payload'])[-12:]:
            print('   ', 'S' if m['side'] else 'B', m['text'][:200].replace('\n', ' '))
