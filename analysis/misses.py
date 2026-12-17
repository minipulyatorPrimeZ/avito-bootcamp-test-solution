import json, sys
import pandas as pd
from cands import candidates

D = sys.argv[1]
d = pd.concat([pd.read_csv(f'{D}/{s}.csv', dtype=str, keep_default_na=False) for s in ['train', 'val']])
k = 0
for _, r in d.iterrows():
    if r.target == 'NONE':
        continue
    cs = set()
    ctx = None
    for m in json.loads(r.payload):
        if m['side']:
            continue
        x = m['text']
        cs |= {x[a:b] for a, b, kk in candidates(x)}
        i = x.find(r.target)
        if i >= 0 and ctx is None:
            ctx = x[max(0, i - 25):i + len(r.target) + 25]
    if r.target not in cs and ctx:
        print(repr(r.target), '|', repr(ctx))
        k += 1
        if k > 70:
            break
