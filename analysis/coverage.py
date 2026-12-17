import json, sys, collections
import pandas as pd
from cands import candidates

D = sys.argv[1]
d = pd.concat([pd.read_csv(f'{D}/{s}.csv', dtype=str, keep_default_na=False) for s in ['train', 'val']])
n = cov = 0
ncand = []
miss = collections.Counter()
for _, r in d.iterrows():
    cs = set()
    for m in json.loads(r.payload):
        if m['side']:
            continue
        x = m['text']
        cs |= {x[a:b] for a, b, k in candidates(x)}
    ncand.append(len(cs))
    if r.target == 'NONE':
        continue
    n += 1
    if r.target in cs:
        cov += 1
    else:
        miss[r.target] += 1
print('coverage', cov, n, cov / n, 'mean cands', sum(ncand) / len(ncand))
print(miss.most_common(150))
