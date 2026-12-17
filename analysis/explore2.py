import json, sys, re, collections
import pandas as pd

D = sys.argv[1]
d = pd.concat([pd.read_csv(f'{D}/{s}.csv', dtype=str, keep_default_na=False) for s in ['train', 'val']])
d = d[d.target != 'NONE']
stat = collections.Counter()
nodigit = []
inseller = []
for _, r in d.iterrows():
    msgs = json.loads(r.payload)
    t = r.target
    b = [m['text'] for m in msgs if not m['side']]
    s = [m['text'] for m in msgs if m['side']]
    inb = sum(x.count(t) for x in b)
    ins = sum(x.count(t) for x in s)
    stat['inbuyer' if inb else ('inseller_only' if ins else 'nowhere')] += 1
    if inb > 1: stat['multi_occ_buyer'] += 1
    if t != t.strip(): stat['ws_edge'] += 1
    if not re.search(r'\d', t): nodigit.append(t)
    if not inb: inseller.append((t, r.payload[:300]))
print(stat, len(d))
print('no digit targets', len(nodigit), collections.Counter(nodigit).most_common(40))
print('---- not in buyer examples')
for t, p in inseller[:15]:
    print(repr(t), p)
# target shape
shapes = collections.Counter(re.sub(r'\d', '9', t) for t in d.target)
print(shapes.most_common(80))
