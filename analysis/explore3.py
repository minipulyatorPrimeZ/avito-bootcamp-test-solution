"""How are span boundaries chosen? Look at text right after/before the target occurrence in buyer messages."""
import json, sys, re, collections
import pandas as pd

D = sys.argv[1]
d = pd.concat([pd.read_csv(f'{D}/{s}.csv', dtype=str, keep_default_na=False) for s in ['train', 'val']])
d = d[d.target != 'NONE']
after = collections.Counter()
before = collections.Counter()
ex = collections.defaultdict(list)
for _, r in d.iterrows():
    t = r.target
    for m in json.loads(r.payload):
        if m['side']:
            continue
        x = m['text']
        i = x.find(t)
        if i < 0:
            continue
        a = x[i + len(t):i + len(t) + 12]
        b = x[max(0, i - 12):i]
        ka = re.match(r'\s*(\S*)', a).group(1)[:6]
        kb = re.search(r'(\S*)\s*$', b).group(1)[-6:]
        after[ka] += 1
        before[kb] += 1
        if len(ex[ka]) < 3:
            ex[ka].append((t, x[max(0, i - 30):i + len(t) + 30]))
        break
print('AFTER', after.most_common(60))
print('BEFORE', before.most_common(60))
for k in ['т', 'тыс', 'тысяч', 'р', 'руб', 'рублей', '₽', 'к', 'млн', 'тр']:
    print(k, ex.get(k))
