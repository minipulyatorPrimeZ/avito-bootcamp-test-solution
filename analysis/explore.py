import json, random, sys
import pandas as pd

D = sys.argv[1]
for s in ['train', 'val', 'test']:
    d = pd.read_csv(f'{D}/{s}.csv', dtype=str, keep_default_na=False)
    print(s, d.shape, list(d.columns))
    print(d.vertical.value_counts().to_dict())
    if 'target' in d:
        print('NONE share', (d.target == 'NONE').groupby(d.vertical).mean().round(3).to_dict())
d = pd.read_csv(f'{D}/train.csv', dtype=str, keep_default_na=False)
print(d.chat_id.head().tolist())
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
for i in random.sample(range(len(d)), 15):
    r = d.iloc[i]
    print('=====', r.vertical, 'TARGET:', repr(r.target))
    for m in json.loads(r.payload):
        print('  ', 'S' if m['side'] else 'B', m['text'][:200])
