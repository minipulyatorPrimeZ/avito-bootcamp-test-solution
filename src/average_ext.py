"""Average the candidate scores of several runs of the same transformer (different seeds / fold splits) into one
feature. Out-of-fold scores stay out-of-fold: every run scores a dialog with a model that never saw it. For test, the
k-th fold model of every run is averaged, so each of the k test variants is again an average of len(runs) models.

usage: python average_ext.py WORK NEW_TAG TAG1 TAG2 [...]
Also records the composition in WORK/models/ensemble.json for predict.py (averages the full-data refits).
"""
import json, os, sys
import numpy as np

W, new, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
for part in ('train', 'val', 'test', 'test_folds'):
    arrs = [np.load(os.path.join(W, f'ext_{t}_{part}.npy')) for t in tags]
    np.save(os.path.join(W, f'ext_{new}_{part}.npy'), np.mean(arrs, axis=0))
os.makedirs(os.path.join(W, 'models'), exist_ok=True)
path = os.path.join(W, 'models', 'ensemble.json')
ens = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
ens[new] = tags
json.dump(ens, open(path, 'w', encoding='utf-8'), indent=1)
a, b = (np.load(os.path.join(W, f'ext_{t}_train.npy')) for t in tags[:2])
m = (a > -12) & (b > -12)
print(new, '=', ' + '.join(tags), '| corr of first two on scored candidates:', round(np.corrcoef(a[m], b[m])[0, 1], 4))
