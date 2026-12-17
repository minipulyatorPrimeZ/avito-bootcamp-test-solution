"""Paired comparison of two prediction files (same dialogs): macro-F1 difference with a dialog bootstrap.

usage: python compare.py WORK/cv_pred_A.csv WORK/cv_pred_B.csv [n_boot]
"""
import sys
import numpy as np
import pandas as pd
from metric import VERTICALS

a = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
b = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)
assert (a.chat_id.values == b.chat_id.values).all()
nb = int(sys.argv[3]) if len(sys.argv) > 3 else 1000


def counts(df):
    t, p = df.target.values, df.pred.values
    return np.stack([(p != 'NONE'), (t != 'NONE'), (p != 'NONE') & (t != 'NONE') & (p == t)], 1).astype(float)


ca, cb = counts(a), counts(b)
vert = a.vertical.values
vid = np.array([VERTICALS.index(v) for v in vert])


def macro(c, idx):
    f = []
    for k in range(4):
        m = idx[vid[idx] == k]
        P, T, C = c[m].sum(0)
        f.append(2 * C / (P + T) if P + T else 0)
    return np.array(f)


idx = np.arange(len(a))
fa, fb = macro(ca, idx), macro(cb, idx)
rng = np.random.RandomState(0)
diffs = []
for _ in range(nb):
    s = rng.randint(0, len(a), len(a))
    diffs.append(macro(cb, s) - macro(ca, s))
diffs = np.array(diffs)
print(f'A {fa.mean():.4f}  B {fb.mean():.4f}  B-A {fb.mean() - fa.mean():+.4f} ± {diffs.mean(1).std():.4f}  '
      f'P(B>A) {np.mean(diffs.mean(1) > 0):.3f}')
for k, v in enumerate(VERTICALS):
    print(f'  {v:10s} {fa[k]:.4f} -> {fb[k]:.4f}  {fb[k] - fa[k]:+.4f} ± {diffs[:, k].std():.4f}')
print('dialogs changed:', int((a.pred.values != b.pred.values).sum()))
