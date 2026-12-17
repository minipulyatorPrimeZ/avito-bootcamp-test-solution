"""Re-assemble ext_<tag>_*.npy from the fold files of a finished bert_ranker.py run (no GPU, no re-encoding).

usage: python assemble_ext.py WORK TAG [--folds 5] [--prune 0.001]
"""
import argparse, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('work'); ap.add_argument('tag')
ap.add_argument('--folds', type=int, default=5); ap.add_argument('--prune', type=float, default=0.0)
args = ap.parse_args()
W, d = args.work, os.path.join(args.work, f'bert_{args.tag}')
n_tr = len(pd.read_pickle(os.path.join(W, 'cand_train.pkl')))
n_va = len(pd.read_pickle(os.path.join(W, 'cand_val.pkl')))
n_te = len(pd.read_pickle(os.path.join(W, 'cand_test.pkl')))
te_k = np.arange(n_te) if args.prune <= 0 else np.where(np.load(os.path.join(W, 'stage1_test.npy')) >= args.prune)[0]
fill = -12.0
oof = np.full(n_tr + n_va, fill)
te_folds = np.full((args.folds, n_te), fill)
seen = np.zeros(n_tr + n_va, bool)
for k in range(args.folds):
    z = np.load(os.path.join(d, f'fold{k}.npz'))
    assert len(z['test']) == len(te_k), (len(z['test']), len(te_k))
    assert not seen[z['idx']].any(), 'a candidate is out-of-fold twice'
    seen[z['idx']] = True
    oof[z['idx']] = z['oof']
    te_folds[k, te_k] = z['test']
np.save(os.path.join(W, f'ext_{args.tag}_train.npy'), oof[:n_tr])
np.save(os.path.join(W, f'ext_{args.tag}_val.npy'), oof[n_tr:])
np.save(os.path.join(W, f'ext_{args.tag}_test.npy'), te_folds.mean(0))
np.save(os.path.join(W, f'ext_{args.tag}_test_folds.npy'), te_folds)
print(args.tag, 'oof filled', round(seen.mean(), 4), 'test kept', len(te_k), 'of', n_te)
