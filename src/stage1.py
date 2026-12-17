"""Stage 1: the stack without transformer scores. Saves candidate scores used to prune what the (slow) transformer
cross-encoder has to look at:
  WORK/stage1_lab.npy  - out-of-fold scores for train+val candidates (5-fold CV over train+val)
  WORK/stage1_test.npy - scores for test candidates from the model fit on train+val

usage: python stage1.py DATA WORK
"""
import os, pickle, sys
import numpy as np
import pandas as pd
import pipeline as P
from features import make_vocab

DATA, WORK = sys.argv[1], sys.argv[2]
MODELS_ONLY = '--models-only' in sys.argv[3:]  # keep existing stage1_*.npy (transformers were pruned with them)
os.makedirs(WORK, exist_ok=True)
tr, va, te = (P.load(DATA, s) for s in ('train', 'val', 'test'))
full = pd.concat([tr, va], ignore_index=True)
ctr = P.cands(tr, os.path.join(WORK, 'cand_train.pkl'))
cva = P.cands(va, os.path.join(WORK, 'cand_val.pkl'))
cte = P.cands(te, os.path.join(WORK, 'cand_test.pkl'))
cf = pd.concat([ctr, cva.assign(d=cva.d + len(tr))], ignore_index=True)
P.CACHE_DIR = os.path.join(WORK, 'stackcache'); os.makedirs(P.CACHE_DIR, exist_ok=True)
if not MODELS_ONLY:
    oof, _ = P.oof_scores(full, cf, P.kfold_dialogs(len(full), seed=1))
    np.save(os.path.join(WORK, 'stage1_lab.npy'), oof)
    thr = P.tune_thr(full, cf, oof)
    P.report('stage1 CV train+val', full, P.decide(full, cf, oof, thr)[0])
c1, c2, stack_models = P.stack_features(full, cf, te, cte, return_models=True)
vocab = make_vocab(c1)
lgb_model = P.fit(c1, vocab, 0)
s = P.predict([lgb_model], c2, vocab)
if MODELS_ONLY:
    old = np.load(os.path.join(WORK, 'stage1_test.npy'))
    print('agreement with existing stage1_test.npy at 0.001:', np.mean((old >= 0.001) == (s >= 0.001)).round(4))
else:
    np.save(os.path.join(WORK, 'stage1_test.npy'), s)
# fitted stage-1 models for predict.py (new data): its scores decide which candidates the transformers look at
os.makedirs(os.path.join(WORK, 'models'), exist_ok=True)
with open(os.path.join(WORK, 'models', 'stage1.pkl'), 'wb') as f:
    pickle.dump({'stack': stack_models, 'vocab': vocab, 'lgb': [lgb_model], 'use_cand_lr': P.USE_CAND_LR}, f)
if not MODELS_ONLY:
    for t in (0.001, 0.003):
        print(f'below {t}: lab {np.mean(oof < t):.3f} (positives lost {int(cf.y.values[oof < t].sum())}), test {np.mean(s < t):.3f}')
