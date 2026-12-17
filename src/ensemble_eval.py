"""Ensemble of stacks: average the ranker probabilities of several configurations (evaluate.py --tag ...) and score it
exactly like a single configuration (same CV folds, nested thresholds; holdout thresholds from train OOF).

usage: python ensemble_eval.py DATA WORK NAME TAG1 TAG2 [...]
"""
import os, sys
import numpy as np
import pandas as pd
import pipeline as P

DATA, W, NAME, TAGS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
tr, va = P.load(DATA, 'train'), P.load(DATA, 'val')
ctr = pd.read_pickle(os.path.join(W, 'cand_train.pkl'))
cva = pd.read_pickle(os.path.join(W, 'cand_val.pkl'))

# holdout (if every configuration saved its holdout scores)
if all(os.path.exists(os.path.join(W, f'train_oof_{t}.npy')) for t in TAGS):
    oof = np.mean([np.load(os.path.join(W, f'train_oof_{t}.npy')) for t in TAGS], axis=0)
    sva = np.mean([np.load(os.path.join(W, f'val_score_{t}.npy')) for t in TAGS], axis=0)
    thr = P.tune_thr(tr, ctr, oof)
    P.report('train OOF', tr, P.decide(tr, ctr, oof, thr)[0])
    P.report('VAL (holdout)', va, P.decide(va, cva, sva, thr)[0])

# CV over train+val with nested thresholds
full = pd.concat([tr, va], ignore_index=True)
cf = pd.concat([ctr, cva.assign(d=cva.d + len(tr))], ignore_index=True)
oof = np.mean([np.load(os.path.join(W, f'cv_oof_{t}.npy')) for t in TAGS], axis=0)
pred = np.array(['NONE'] * len(full), dtype=object)
for tr_idx, te_idx in P.kfold_dialogs(len(full), seed=1):
    sub_tr = P.remap(cf, tr_idx)
    thr_k = P.tune_thr(full.iloc[tr_idx].reset_index(drop=True), sub_tr, oof[sub_tr._row.values])
    sub_te = P.remap(cf, te_idx)
    pred[te_idx] = P.decide(full.iloc[te_idx].reset_index(drop=True), sub_te, oof[sub_te._row.values], thr_k)[0]
P.report('CV train+val (nested thr)', full, list(pred))
full.assign(pred=pred)[['chat_id', 'vertical', 'target', 'pred']].to_csv(os.path.join(W, f'cv_pred_{NAME}.csv'), index=False)
np.save(os.path.join(W, f'cv_oof_{NAME}.npy'), oof)
