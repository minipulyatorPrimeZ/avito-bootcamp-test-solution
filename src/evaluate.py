"""Local quality check (the metric is a copy of the Stepik one, see metric.py).

usage: python evaluate.py DATA_DIR WORK_DIR [--cv] [--extra WORK/ext_TAG ...] [--tag NAME]
  holdout: ranker fit on train only, thresholds from train OOF, scored on val (the official local number)
  --cv   : 5-fold CV over train+val, thresholds chosen on the other folds (nested) - the model-selection number;
           per-dialog predictions are saved to WORK/cv_pred_<tag>.csv for paired comparisons (compare.py)
"""
import argparse, json, os
import numpy as np
import pandas as pd
import pipeline as P
from features import make_vocab

ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('work')
ap.add_argument('--cv', action='store_true')
ap.add_argument('--skip-holdout', action='store_true')
ap.add_argument('--seeds', type=int, default=1)
ap.add_argument('--no-cand-lr', action='store_true')
ap.add_argument('--extra', action='append', default=[], help='prefix of external candidate scores (bert_ranker.py), repeatable')
ap.add_argument('--params', default='', help='JSON with LightGBM parameter overrides, e.g. {"num_leaves": 31}')
ap.add_argument('--rounds', type=int, default=0)
ap.add_argument('--tag', default='last')
ap.add_argument('--smooth', type=int, default=0)
ap.add_argument('--group-feats', action='store_true')
args = ap.parse_args()
os.makedirs(args.work, exist_ok=True)
seeds = tuple(range(args.seeds))
P.USE_CAND_LR = not args.no_cand_lr
P.CACHE_DIR = os.path.join(args.work, 'stackcache'); os.makedirs(P.CACHE_DIR, exist_ok=True)
if args.params:
    P.PARAMS.update(json.loads(args.params))
if args.rounds:
    P.NROUND = args.rounds
if args.smooth:
    P.SMOOTH = args.smooth
P.GROUP_FEATS = args.group_feats

tr, va = P.load(args.data, 'train'), P.load(args.data, 'val')
ctr = P.cands(tr, os.path.join(args.work, 'cand_train.pkl'))
cva = P.cands(va, os.path.join(args.work, 'cand_val.pkl'))
for i, e in enumerate(args.extra):
    ctr[f'ext{i}'] = np.load(e + '_train.npy'); cva[f'ext{i}'] = np.load(e + '_val.npy')

# ---- holdout: train -> val
if not args.skip_holdout:
    oof, _ = P.oof_scores(tr, ctr, P.kfold_dialogs(len(tr)), seeds=seeds)
    thr = P.tune_thr(tr, ctr, oof)
    P.report('train OOF', tr, P.decide(tr, ctr, oof, thr)[0])
    c1, c2 = P.stack_features(tr, ctr, va, cva)
    vocab = make_vocab(c1)
    models = [P.fit(c1, vocab, s) for s in seeds]
    sva = P.predict(models, c2, vocab)
    pred_va = P.decide(va, cva, sva, thr)[0]
    print('thresholds', {k: round(v, 2) for k, v in thr.items()})
    P.report('VAL (holdout)', va, pred_va)
    va.assign(pred=pred_va)[['chat_id', 'vertical', 'target', 'pred']].to_csv(
        os.path.join(args.work, f'val_pred_{args.tag}.csv'), index=False)
    np.save(os.path.join(args.work, f'train_oof_{args.tag}.npy'), oof)  # for ensembles of stacks (ensemble_eval.py)
    np.save(os.path.join(args.work, f'val_score_{args.tag}.npy'), sva)

# ---- CV over train+val
if args.cv:
    full = pd.concat([tr, va], ignore_index=True)
    cf = pd.concat([ctr, cva.assign(d=cva.d + len(tr))], ignore_index=True)
    folds = P.kfold_dialogs(len(full), seed=1)
    oof, _ = P.oof_scores(full, cf, folds, seeds=seeds)
    pred = np.array(['NONE'] * len(full), dtype=object)
    for tr_idx, te_idx in folds:
        sub_tr = P.remap(cf, tr_idx)
        thr_k = P.tune_thr(full.iloc[tr_idx].reset_index(drop=True), sub_tr, oof[sub_tr._row.values])
        sub_te = P.remap(cf, te_idx)
        pred[te_idx] = P.decide(full.iloc[te_idx].reset_index(drop=True), sub_te, oof[sub_te._row.values], thr_k)[0]
    P.report('CV train+val (nested thr)', full, list(pred))
    np.save(os.path.join(args.work, f'cv_oof_{args.tag}.npy'), oof)
    full.assign(pred=pred)[['chat_id', 'vertical', 'target', 'pred']].to_csv(
        os.path.join(args.work, f'cv_pred_{args.tag}.csv'), index=False)
