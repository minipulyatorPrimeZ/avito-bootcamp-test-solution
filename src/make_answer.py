"""Final fit on train+val and answer.csv for test.

  thresholds: 5-fold CV over train+val (OOF scores of the whole stack), per vertical
  model     : LightGBM on all labelled dialogs (several seeds), dialog TF-IDF model on all labelled dialogs

usage: python make_answer.py DATA_DIR WORK_DIR OUT_CSV [--extra WORK/ext_TAG] [--seeds 3]
"""
import argparse, csv, hashlib, os, pickle
import numpy as np
import pandas as pd
import dialog_tfidf as DT
import pipeline as P
from features import make_vocab


def hash_payload(p):
    return hashlib.sha1(p.encode('utf-8')).hexdigest()


def write_answer(te, pred, path):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator='\n')
        w.writerow(['chat_id', 'target_price'])
        for cid, p in zip(te.chat_id, pred):
            w.writerow([cid, p])


def check_answer(te, pred, path):
    """Re-read the file the way a checker would and verify everything the task statement asks for."""
    a = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8')
    assert list(a.columns) == ['chat_id', 'target_price'], a.columns
    assert len(a) == len(te), (len(a), len(te))
    assert a.chat_id.is_unique and set(a.chat_id) == set(te.chat_id), 'ids differ from test.csv'
    assert (a.chat_id.values == te.chat_id.values).all()
    assert (a.target_price != '').all(), 'empty prediction'
    assert (a.target_price.values == np.array(pred, dtype=object)).all(), 'CSV round-trip changed a value'
    for p in a.target_price:
        assert p == p.strip() and not p.endswith('?'), repr(p)
        assert p == 'NONE' or p.upper() != 'NONE'
    with open(path, 'rb') as f:
        raw = f.read()
    raw.decode('utf-8')
    assert not raw.startswith(b'\xef\xbb\xbf'), 'BOM'
    n_q = sum(1 for line in raw.decode('utf-8').splitlines()[1:] if '"' in line)
    print(f'format OK: {len(a)} rows, {(a.target_price != "NONE").sum()} prices, {n_q} quoted values')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--extra', action='append', default=[], help='prefix of external candidate scores (repeatable)')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--suffix', default='', help='save final<suffix>.pkl / test_predictions<suffix>.csv (alternative configs)')
    args = ap.parse_args()
    seeds = tuple(range(args.seeds))
    P.CACHE_DIR = os.path.join(args.work, 'stackcache'); os.makedirs(P.CACHE_DIR, exist_ok=True)
    tr, va, te = (P.load(args.data, s) for s in ('train', 'val', 'test'))
    full = pd.concat([tr, va], ignore_index=True)
    ctr = P.cands(tr, os.path.join(args.work, 'cand_train.pkl'))
    cva = P.cands(va, os.path.join(args.work, 'cand_val.pkl'))
    cte = P.cands(te, os.path.join(args.work, 'cand_test.pkl'))
    for i, e in enumerate(args.extra):
        col = f'ext{i}'
        ctr[col] = np.load(e + '_train.npy'); cva[col] = np.load(e + '_val.npy'); cte[col] = np.load(e + '_test.npy')
    cf = pd.concat([ctr, cva.assign(d=cva.d + len(tr))], ignore_index=True)
    # thresholds from CV over all labelled dialogs
    oof, _ = P.oof_scores(full, cf, P.kfold_dialogs(len(full), seed=1), seeds=seeds)
    thr = P.tune_thr(full, cf, oof)
    print('thresholds', {k: round(v, 2) for k, v in thr.items()})
    P.report('CV train+val (thr in-sample)', full, P.decide(full, cf, oof, thr)[0])
    # final model
    c1, c2, stack_models = P.stack_features(full, cf, te, cte, return_models=True)
    vocab = make_vocab(c1)
    models = [P.fit(c1, vocab, s) for s in seeds]
    # transformer scores for test: the ranker was trained on single-model out-of-fold scores, so it is applied to
    # each fold model's test scores separately and the probabilities are averaged (the mean of 5 logits is smoother
    # than any single model's and would shift the ranker's input distribution)
    per_fold = [np.load(e + '_test_folds.npy') for e in args.extra if os.path.exists(e + '_test_folds.npy')]
    if args.extra and len(per_fold) == len(args.extra):
        nf = min(len(x) for x in per_fold)
        preds = []
        for f in range(nf):
            c2f = c2.copy()
            for i, x in enumerate(per_fold):
                c2f[f'ext{i}'] = x[f]
            preds.append(P.predict(models, P.add_relative(c2f), vocab))
        s = np.mean(preds, axis=0)
        s_mean = P.predict(models, c2, vocab)
        p_mean, _ = P.decide(te, cte, s_mean, thr)
    else:
        s = P.predict(models, c2, vocab)
        p_mean = None
    pred, _ = P.decide(te, cte, s, thr)
    if p_mean is not None:
        print('test dialogs where per-fold and mean-logit scoring disagree:', sum(a != b for a, b in zip(pred, p_mean)))
    write_answer(te, pred, args.out)
    check_answer(te, pred, args.out)
    # everything predict.py needs for new dialogs
    os.makedirs(os.path.join(args.work, 'models'), exist_ok=True)
    with open(os.path.join(args.work, 'models', f'final{args.suffix}.pkl'), 'wb') as f:
        pickle.dump({'stack': stack_models, 'vocab': vocab, 'lgb': models, 'thr': thr,
                     'extra_tags': [os.path.basename(e)[len('ext_'):] for e in args.extra],
                     'use_cand_lr': P.USE_CAND_LR}, f)
    pd.DataFrame({'chat_id': te.chat_id, 'payload_hash': [hash_payload(p) for p in te.payload], 'pred': pred}).to_csv(
        os.path.join(args.work, 'models', f'test_predictions{args.suffix}.csv'), index=False)
    share = pd.Series([x != 'NONE' for x in pred]).groupby(te.vertical.values).mean().round(3).to_dict()
    print('share of dialogs with a price, test:', share,
          '| train+val:', (full.target != 'NONE').groupby(full.vertical).mean().round(3).to_dict())


if __name__ == '__main__':
    main()
