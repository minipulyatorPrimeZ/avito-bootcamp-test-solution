"""End-to-end pipeline: candidates -> features (+ dialog-level TF-IDF prob, + optional external scores) -> LightGBM
ranker -> best candidate per dialog -> per-vertical NONE thresholds.

Evaluation modes
  holdout : fit on train, thresholds from train OOF, score val (the official local check)
  cv      : 5-fold CV over train+val (model selection: 23.5k dialogs, less noisy than val alone)
"""
import os, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
import dialog_tfidf as DT
import cand_tfidf as CT
from features import build, make_vocab, matrix
from metric import f1_by_vertical, VERTICALS

PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=20, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8,
              deterministic=True, force_row_wise=True)
NROUND = 600


def load(data, split):
    return pd.read_csv(os.path.join(data, f'{split}.csv'), dtype=str, keep_default_na=False)


def cands(df, cache=None):
    if cache and os.path.exists(cache):
        return pd.read_pickle(cache)
    t = time.time()
    c = build(df, with_label='target' in df)
    if cache:
        c.to_pickle(cache)
    print('candidates', len(c), f'{time.time() - t:.0f}s', flush=True)
    return c


def fit(c, vocab, seed=0):
    X, names = matrix(c, vocab)
    return lgb.train(dict(PARAMS, seed=seed), lgb.Dataset(X, c.y.values), NROUND)


def predict(models, c, vocab):
    X = matrix(c, vocab)[0]
    return np.mean([m.predict(X) for m in models], axis=0)


def decide(df, c, score, thr):
    """Per dialog (row position d of df): best candidate text and its score; predict if score > thr[vertical]."""
    c = c.assign(s=score)
    best = c.sort_values('s', ascending=False).drop_duplicates('d').set_index('d')
    bt = best.text.reindex(range(len(df))).values
    bs = best.s.reindex(range(len(df))).fillna(-1).values
    out = [t if s > thr[v] else 'NONE' for t, s, v in zip(bt, bs, df.vertical)]
    return out, pd.DataFrame({'text': bt, 's': bs})


SMOOTH = 5


def tune_thr(df, c, score):
    """Per vertical, the threshold on the best candidate's score that maximises F1."""
    thr = {}
    _, best = decide(df, c, score, {v: 2 for v in VERTICALS})
    for v in VERTICALS:
        mask = (df.vertical == v).values
        tgt = df.target.values[mask]
        T = (tgt != 'NONE').sum()
        s = best.s.values[mask]
        ok = (best.text.values[mask] == tgt) & (tgt != 'NONE')
        grid = np.linspace(0.02, 0.95, 94)
        f = np.array([2 * (ok & (s > t)).sum() / ((s > t).sum() + T) for t in grid])
        # smooth the F1 curve: the arg-max of a noisy curve overfits (SMOOTH grid steps of 0.01)
        h = SMOOTH // 2
        fs = np.convolve(np.pad(f, h, mode='edge'), np.ones(2 * h + 1) / (2 * h + 1), mode='valid')
        thr[v] = float(grid[int(np.argmax(fs))])
    return thr


def add_dialog_prob(c, p):
    return c.assign(p_dlg=p[c.d.values])


USE_CAND_LR = True


def stack_features(dtr, ctr, dte, cte, return_models=False):
    """Stacked inputs of the ranker: out-of-fold on the training part, full-fit model on the other part."""
    dm = DT.DialogModel().fit(dtr)
    ctr = add_dialog_prob(ctr, DT.oof(dtr))
    cte = add_dialog_prob(cte, dm.predict(dte))
    cm = None
    if USE_CAND_LR:
        ctr = ctr.assign(p_cand=CT.oof(ctr))
        cm = CT.CandModel().fit(ctr)
        cte = cte.assign(p_cand=cm.predict(cte))
    if return_models:
        return add_relative(ctr), add_relative(cte), {'dialog': dm, 'cand': cm}
    return add_relative(ctr), add_relative(cte)


def apply_stack(models, df, c):
    """Stacked inputs for new dialogs from models fitted by stack_features(..., return_models=True)."""
    c = add_dialog_prob(c, models['dialog'].predict(df))
    if models['cand'] is not None:
        c = c.assign(p_cand=models['cand'].predict(c))
    return add_relative(c)


GROUP_FEATS = False


def add_relative(c):
    """Within-dialog view of the model scores: gap to the dialog's best candidate and rank."""
    c = c.copy()
    import re
    for col in [x for x in c.columns if x == 'p_cand' or re.fullmatch(r'ext\d+', x)]:
        g = c.groupby('d')[col]
        c[col + '_gap'] = c[col] - g.transform('max')
        c[col + '_rank'] = g.rank(ascending=False, method='min')
        c[col + '_2nd'] = g.transform(lambda z: np.sort(z.values)[-2] if len(z) > 1 else -20.0)
        if GROUP_FEATS:
            # the label belongs to the text, not to one occurrence; boundary variants share a start position
            c[col + '_txtmax'] = c.groupby(['d', 'text'])[col].transform('max')
            c[col + '_varmax'] = c.groupby(['d', 'mi', 'a'])[col].transform('max') - c[col]
    return c


def kfold_dialogs(n_dialogs, k=5, seed=0):
    return list(KFold(k, shuffle=True, random_state=seed).split(np.arange(n_dialogs)))


CACHE_DIR = None  # if set, stacked inputs of each CV fold are cached (they do not depend on the ranker settings)


def cached_stack(dtr, ctr, dte, cte, te_idx, n_c):
    import hashlib
    if not CACHE_DIR:
        return stack_features(dtr, ctr, dte, cte)
    key = hashlib.md5(np.asarray(te_idx).tobytes() + f'{len(dtr)}_{n_c}_{int(USE_CAND_LR)}_{int(ctr.y.sum())}'.encode()).hexdigest()[:16]
    path = os.path.join(CACHE_DIR, f'stack_{key}.npz')
    cols = ['p_dlg'] + (['p_cand'] if USE_CAND_LR else [])
    if os.path.exists(path):
        z = np.load(path)
        for col in cols:
            ctr[col] = z['tr_' + col]; cte[col] = z['te_' + col]
        return add_relative(ctr), add_relative(cte)
    ctr, cte = stack_features(dtr, ctr, dte, cte)
    np.savez(path, **{'tr_' + col: ctr[col].values for col in cols}, **{'te_' + col: cte[col].values for col in cols})
    return ctr, cte


def oof_scores(df, c, folds, extra=None, seeds=(0,)):
    """OOF candidate scores; the dialog TF-IDF prob is itself computed out-of-fold inside each training part."""
    oof = np.zeros(len(c))
    p_dlg = np.zeros(len(df))
    for tr_idx, te_idx in folds:
        dtr, dte = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
        ctr, cte = cached_stack(dtr, remap(c, tr_idx), dte, remap(c, te_idx), te_idx, len(c))
        p_dlg[te_idx] = cte.groupby('d').p_dlg.first().reindex(range(len(dte))).fillna(0).values
        if extra is not None:
            ctr, cte = extra(ctr, tr_idx), extra(cte, te_idx)
        vocab = make_vocab(ctr)
        models = [fit(ctr, vocab, s) for s in seeds]
        oof[cte['_row'].values] = predict(models, cte, vocab)
    return oof, p_dlg


def remap(c, idx):
    """Candidates of dialogs idx, with d renumbered to positions inside idx; _row keeps the original row."""
    pos = -np.ones(max(int(c.d.max()), int(np.max(idx))) + 1, dtype=int)
    pos[idx] = np.arange(len(idx))
    sub = c[pos[c.d.values] >= 0].copy()
    sub['_row'] = sub.index.values
    sub['d'] = pos[sub.d.values]
    return sub.reset_index(drop=True)


def report(name, df, pred):
    r = f1_by_vertical(df.vertical, df.target, pred)
    print(f'{name:28s} macro {r["macro"]:.4f} | ' + ' '.join(f'{v} {r[v]:.4f}' for v in VERTICALS), flush=True)
    return r
