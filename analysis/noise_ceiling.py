"""Where the remaining errors come from: label noise, confident errors, the F1/2 rule for the `NONE` threshold, and a
rough ceiling of macro-F1. Every number of the README sections «Проверка на test» and «Потолок: шум разметки» is
printed here.

Reads train.csv / val.csv, the candidate tables of stage1.py and the CV files of `evaluate.py --cv --tag TAG`
(work/cv_pred_TAG.csv, work/cv_oof_TAG.npy). Prints aggregates only; --show also prints the sampled dialogs that the
review below is about (for reading locally - dialogs are not part of the repository).

usage: python analysis/noise_ceiling.py DATA WORK [TAG] [--vs OTHER_TAG] [--show]
                                        [--test OLD_ANSWER NEW_ANSWER [--stepik VERTICAL OLD_F1 NEW_F1]]
       TAG: final after run_all.sh (C8 in the author's work folder); --vs: compare the answers with another
       composition, e.g. the previous one (L_xlmr after `analysis/ladder.sh ... xlmr`, C5 in the author's folder);
       --test: how two answer files for test.csv differ; --stepik: the F1 of one vertical that Stepik reported for
       them (Services 0.807 0.783 for C5 and C8) - which counts of prices are consistent with both
"""
import argparse, json, os, random, re
import numpy as np
import pandas as pd

V = ['Goods', 'Transport', 'Realty', 'Services']

# Review of 29 CV errors of the final model, sampled below with a fixed seed (random within error groups, so the
# sample is mostly «Услуги»). One category per sampled dialog, in the order the sample is drawn:
#   label   - the reference contradicts the task rule or the labelling of similar dialogs
#   model   - a genuine model error (the reference is right, the model could have got it)
#   disputed- both answers are defensible
#   unclear - cannot be judged from the dialog
REVIEW = [
    'model',     # 0  a phone model number taken for a price (the client sells to a buy-back service)
    'model',     # 1  a joke with a huge sum, no offer
    'label',     # 2  the buyer asks whether it can be done for the seller's lower price - an offer, labelled NONE
    'label',     # 3  "can you do it today for X?" - a direct offer, labelled NONE
    'model',     # 4  the buyer repeats the seller's price in surprise - not an offer
    'label',     # 5  the buyer names the sum he would pay for a car on instalments, labelled NONE
    'label',     # 6  budget "from X to Y" in an order form, labelled NONE
    'model',     # 7  the "buyer" offers his own service at a price - not a purchase
    'label',     # 8  buy-back: the client's selling price; such dialogs are labelled either way
    'label',     # 9  the reference is a number written only by the seller
    'disputed',  # 10 "X would be expensive" - the reference takes X as the maximum
    'disputed',  # 11 the seller's earlier price quoted with a request for a discount
    'model',     # 12 "will it cost X?" (the listed price) - acceptance, missed
    'label',     # 13 buy-back: the client's asking price
    'label',     # 14 the reference cuts the currency word in the middle (like "руб" of "рублях")
    'disputed',  # 15 "if it is X, I refuse" - the reference takes X as the maximum
    'label',     # 16 buy-back
    'disputed',  # 17 boundary: the price with "per square metre" or without
    'label',     # 18 buy-back
    'label',     # 19 buy-back
    'label',     # 20 "is bargaining possible? X" - an offer, labelled NONE
    'label',     # 21 "offer the owner X in cash" - an offer, labelled NONE
    'label',     # 22 "can we agree on X a month?" - an offer, labelled NONE
    'model',     # 23 budget range "A-B": the upper bound missed
    'model',     # 24 "X л" (лям) - this form is not among the candidates
    'disputed',  # 25 a conditional offer whose condition the seller refuses
    'disputed',  # 26 the buyer's offer against a market price he quotes
    'label',     # 27 the trailing dot of "р." - labelled both ways in the data
    'disputed',  # 28 the same sum written twice in different forms ("6000" and "6")
]
PLAN = [('Services', 'FP', 9), ('Services', 'FN', 7), ('Services', 'WRONG', 4),
        ('Realty', 'FP', 3), ('Realty', 'FN', 3), ('Goods', 'WRONG', 3)]


def kind(pred, target):
    if pred == target:
        return 'OK'
    if target == 'NONE':
        return 'FP'      # a price where the reference is NONE
    if pred == 'NONE':
        return 'FN'      # NONE where the reference is a price
    return 'WRONG'       # another price or other boundaries of the same price


def f1(C, P, T):
    return 2 * C / (P + T) if P + T else 1.0


def norm_payload(p):
    return ' | '.join(('B:' if not m.get('side') else 'S:') + re.sub(r'\s+', ' ', str(m.get('text', '')).lower()).strip()
                      for m in json.loads(p))


def test_diff(data, old_path, new_path, stepik):
    te = pd.read_csv(os.path.join(data, 'test.csv'), dtype=str, keep_default_na=False)
    old = pd.read_csv(old_path, dtype=str, keep_default_na=False)
    new = pd.read_csv(new_path, dtype=str, keep_default_na=False)
    assert (old.chat_id.values == te.chat_id.values).all() and (new.chat_id.values == te.chat_id.values).all()
    o, n, vt = old.target_price.values, new.target_price.values, te.vertical.values
    print(f'== test: {os.path.basename(new_path)} against {os.path.basename(old_path)}: {(o != n).sum()} of {len(te)} '
          f'dialogs differ')
    for v in V:
        m = vt == v
        add, rem = m & (o == 'NONE') & (n != 'NONE'), m & (o != 'NONE') & (n == 'NONE')
        oth = m & (o != n) & (o != 'NONE') & (n != 'NONE')
        print(f'  {v:10s} dialogs {m.sum():4d}, prices {(o[m] != "NONE").sum()} -> {(n[m] != "NONE").sum()}; '
              f'NONE->price {add.sum()}, price->NONE {rem.sum()}, other price {oth.sum()}')
    if stepik:
        v, f_old, f_new = stepik[0], float(stepik[1]), float(stepik[2])
        m = vt == v
        P_old, P_new = (o[m] != 'NONE').sum(), (n[m] != 'NONE').sum()
        added = (m & (o == 'NONE') & (n != 'NONE')).sum()
        assert (m & (o != n)).sum() == added, 'only answers added in this vertical are handled'
        print(f'  {v}: reported F1 {f_old} -> {f_new}; T reference prices, C right answers of the old file, '
              f'k right among the {added} added - all solutions (F1 rounded to 3 digits):')
        for T in range(1, m.sum() + 1):
            for C in range(0, P_old + 1):
                if abs(f1(C, P_old, T) - f_old) <= 5e-4:
                    for k in range(0, added + 1):
                        if abs(f1(C + k, P_new, T) - f_new) <= 5e-4:
                            print(f'    T {T} ({T / m.sum():.3f} of the dialogs), C {C}, k {k}; one more wrong answer '
                                  f'costs {f1(C, P_old + 1, T) - f1(C, P_old, T):+.4f} F1')
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('work'); ap.add_argument('tag', nargs='?', default='final')
    ap.add_argument('--vs', default=None); ap.add_argument('--show', action='store_true')
    ap.add_argument('--test', nargs=2, default=None); ap.add_argument('--stepik', nargs=3, default=None)
    a = ap.parse_args()
    if a.test:
        test_diff(a.data, *a.test, a.stepik)
    tr = pd.read_csv(os.path.join(a.data, 'train.csv'), dtype=str, keep_default_na=False)
    va = pd.read_csv(os.path.join(a.data, 'val.csv'), dtype=str, keep_default_na=False)
    full = pd.concat([tr, va], ignore_index=True)
    origin = np.r_[np.full(len(tr), 'train'), np.full(len(va), 'val')]
    cp = pd.read_csv(os.path.join(a.work, f'cv_pred_{a.tag}.csv'), dtype=str, keep_default_na=False)
    assert (cp.chat_id.values == full.chat_id.values).all() and (cp.target.values == full.target.values).all()
    ctr = pd.read_pickle(os.path.join(a.work, 'cand_train.pkl'))
    cva = pd.read_pickle(os.path.join(a.work, 'cand_val.pkl'))
    cf = pd.concat([ctr, cva.assign(d=cva.d + len(tr))], ignore_index=True)
    oof = np.load(os.path.join(a.work, f'cv_oof_{a.tag}.npy'))
    assert len(oof) == len(cf)
    best = cf.assign(s=oof).sort_values('s', ascending=False).drop_duplicates('d').set_index('d')
    top = best.text.reindex(range(len(full))).values
    s = best.s.reindex(range(len(full))).fillna(-1).values       # score of the best candidate (ranker probability)
    tgt, pred, vert = full.target.values, cp.pred.values, full.vertical.values
    ok = (top == tgt) & (tgt != 'NONE')                            # the best candidate is exactly the reference
    kinds = np.array([kind(p, t) for p, t in zip(pred, tgt)])
    err = kinds != 'OK'

    print(f'== CV out-of-fold, {a.tag}: {len(full)} dialogs, {err.sum()} errors')
    print('\n-- share of dialogs with a price: reference vs answers (nested thresholds), by origin of the dialog')
    for v in V:
        line = []
        for o in ('train', 'val'):
            m = (vert == v) & (origin == o)
            line.append(f'{o} {m.sum()}: reference {np.mean(tgt[m] != "NONE"):.3f}, answers {np.mean(pred[m] != "NONE"):.3f}')
        print(f'  {v:10s}', ' | '.join(line))

    print('\n-- «Услуги»: precision of the best candidate by score band (share exactly right), by origin')
    sv = vert == 'Services'
    for lo, hi in [(0.02, 0.05), (0.05, 0.10), (0.07, 0.16), (0.10, 0.16), (0.16, 0.25), (0.25, 0.4), (0.4, 0.6),
                   (0.6, 0.8), (0.8, 0.9), (0.9, 1.01), (0.05, 0.9)]:
        out = []
        for o in ('train', 'val', None):
            m = sv & (s > lo) & (s <= hi) & ((origin == o) if o else True)
            out.append(f'{o or "all"} {ok[m].sum()}/{m.sum()}' + (f' ({ok[m].mean():.2f})' if m.sum() else ''))
        print(f'  ({lo:.2f}, {hi:.2f}]  ' + '  '.join(out))

    print('\n-- «Услуги»: F1 by the NONE threshold on the same scores (all dialogs of the vertical)')
    T = (tgt[sv] != 'NONE').sum()
    grid = [0.03, 0.05, 0.06, 0.07, 0.08, 0.10, 0.13, 0.16, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50]
    print('  ' + '  '.join(f'{t:.2f}:{f1((ok[sv] & (s[sv] > t)).sum(), (s[sv] > t).sum(), T):.4f}' for t in grid))
    Fs = f1(((pred == tgt) & (tgt != 'NONE') & sv).sum(), ((pred != 'NONE') & sv).sum(), T)
    print(f'  F1 of the answers {Fs:.4f}: an extra answer pays off only if P(exactly right) > F1/2 = {Fs / 2:.3f}')
    band = sv & (s > 0.07) & (s <= 0.16)
    ps = {'score band (0.07, 0.16]': ok[band].mean()}

    if a.vs:
        cq = pd.read_csv(os.path.join(a.work, f'cv_pred_{a.vs}.csv'), dtype=str, keep_default_na=False)
        assert (cq.chat_id.values == full.chat_id.values).all()
        print(f'\n-- answers of {a.tag} against {a.vs}: dialogs where {a.vs} says NONE and {a.tag} gives a price')
        for v in V:
            m = (vert == v) & (cq.pred.values == 'NONE') & (pred != 'NONE')
            print(f'  {v:10s} {m.sum():3d}, right {(m & (pred == tgt)).sum():3d}')
            if v == 'Services':
                ps[f'answers added to {a.vs}'] = (m & (pred == tgt)).sum() / m.sum()
    print('\n-- «Услуги»: chance that at most 1 of 6 such answers is right')
    for name, p in ps.items():
        print(f'  {name}: p = {p:.3f}, P(at most 1 of 6) = {(1 - p) ** 6 + 6 * p * (1 - p) ** 5:.3f}')

    print('\n-- identical dialogs (same messages, sides and texts up to case and spaces) in train+val')
    key = full.payload.map(norm_payload)
    g = full.assign(key=key).groupby('key').target.agg(['size', 'nunique'])
    dup = g[g['size'] > 1]
    print(f'  groups {len(dup)}, dialogs in them {int(dup["size"].sum())}, groups with different references '
          f'{int((dup["nunique"] > 1).sum())}')

    print('\n-- confident answers (best score >= 0.9)')
    conf = s >= 0.9
    print(f'  errors among them: {int((conf & err).sum())} of {err.sum()} errors')
    for v in V:
        m = conf & (vert == v)
        print(f'  {v:10s} answers {m.sum():5d}, right {np.mean(pred[m] == tgt[m]):.3f}')

    # the reviewed sample: random within error groups, fixed seed
    random.seed(7)
    rows = []
    for v, k, n in PLAN:
        idx = list(np.where((vert == v) & (kinds == k))[0])
        rows += [(v, k, i) for i in random.sample(idx, min(n, len(idx)))]
    print(f'\n-- review of {len(rows)} sampled errors: '
          + ', '.join(f'{v} {k} {n}' for v, k, n in PLAN))
    if REVIEW is not None:
        assert len(REVIEW) == len(rows)
        cnt = pd.Series(REVIEW).value_counts()
        print('  ' + ', '.join(f'{c} {cnt.get(c, 0)}' for c in ('label', 'model', 'disputed', 'unclear')))
        sc = np.array([s[i] for _, _, i in rows])
        rv = np.array(REVIEW)
        print('  best score of the model errors:', np.round(np.sort(sc[rv == 'model']), 2).tolist())
        # rough ceiling: the same share f of every error kind is fixed in every vertical, the rest stays
        # (fixing an extra price removes an answer, fixing a missed one adds a right answer, fixing another price or
        # other boundaries turns a wrong answer into a right one)
        def macro_f1(f):
            res = []
            for v in V:
                m = vert == v
                T_, P_ = (tgt[m] != 'NONE').sum(), (pred[m] != 'NONE').sum()
                C_ = ((pred == tgt) & (tgt != 'NONE') & m).sum()
                E, M, W = [((kinds == k) & m).sum() for k in ('FP', 'FN', 'WRONG')]
                res.append(f1(C_ + f * (M + W), P_ - f * E + f * M, T_))
            return np.mean(res)
        print(f'  macro-F1 now {macro_f1(0):.4f}')
        for name, fixable in [('model + unclear', ('model', 'unclear')),
                              ('model + unclear + disputed', ('model', 'unclear', 'disputed'))]:
            f = np.isin(rv, fixable).mean()
            print(f'  if the share {f:.2f} of errors ({name}) were fixed: macro-F1 {macro_f1(f):.4f}')
    if a.show:
        for j, (v, k, i) in enumerate(rows):
            print(f'\n#### {j:2d} {v} {k}  reference={tgt[i]!r}  answer={pred[i]!r}  best={top[i]!r} s={s[i]:.2f}'
                  + (f'  review={REVIEW[j]}' if REVIEW is not None else ''))
            for m in json.loads(full.payload.values[i])[-14:]:
                t = re.sub(r'\s+', ' ', str(m.get('text', ''))).strip()
                print(('  B: ' if not m.get('side') else '  S: ') + (t if len(t) <= 240 else t[:240] + '…'))


if __name__ == '__main__':
    main()
