"""Emoji written as escape codes. Characters outside the Basic Multilingual Plane of Unicode (most emoji) are written in
the data not as characters but as the text of their UTF-16 surrogate pairs: the twelve characters `\\uD83D\\uDE02`
instead of one emoji. The candidate regex finds «numbers» inside these codes ("83", "02"). How many dialogs and
candidates this concerns, whether the model ever answers with such a candidate and whether dialogs with codes get more
errors - every number of the README item «Эмодзи кодами» is printed here.

Reads train.csv / val.csv / test.csv, the candidate tables of stage1.py, the CV files of `evaluate.py --cv --tag TAG`
(work/cv_pred_TAG.csv, work/cv_oof_TAG.npy) and, optionally, answer files for test.csv. Prints aggregates only.

usage: python analysis/escaped_emoji.py DATA WORK [TAG ...] [--answers FILE ...]
       TAG: final after run_all.sh (C8 in the author's work folder); several tags are reported one after another, e.g.
       the previous composition too (L_xlmr after `analysis/ladder.sh ... xlmr`, C5 in the author's folder);
       --answers: answer files for test.csv (answer.csv; the author's answer_C5.csv as well)
"""
import argparse, json, os, re
import numpy as np
import pandas as pd

V = ['Goods', 'Transport', 'Realty', 'Services']
CODE = re.compile(r'\\u[0-9A-Fa-f]{4}')                                         # the six characters \uXXXX
PAIR = re.compile(r'\\u[dD][89abAB][0-9A-Fa-f]{2}\\u[dD][c-fC-F][0-9A-Fa-f]{2}')  # a high + a low surrogate
MSG_EDGES = [2, 3, 4, 6, 8, 12, 20]       # buckets of the number of messages: 1-2, 3, 4, 5-6, 7-8, 9-12, 13-20, 21+
EMO_BUCKETS = [('1', 1, 1), ('2', 2, 2), ('3-4', 3, 4), ('5+', 5, 10 ** 9)]      # emoji (code pairs) in a dialog


def code_spans(df):
    """Per dialog and message: the spans of the escape codes in the message text (after json.loads of the payload)."""
    return [[[(m.start(), m.end()) for m in CODE.finditer(x['text'])] for x in json.loads(p)] for p in df.payload]


def from_code(cand, spans):
    """A candidate comes from a code if its start lies inside an escape code of its message."""
    return np.array([any(s <= a < e for s, e in spans[d][mi])
                     for d, mi, a in zip(cand.d.values, cand.mi.values, cand.a.values)], dtype=bool)


def glued(cand, spans):
    """Starts inside a code and runs past its end: code digits glued to the text after the code ("02 500")."""
    return np.array([any(s <= a < e < a + len(t) for s, e in spans[d][mi])
                     for d, mi, a, t in zip(cand.d.values, cand.mi.values, cand.a.values, cand.text.values)], dtype=bool)


def outside_codes(payload, spans_d, text):
    """Does the text occur in a buyer message of the dialog at a position outside the escape codes?"""
    for mi, m in enumerate(json.loads(payload)):
        if m['side']:
            continue
        k = m['text'].find(text)
        while k >= 0:
            if not any(s <= k < e for s, e in spans_d[mi]):
                return True
            k = m['text'].find(text, k + 1)
    return False


def answers_from_code(cand, ic, answers):
    """Answers (prices) whose every candidate with the same text in the dialog comes from a code, and answers that are
    not among the candidates at all."""
    by = {}
    for d, t, c in zip(cand.d.values, cand.text.values, ic):
        by.setdefault((d, t), []).append(c)
    only, missing = [], []
    for d, ans in enumerate(answers):
        if ans != 'NONE':
            c = by.get((d, ans))
            if c is None:
                missing.append(d)
            elif all(c):
                only.append(d)
    return np.array(only, dtype=int), np.array(missing, dtype=int)


def f1(C, P, T):
    return 2 * C / (P + T) if P + T else 1.0


def macro_f1(pred, tgt, vert):
    res = []
    for v in V:
        m = vert == v
        res.append(f1(((pred == tgt) & (tgt != 'NONE') & m).sum(), ((pred != 'NONE') & m).sum(), (tgt[m] != 'NONE').sum()))
    return np.mean(res)


def stratified(err, grp, base, strata):
    """Error rate of the dialogs `grp` against the one expected from the dialogs `base` of the same strata
    (strata without base dialogs are left out); returns observed, expected, number of dialogs compared."""
    k = strata.max() + 1
    n1 = np.bincount(strata[grp], minlength=k); e1 = np.bincount(strata[grp], weights=err[grp], minlength=k)
    n0 = np.bincount(strata[base], minlength=k); e0 = np.bincount(strata[base], weights=err[base], minlength=k)
    ok = (n1 > 0) & (n0 > 0)
    return e1[ok].sum() / n1[ok].sum(), (n1[ok] * e0[ok] / n0[ok]).sum() / n1[ok].sum(), int(n1[ok].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('work'); ap.add_argument('tags', nargs='*')
    ap.add_argument('--answers', nargs='+', default=[])
    a = ap.parse_args()
    tags = a.tags or ['final']
    parts = {p: pd.read_csv(os.path.join(a.data, f'{p}.csv'), dtype=str, keep_default_na=False)
             for p in ('train', 'val', 'test')}
    cands = {p: pd.read_pickle(os.path.join(a.work, f'cand_{p}.pkl')) for p in parts}
    spans = {p: code_spans(df) for p, df in parts.items()}

    print('== escape codes \\uXXXX in message texts (after json.loads of the payload)')
    n_has = n_all = 0
    for p, df in parts.items():
        msgs = [json.loads(x) for x in df.payload]
        has = np.array([any(m for m in sp) for sp in spans[p]])
        buyer = np.array([any(CODE.search(m['text']) for m in ms if not m['side']) for ms in msgs])
        codes = sum(len(CODE.findall(m['text'])) for ms in msgs for m in ms)
        pairs = sum(len(PAIR.findall(m['text'])) for ms in msgs for m in ms)
        astral = sum(any(ord(ch) >= 0x10000 for m in ms for ch in m['text']) for ms in msgs)
        n_has += has.sum(); n_all += len(df)
        print(f'  {p:5s} dialogs with codes {has.sum():4d} of {len(df):5d} ({has.mean():.3f}), with codes in buyer '
              f'messages {buyer.sum():4d}; codes {codes:5d}, of them in surrogate pairs {2 * pairs:5d}; dialogs with a '
              f'character outside the BMP written as a character: {astral}')
    print(f'  all   dialogs with codes {n_has} of {n_all} ({n_has / n_all:.3f})')

    print('\n-- candidates whose start lies inside a code (candidate tables of stage1.py)')
    ic, gl = {}, {}
    for p in parts:
        ic[p], gl[p] = from_code(cands[p], spans[p]), glued(cands[p], spans[p])
        print(f'  {p:9s} {ic[p].sum():5d} of {len(cands[p]):5d} ({ic[p].mean():.3f}), of them glued to the text after '
              f'the code {gl[p].sum()}')
    tr, va = parts['train'], parts['val']
    full = pd.concat([tr, va], ignore_index=True)
    cf = pd.concat([cands['train'], cands['val'].assign(d=cands['val'].d + len(tr))], ignore_index=True)
    icf, glf = np.r_[ic['train'], ic['val']], np.r_[gl['train'], gl['val']]
    fsp = spans['train'] + spans['val']
    tgt, vert = full.target.values, full.vertical.values
    print(f'  train+val {icf.sum():5d} of {len(cf):5d} ({icf.mean():.3f}); most frequent texts: '
          + ', '.join(f'{t!r} {n}' for t, n in pd.Series(cf.text.values[icf]).value_counts().head(6).items()))
    yi = np.where(icf & (cf.text.values == tgt[cf.d.values]))[0]
    out = sum(outside_codes(full.payload.values[cf.d.values[i]], fsp[cf.d.values[i]], cf.text.values[i]) for i in yi)
    print(f'  with the text of the reference: {len(yi)}; of them the same text also occurs in a buyer message outside '
          f'the codes: {out}')

    nmsg = np.array([len(sp) for sp in fsp])
    nemo = np.array([sum(len(s) for s in sp) // 2 for sp in fsp])          # emoji = code pairs
    has = nemo > 0
    vi = pd.Series(vert).map({v: i for i, v in enumerate(V)}).values
    strata = vi * (len(MSG_EDGES) + 1) + np.digitize(nmsg, MSG_EDGES, right=True)
    print(f'\n-- train+val dialogs: messages, median (mean): with codes {np.median(nmsg[has]):.0f} '
          f'({nmsg[has].mean():.1f}), without {np.median(nmsg[~has]):.0f} ({nmsg[~has].mean():.1f})')

    for tag in tags:
        oof = np.load(os.path.join(a.work, f'cv_oof_{tag}.npy'))
        cp = pd.read_csv(os.path.join(a.work, f'cv_pred_{tag}.csv'), dtype=str, keep_default_na=False)
        assert len(oof) == len(cf) and (cp.chat_id.values == full.chat_id.values).all()
        pred = cp.pred.values
        best = pd.DataFrame({'d': cf.d.values, 's': oof}).sort_values('s', ascending=False, kind='stable') \
            .drop_duplicates('d').index.values
        isbest = np.zeros(len(cf), dtype=bool)
        isbest[best] = True
        print(f'\n== CV out-of-fold, {tag}')
        hi = np.where(icf & (oof > 0.05))[0]
        hi = hi[np.argsort(-oof[hi])]
        print(f'  candidates from codes with a score > 0.05: {len(hi)} of {icf.sum()}: '
              + '; '.join(f'{oof[i]:.3f} {vert[cf.d.values[i]]}' + (', glued' if glf[i] else '')
                          + (', best in its dialog' if isbest[i] else ', not the best in its dialog') for i in hi))
        only, missing = answers_from_code(cf, icf, pred)
        print(f'  answers (prices) taken from a code: {len(only)}, right {(pred[only] == tgt[only]).sum()}'
              + ''.join(f'; {vert[d]}, reference {"NONE" if tgt[d] == "NONE" else "a price"}' for d in only)
              + f'; answers not among the candidates: {len(missing)}')
        fixed = pred.copy()
        fixed[only] = tgt[only]
        print(f'  macro-F1 {macro_f1(pred, tgt, vert):.4f}, if these answers were right {macro_f1(fixed, tgt, vert):.4f}')
        err = (pred != tgt).astype(float)
        obs, exp, n = stratified(err, has, ~has, strata)
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(500):
            i = rng.integers(0, len(err), len(err))
            o, e, _n = stratified(err[i], has[i], ~has[i], strata[i])
            boot.append(o - e)
        print(f'  share of dialogs with a wrong answer: with codes {err[has].mean():.4f}, without {err[~has].mean():.4f}')
        print(f'  with codes against dialogs without codes of the same vertical and number of messages: {obs:.4f}, '
              f'expected {exp:.4f}, difference {obs - exp:+.4f} ± {np.std(boot):.4f} (bootstrap; {n} dialogs)')
        for name, lo, up in EMO_BUCKETS:
            g = (nemo >= lo) & (nemo <= up)
            o, e, n_ = stratified(err, g, ~has, strata)
            print(f'    emoji in the dialog {name:3s}: {n_:4d} dialogs, {o:.4f}, expected {e:.4f}')

    if a.answers:
        te, ct = parts['test'], cands['test']
        twins = set(zip(ct.d.values[ic['test']], ct.text.values[ic['test']]))
        print('\n== test.csv answers')
        for path in a.answers:
            ans = pd.read_csv(path, dtype=str, keep_default_na=False)
            assert (ans.chat_id.values == te.chat_id.values).all()
            av = ans.target_price.values
            only, missing = answers_from_code(ct, ic['test'], av)
            twin = sum((d, t) in twins for d, t in enumerate(av) if t != 'NONE')
            print(f'  {os.path.basename(path)}: prices {(av != "NONE").sum()}, taken from a code {len(only)}, not among '
                  f'the candidates {len(missing)}; with the same text also inside a code of the dialog {twin}')


if __name__ == '__main__':
    main()
