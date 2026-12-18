"""Figures of the README. Every number they show is printed here (aggregates only: no dialog text, no prices).

Reads train.csv / val.csv, the candidate tables of stage1.py and the files of `evaluate.py --cv --tag TAG`
(work/cv_pred_TAG.csv, work/val_pred_TAG.csv, work/cv_oof_TAG.npy); writes PNG files into OUT.

usage: python analysis/figures.py DATA WORK OUT [--rung NAME=TAG ...]
       The rungs of `analysis/ladder.sh` are read from the tags L_<rung> (base charlr tiny2 mbert deb more xlmr rrl
       final); --rung gives another tag for a rung (in the author's work folder: more=C3 xlmr=C5 rrl=C7 final=C8).
       The final composition is the rung final (C8), the previous one the rung xlmr (C5). Test scores are the ones
       Stepik reported for these two answer files (they need the hidden labels) and are constants below.

  ladder.png             macro-F1 per rung: CV over train+val and holdout val (± 1 standard error, dialog bootstrap)
  none_threshold.png     F1 of each vertical by the NONE threshold on the CV out-of-fold scores of the final model
  c8_vs_c5.png           F1 difference final - previous by vertical: CV, holdout val, test (Stepik)
  precision_f1_half.png  share of right best candidates by score band against the break-even line F1 / 2
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import pipeline as P                    # noqa: E402  the threshold rule of make_answer.py (tune_thr)
from metric import VERTICALS as V       # noqa: E402

RUNGS = [('base', 'база: кандидаты, признаки, LightGBM, TF-IDF диалога'),
         ('charlr', '+ char n-gram модель контекста'),
         ('tiny2', '+ rubert-tiny2'),
         ('mbert', '+ RuModernBERT-base'),
         ('deb', '+ DeBERTa-v1-base (C1)'),
         ('more', '+ 2-й сид RuModernBERT и ruBert-base (C3)'),
         ('xlmr', '+ XLM-R-large (C5)'),
         ('rrl', '+ ruRoberta-large (C7)'),
         ('final', '− 2-й сид и ruBert-base: итог (C8)')]
# test macro-F1 and F1 by vertical (Goods, Transport, Realty, Services) as reported by Stepik for the answer files
# of the previous (C5) and the final (C8) composition
STEPIK = {'xlmr': (0.90426, [0.940, 0.948, 0.922, 0.807]), 'final': (0.89857, [0.945, 0.949, 0.916, 0.783])}
BINS = [0.02, 0.05, 0.07, 0.10, 0.16, 0.25, 0.40, 0.60, 0.80, 0.90, 1.0]    # score bands of the best candidate
BAND = (0.07, 0.16)                   # «Услуги»: the final model answers here, the previous one does not
GRID = np.linspace(0.02, 0.95, 94)    # the threshold grid of pipeline.tune_thr

# colours and marks (light chart surface): ink, secondary ink, hairline grid, axis; categorical slots 1-3
INK, INK2, GRID_C, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
PX = 72 / 100                         # points per pixel at 100 dpi
MARK = dict(ms=8, mec='white', mew=1.5, elinewidth=2 * PX, capsize=0, zorder=3)
REF = dict(color=INK2, linewidth=1.5 * PX, linestyle=(0, (4, 2.67)), zorder=1)   # 6 px on, 4 px off
VNAME = {'Goods': 'Goods', 'Transport': 'Transport', 'Realty': 'Realty', 'Services': 'Services («Услуги»)'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12, 'text.color': INK,
    'axes.edgecolor': AXIS, 'axes.linewidth': 1 * PX, 'axes.labelcolor': INK2, 'axes.labelsize': 12,
    'axes.titlesize': 13, 'axes.titlecolor': INK, 'axes.titlelocation': 'left', 'axes.titlepad': 8,
    'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
    'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'legend.frameon': False, 'legend.fontsize': 11, 'legend.labelcolor': INK2,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'figure.dpi': 100, 'savefig.dpi': 100, 'figure.titlesize': 15, 'figure.titleweight': 'bold',
})


def style(ax, grid='x'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID_C, linewidth=1 * PX, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, metadata={'Software': None})
    plt.close(fig)
    w, h = (fig.get_size_inches() * fig.dpi).round().astype(int)
    print(f'  -> {path} ({w} x {h} px)')


def counts(df):
    t, p = df.target.values, df.pred.values
    return np.stack([p != 'NONE', t != 'NONE', (p != 'NONE') & (t != 'NONE') & (p == t)], 1).astype(float)


def per_vertical(c, vid, idx):
    """F1 of each vertical over the dialogs idx (as src/compare.py)."""
    f = []
    for k in range(4):
        m = idx[vid[idx] == k]
        Pp, T, C = c[m].sum(0)
        f.append(2 * C / (Pp + T) if Pp + T else 0.0)
    return np.array(f)


def boot(c, vid, c2=None, n_boot=1000):
    """The dialog bootstrap of src/compare.py (RandomState(0)): F1 by vertical per draw, or the paired difference
    c2 - c when c2 is given."""
    rng = np.random.RandomState(0)
    out = []
    for _ in range(n_boot):
        s = rng.randint(0, len(c), len(c))
        out.append(per_vertical(c, vid, s) if c2 is None else per_vertical(c2, vid, s) - per_vertical(c, vid, s))
    return np.array(out)


def read_pred(work, kind, tag):
    df = pd.read_csv(os.path.join(work, f'{kind}_pred_{tag}.csv'), dtype=str, keep_default_na=False)
    return df, np.array([V.index(v) for v in df.vertical])


def fig_ladder(work, tags, out):
    print('== ladder.png: macro-F1 per rung, ± 1 standard error (1000 draws of dialogs)')
    res = []
    for rung, label in RUNGS:
        row = [rung, label]
        for kind in ('cv', 'val'):
            df, vid = read_pred(work, kind, tags[rung])
            c = counts(df)
            f = per_vertical(c, vid, np.arange(len(df)))
            se = boot(c, vid).mean(1).std()
            row += [f.mean(), se]
        res.append(row)
        st = STEPIK.get(rung)
        print(f'  {rung:7s} {tags[rung]:9s} CV {row[2]:.4f} ± {row[3]:.4f}   val {row[4]:.4f} ± {row[5]:.4f}'
              + (f'   test (Stepik) {st[0]:.4f}' if st else ''))

    fig, ax = plt.subplots(figsize=(11, 5.8), layout='constrained')
    style(ax, 'x')
    ax.spines['left'].set_visible(False)
    y = np.arange(len(res))
    cv, cvse, va, vase = (np.array([r[k] for r in res]) for k in (2, 3, 4, 5))
    print(f'  standard errors: CV {cvse.min():.3f}-{cvse.max():.3f}, val {vase.min():.3f}-{vase.max():.3f}')
    h_cv = ax.errorbar(cv, y - 0.26, xerr=cvse, fmt='o', color=BLUE, **MARK)
    h_va = ax.errorbar(va, y, xerr=vase, fmt='s', color=ORANGE, **MARK)
    sy = [i for i, r in enumerate(res) if r[0] in STEPIK]
    sx = [STEPIK[res[i][0]][0] for i in sy]
    h_st, = ax.plot(sx, np.array(sy) + 0.26, 'D', color=AQUA, ms=8, mec='white', mew=1.5, zorder=3, linestyle='none')
    lab = dict(fontsize=11, color=INK, va='center')
    last = len(res) - 1
    for i in (0, last):                                  # CV: left of the bar; val: right of the bar
        ax.text(cv[i] - cvse[i] - 0.0015, i - 0.26, f'{cv[i]:.3f}', ha='right', **lab)
    ax.text(va[last] + vase[last] + 0.0015, last, f'{va[last]:.3f}', **lab)
    for i, x in zip(sy, sx):
        ax.text(x - 0.0025, i + 0.26, f'{x:.3f}', ha='right', **lab)
    ax.set_yticks(y, [r[1] for r in res], fontsize=11.5, color=INK)
    ax.tick_params(axis='y', labelcolor=INK)
    ax.set_ylim(len(res) - 0.5, -0.6)
    ax.set_xlim(0.81, 0.935)
    ax.xaxis.set_major_locator(FixedLocator(np.arange(0.82, 0.935, 0.02)))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_xlabel('macro-F1 (отрезки — ± 1 стандартная ошибка, бутстреп по диалогам)')
    ax.legend([h_cv, h_va, h_st], ['CV по train+val (23 497 диалогов)', 'holdout val (3 621 диалог)',
                                   'test, оценка Stepik'], loc='upper right', handletextpad=0.3, borderaxespad=0.2)
    fig.suptitle('Вклад каждого шага: macro-F1 на CV, holdout val и test', x=0.01, ha='left')
    save(fig, out, 'ladder.png')


def best_candidates(full, cf, oof):
    _, best = P.decide(full, cf, oof, {v: 2 for v in V})
    s = best.s.values
    ok = (best.text.values == full.target.values) & (full.target.values != 'NONE')
    return s, ok


def fig_thresholds(full, cf, oof_final, oof_prev, out):
    thr, thr_prev = P.tune_thr(full, cf, oof_final), P.tune_thr(full, cf, oof_prev)
    s, ok = best_candidates(full, cf, oof_final)
    print('== none_threshold.png: F1 by the NONE threshold, CV out-of-fold scores of the final model; thresholds of '
          'make_answer.py (pipeline.tune_thr: arg-max of the smoothed curve)')
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.0), layout='constrained')
    for ax, v in zip(axes, V):
        m = (full.vertical == v).values
        T = (full.target.values[m] != 'NONE').sum()
        f = np.array([2 * (ok[m] & (s[m] > t)).sum() / ((s[m] > t).sum() + T) for t in GRID])
        at = lambda t: f[int(np.argmin(np.abs(GRID - t)))]
        band = (GRID >= 0.05 - 1e-9) & (GRID <= 0.20 + 1e-9)
        print(f'  {v:10s} threshold {thr[v]:.2f}: F1 {at(thr[v]):.3f}; maximum of the curve {f.max():.3f} at '
              f'{GRID[f.argmax()]:.2f}; previous composition {thr_prev[v]:.2f}: F1 here {at(thr_prev[v]):.3f}; '
              f'thresholds 0.05-0.20: F1 {f[band].min():.3f}-{f[band].max():.3f}')
        style(ax, 'y')
        ax.plot(GRID, f, color=BLUE, linewidth=2 * PX, solid_capstyle='round', zorder=2)
        top = f.max()
        ax.set_ylim(top - 0.07, top + 0.012)
        ax.set_xscale('log')
        ax.set_xlim(0.018, 1.0)
        ax.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 0.9]))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator(np.round(np.arange(np.ceil((top - 0.07) * 50) / 50, top + 0.012, 0.02), 2)))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_title(VNAME[v])
        if v == 'Services' and thr_prev[v] != thr[v]:
            ax.plot([thr_prev[v]], [at(thr_prev[v])], 'o', color=ORANGE, ms=8, mec='white', mew=1.5, zorder=4)
            ax.annotate(f'C5: {thr_prev[v]:.2f}', (thr_prev[v], at(thr_prev[v])), xytext=(4, -16),
                        textcoords='offset points', fontsize=11, color=INK)
            name = 'C8: '
        else:
            name = 'порог '
        ax.plot([thr[v]], [at(thr[v])], 'o', color=BLUE, ms=8, mec='white', mew=1.5, zorder=4)
        ax.annotate(f'{name}{thr[v]:.2f}', (thr[v], at(thr[v])), xytext=(-6, 9), textcoords='offset points',
                    fontsize=11, color=INK, ha='right' if v == 'Services' else 'center')
        ax.set_xlabel('порог')
    axes[0].set_ylabel('F1 вертикали на CV')
    fig.suptitle('F1 по порогу NONE на CV (итоговая модель): у вершины кривые пологие', x=0.01, ha='left')
    save(fig, out, 'none_threshold.png')
    return thr, s, ok


def fig_diff(work, tags, out):
    print('== c8_vs_c5.png: F1 of the final composition minus the previous one, paired bootstrap (src/compare.py)')
    rows = V + ['macro']
    res = {}
    for kind in ('cv', 'val'):
        a, vid = read_pred(work, kind, tags['xlmr'])
        b, _ = read_pred(work, kind, tags['final'])
        assert (a.chat_id.values == b.chat_id.values).all()
        ca, cb = counts(a), counts(b)
        idx = np.arange(len(a))
        d = per_vertical(cb, vid, idx) - per_vertical(ca, vid, idx)
        dd = boot(ca, vid, cb)
        res[kind] = (np.r_[d, d.mean()], np.r_[dd.std(0), dd.mean(1).std()])
    st = np.r_[np.array(STEPIK['final'][1]) - np.array(STEPIK['xlmr'][1]), STEPIK['final'][0] - STEPIK['xlmr'][0]]
    for k, r in enumerate(rows):
        print(f'  {r:10s} CV {res["cv"][0][k]:+.4f} ± {res["cv"][1][k]:.4f}   val {res["val"][0][k]:+.4f} ± '
              f'{res["val"][1][k]:.4f}   test (Stepik) {st[k]:+.4f}')

    fig, ax = plt.subplots(figsize=(11, 4.4), layout='constrained')
    style(ax, 'x')
    ax.spines['left'].set_visible(False)
    y = np.arange(len(rows))
    ax.axvline(0, color=AXIS, linewidth=1 * PX, zorder=1)
    ax.axhline(len(V) - 0.5, color=GRID_C, linewidth=1 * PX, zorder=1)
    h_cv = ax.errorbar(res['cv'][0], y - 0.22, xerr=res['cv'][1], fmt='o', color=BLUE, **MARK)
    h_va = ax.errorbar(res['val'][0], y, xerr=res['val'][1], fmt='s', color=ORANGE, **MARK)
    h_st, = ax.plot(st, y + 0.22, 'D', color=AQUA, ms=8, mec='white', mew=1.5, zorder=3, linestyle='none')
    lab = dict(fontsize=11, color=INK, va='center')
    for k in (V.index('Services'), len(V)):
        for x, e, dy in ((res['cv'][0][k], res['cv'][1][k], -0.22), (res['val'][0][k], res['val'][1][k], 0)):
            ax.text(x + e + 0.0012, k + dy, f'{x:+.3f}'.replace('-', '−'), **lab)
        ax.text(st[k] - 0.0025, k + 0.22, f'{st[k]:+.3f}'.replace('-', '−'), ha='right', **lab)
    ax.set_yticks(y, [VNAME.get(r, 'macro-F1') for r in rows], fontsize=11.5)
    ax.tick_params(axis='y', labelcolor=INK)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(-0.037, 0.037)
    ax.xaxis.set_major_locator(FixedLocator(np.round(np.arange(-0.03, 0.031, 0.01), 2)))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:+.2f}'.replace('-', '−') if x else '0'))
    ax.set_xlabel('разница F1: C8 − C5')
    ax.legend([h_cv, h_va, h_st], ['CV по train+val, ± 1 ст. ошибка', 'holdout val, ± 1 ст. ошибка',
                                   'test, оценка Stepik'],
              loc='lower left', handletextpad=0.3, borderaxespad=0.2, ncols=3, bbox_to_anchor=(0, 1.0))
    fig.suptitle('C8 против C5 по вертикалям: на CV и на test всё решают «Услуги», с разным знаком', x=0.01, ha='left')
    save(fig, out, 'c8_vs_c5.png')


def fig_precision(full, work, tags, thr, s, ok, out):
    cp, _ = read_pred(work, 'cv', tags['final'])
    pred, tgt = cp.pred.values, full.target.values
    print('== precision_f1_half.png: share of right best candidates by score band (± 1 standard error) and F1 / 2 of '
          'the answers (CV out-of-fold, final model)')
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.0), layout='constrained', sharey=True)
    centers = np.sqrt(np.array(BINS[:-1]) * np.array(BINS[1:]))
    for ax, v in zip(axes, V):
        m = (full.vertical == v).values
        F = 2 * ((pred == tgt) & (tgt != 'NONE') & m).sum() / (((pred != 'NONE') & m).sum() + (tgt[m] != 'NONE').sum())
        k_, n_ = [], []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            mm = m & (s > lo) & (s <= hi)
            k_.append(ok[mm].sum()); n_.append(mm.sum())
        k_, n_ = np.array(k_), np.array(n_)
        p = k_ / n_
        se = np.sqrt(p * (1 - p) / n_)
        print(f'  {v:10s} F1 of the answers {F:.4f}, F1/2 {F / 2:.3f}, threshold {thr[v]:.2f}; bands: '
              + ', '.join(f'{lo:g}-{hi:g} {a}/{b}' for lo, hi, a, b in zip(BINS[:-1], BINS[1:], k_, n_)))
        style(ax, 'y')
        if v == 'Services':
            mb = m & (s > BAND[0]) & (s <= BAND[1])
            pb = ok[mb].mean()
            print(f'  {v:10s} band {BAND[0]:g}-{BAND[1]:g}: {ok[mb].sum()} of {mb.sum()} right ({pb:.3f})')
            ax.axvspan(*BAND, color=ORANGE, alpha=0.10, lw=0, zorder=0)
            ax.plot(BAND, [pb, pb], color=ORANGE, linewidth=3 * PX, solid_capstyle='round', zorder=2)
            ax.text(BAND[0] * 1.03, 0.04, f'полоса {BAND[0]:g}–{BAND[1]:g}:\n{pb:.0%} верных', ha='left', va='bottom',
                    fontsize=11, color=INK)
        ax.axhline(F / 2, **REF)
        ax.text(1.03, F / 2 - 0.025, f'F1/2\n{F / 2:.2f}', ha='right', va='top', fontsize=11, color=INK2)
        ax.axvline(thr[v], **REF)
        ax.text(thr[v] * 0.93, 0.98, f'порог {thr[v]:.2f}', ha='right', va='top', fontsize=11, color=INK2)
        ax.errorbar(centers, p, yerr=se, fmt='o', color=BLUE, **MARK)
        ax.set_xscale('log')
        ax.set_xlim(0.018, 1.05)
        ax.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1.0]))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
        ax.set_title(VNAME[v])
        ax.set_xlabel('скор лучшего кандидата')
    axes[0].set_ylabel('доля верных ответов')
    fig.suptitle('Ответ окупается, если доля верных выше F1/2: порог стоит у пересечения', x=0.01, ha='left')
    save(fig, out, 'precision_f1_half.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--rung', nargs='+', default=[], help='NAME=TAG')
    a = ap.parse_args()
    tags = {r: f'L_{r}' for r, _ in RUNGS}
    for kv in a.rung:
        k, t = kv.split('=')
        assert k in tags, k
        tags[k] = t
    os.makedirs(a.out, exist_ok=True)
    tr, va = P.load(a.data, 'train'), P.load(a.data, 'val')
    full = pd.concat([tr, va], ignore_index=True)
    ctr = pd.read_pickle(os.path.join(a.work, 'cand_train.pkl'))
    cva = pd.read_pickle(os.path.join(a.work, 'cand_val.pkl'))
    cf = pd.concat([ctr, cva.assign(d=cva.d + len(tr))], ignore_index=True)
    oof = {r: np.load(os.path.join(a.work, f'cv_oof_{tags[r]}.npy')) for r in ('final', 'xlmr')}
    assert all(len(o) == len(cf) for o in oof.values())

    fig_ladder(a.work, tags, a.out)
    thr, s, ok = fig_thresholds(full, cf, oof['final'], oof['xlmr'], a.out)
    fig_diff(a.work, tags, a.out)
    fig_precision(full, a.work, tags, thr, s, ok, a.out)


if __name__ == '__main__':
    main()
