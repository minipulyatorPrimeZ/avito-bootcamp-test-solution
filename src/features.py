"""Candidate table: one row per (dialog, buyer message, candidate span) with features."""
import json, math, re
import numpy as np
import pandas as pd
from cands import candidates

THOUS = re.compile(r'^(?:к|k|т|тыс|тысяч\w*|тыщ\w*|тр|т\.?р|тыр|косар\w*|кусок|куска|тыч|тис\w*|тсч)', re.I)
MILL = re.compile(r'^(?:млн|мил\w*|миллион\w*|мильон\w*|лям\w*|лимон\w*|мл|м)$', re.I)
CURR = re.compile(r'(?:руб|₽|\bр\b|\bр\.|\$|usd|долл|бакс|€|евро|eur|rub)', re.I)
WORDVAL = {'ноль': 0, 'один': 1, 'одна': 1, 'одну': 1, 'полтора': 1.5, 'полторы': 1.5, 'два': 2, 'две': 2, 'три': 3,
           'четыре': 4, 'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9, 'десять': 10, 'двадцать': 20,
           'тридцать': 30, 'сорок': 40, 'пятьдесят': 50, 'шестьдесят': 60, 'семьдесят': 70, 'восемьдесят': 80,
           'девяносто': 90, 'сто': 100, 'сотку': 100, 'двести': 200, 'триста': 300, 'четыреста': 400, 'пятьсот': 500,
           'шестьсот': 600, 'семьсот': 700, 'восемьсот': 800, 'девятьсот': 900, 'полтинник': 50}
WORDMUL = {'тысяч': 1e3, 'тысячу': 1e3, 'тысяча': 1e3, 'тысячи': 1e3, 'миллион': 1e6, 'миллиона': 1e6, 'лям': 1e6, 'мильон': 1e6}


def parse_value(s):
    """Approximate numeric value of a candidate string (NaN if unknown)."""
    m = re.match(r'[\d\s   .,\'’]+', s)
    if not m:
        tot, cur = 0.0, 0.0
        for w in re.findall(r'[а-яё]+', s.lower()):
            if w in WORDVAL:
                cur += WORDVAL[w]
            elif w in WORDMUL:
                tot += max(cur, 1) * WORDMUL[w]
                cur = 0
        v = tot + cur
        return v if v > 0 else np.nan
    core = m.group(0).strip()
    rest = s[m.end():].strip().lower()
    c = re.sub(r'[\s   \'’]', '', core)
    groups = re.split(r'[.,]', c)
    if len(groups) > 1 and all(len(g) == 3 for g in groups[1:]) and not (len(groups) == 2 and rest and MILL.match(rest.split()[0].strip('.'))):
        c = ''.join(groups)
    elif len(groups) > 1:
        c = ''.join(groups[:-1]) + '.' + groups[-1]
    c = c.strip('.')
    try:
        v = float(c)
    except ValueError:
        return np.nan
    u = rest.split()[0].strip('.') if rest else ''
    if u and MILL.match(u):
        v *= 1e6
    elif u and THOUS.match(u):
        v *= 1e3
    return v


def unit_class(s):
    m = re.match(r'[\d\s   .,\'’]+', s)
    rest = s[m.end():].strip().lower() if m else ''
    if not m:
        return 4
    if not rest:
        return 0
    u = rest.split()[0].strip('.')
    if MILL.match(u):
        return 2
    if THOUS.match(u):
        return 1
    if CURR.search(rest):
        return 3
    return 5


def stem(w):
    return w[:5]


def words(s):
    return [stem(w) for w in re.findall(r'[а-яёa-z]+|\?|!|\+|-|/|:', s.lower())]


def build(df, with_label=True):
    rows = []
    for di, r in enumerate(df.itertuples(index=False)):
        msgs = json.loads(r.payload)
        nmsg = len(msgs)
        bidx = [i for i, m in enumerate(msgs) if not m['side']]
        nb = len(bidx)
        # seller numeric mentions
        svals = []
        for i, m in enumerate(msgs):
            if m['side']:
                for a, b, k in candidates(m['text']):
                    v = parse_value(m['text'][a:b])
                    if v == v and v > 0:
                        svals.append((i, v))
        dial = []
        for bj, i in enumerate(bidx):
            x = msgs[i]['text']
            ps = [m['text'] for m in msgs[:i] if m['side']]
            ns = [m['text'] for m in msgs[i + 1:] if m['side']]
            pw = set(words(ps[-1])[:12]) if ps else {'<none>'}
            praw = ps[-1][:150] if ps else ''
            nraw = ns[0][:80] if ns else ''
            nw = set(words(ns[0])[:8]) if ns else {'<none>'}
            cs = candidates(x)
            spans = {(a, b) for a, b, k in cs}
            nval_msg = len({a for a, b, k in cs})
            for a, b, k in cs:
                t = x[a:b]
                v = parse_value(t)
                left = x[max(0, a - 40):a]
                right = x[b:b + 40]
                prev_s = [vv for ii, vv in svals if ii < i]
                after_s = [vv for ii, vv in svals if ii > i]
                longer = any(aa == a and bb > b for aa, bb in spans)
                shorter = any(aa == a and bb < b for aa, bb in spans)
                inner = any(aa < a and bb >= b for aa, bb in spans)
                nxt = x[b:b + 1]
                prv = x[a - 1:a] if a else ''
                f = dict(
                    d=di, chat_id=r.chat_id, text=t, mi=i, a=a, kind=k, vertical=r.vertical,
                    len=len(t), ndig=sum(ch.isdigit() for ch in t), nsep=len(re.findall(r'[\s .,]', t)),
                    has_space=int(' ' in t or ' ' in t), has_dot=int('.' in t), has_comma=int(',' in t),
                    ends_dot=int(t.endswith('.')), unit=unit_class(t),
                    longer=int(longer), shorter=int(shorter), inner=int(inner),
                    nxt_alpha=int(nxt.isalpha()), nxt_digit=int(nxt.isdigit()), nxt_space=int(nxt.isspace()), nxt_dot=int(nxt == '.'),
                    nxt_q=int(nxt == '?'), nxt_dash=int(nxt in '-–'), prv_dash=int(prv in '-–'), prv_digit=int(prv.isdigit()),
                    prv_alpha=int(prv.isalpha()), prv_space=int(prv.isspace()), nxt_plus=int(nxt == '+'), nxt_slash=int(nxt == '/'),
                    logv=math.log10(v) if v == v and v > 0 else -1, vnan=int(v != v),
                    yearlike=int(v == v and 1950 <= v <= 2035 and unit_class(t) == 0 and ' ' not in t),
                    timelike=int(bool(re.search(r'\d[:]\d', x[max(0, a - 3):b + 3]))),
                    msg_from_end=nb - 1 - bj, msg_from_start=bj, is_last_b=int(bj == nb - 1), abs_from_end=nmsg - 1 - i,
                    nmsg=nmsg, nb=nb, pos_in_msg=a / max(1, len(x)), msg_len=len(x), nval_msg=nval_msg,
                    msg_q=int('?' in x), first_msg=int(i == 0),
                    s_prev_n=len(prev_s), s_after_n=len(after_s),
                    r_s_prev_last=math.log10(v / prev_s[-1]) if prev_s and v == v and v > 0 else -9,
                    r_s_prev_max=math.log10(v / max(prev_s)) if prev_s and v == v and v > 0 else -9,
                    r_s_prev_min=math.log10(v / min(prev_s)) if prev_s and v == v and v > 0 else -9,
                    r_s_after_max=math.log10(v / max(after_s)) if after_s and v == v and v > 0 else -9,
                    r_s_all_med=math.log10(v / np.median([vv for _, vv in svals])) if svals and v == v and v > 0 else -9,
                    s_same=int(any(abs(vv - v) < 1e-9 for _, vv in svals)) if v == v else 0,
                    v=v, lw=words(left)[-4:], rw=words(right)[:4], mw=set(words(x)), pw=pw, nw=nw,
                    lctx=x[max(0, a - 70):a], rctx=x[b:b + 70], praw=praw, nraw=nraw,
                )
                if with_label:
                    f['y'] = int(t == r.target)
                dial.append(f)
        # scale-normalised values: in a dialog about a 250 000 car "265" means 265 000, "1.6" means 1.6 mln
        allv = [vv for _, vv in svals] + [f['v'] for f in dial if f['v'] == f['v']]
        big = [vv for vv in allv if 1000 <= vv < 1e9 and not (1900 <= vv <= 2035)]
        ref = float(np.median(big)) if big else None

        def norm(vv):
            if vv != vv or vv <= 0 or ref is None or vv >= 1000:
                return vv, 0
            best = min((abs(math.log10(vv * m) - math.log10(ref)), m) for m in (1, 1e3, 1e6))
            return vv * best[1], math.log10(best[1])
        sn = [(ii, norm(vv)[0]) for ii, vv in svals]
        for f in dial:
            f['vn'], f['scale_mult'] = norm(f['v'])
        valsn = [f['vn'] for f in dial if f['vn'] == f['vn'] and f['vn'] > 0]
        vmaxn = max(valsn) if valsn else np.nan
        uniqn = sorted(set(valsn), reverse=True)
        for f in dial:
            vn = f['vn']
            ok = vn == vn and vn > 0
            later = [g['vn'] for g in dial if g['mi'] > f['mi'] and g['vn'] == g['vn']]
            earlier = [g['vn'] for g in dial if g['mi'] < f['mi'] and g['vn'] == g['vn']]
            prev_s = [vv for ii, vv in sn if ii < f['mi']]
            f['r_bmax_n'] = math.log10(vn / vmaxn) if ok else -9
            f['rank_v_n'] = uniqn.index(vn) if ok else -1
            f['later_higher_n'] = int(ok and any(g > vn * 1.001 for g in later))
            f['earlier_higher_n'] = int(ok and any(g > vn * 1.001 for g in earlier))
            f['r_s_prev_last_n'] = math.log10(vn / prev_s[-1]) if ok and prev_s else -9
            f['r_s_prev_min_n'] = math.log10(vn / min(prev_s)) if ok and prev_s else -9
            f['r_s_all_med_n'] = math.log10(vn / np.median([vv for _, vv in sn])) if ok and sn else -9
            f['r_ref'] = math.log10(vn / ref) if ok and ref else -9
        # dialog-level value features among buyer candidates
        vals = [f['v'] for f in dial if f['v'] == f['v'] and f['v'] > 0]
        vmax = max(vals) if vals else np.nan
        uniq = sorted(set(vals), reverse=True)
        for f in dial:
            v = f['v']
            ok = v == v and v > 0
            later = [g for g in dial if g['mi'] > f['mi'] and g['v'] == g['v']]
            earlier = [g for g in dial if g['mi'] < f['mi'] and g['v'] == g['v']]
            f['n_later_b'] = len({g['mi'] for g in later})
            f['later_higher'] = int(ok and any(g['v'] > v * 1.001 for g in later))
            f['earlier_higher'] = int(ok and any(g['v'] > v * 1.001 for g in earlier))
            f['later_same'] = int(ok and any(abs(g['v'] - v) <= v * 1e-3 for g in later))
            f['r_later_max'] = math.log10(v / max(g['v'] for g in later)) if ok and later and max(g['v'] for g in later) > 0 else -9
            same_start = [g for g in dial if g['mi'] == f['mi'] and g['a'] == f['a']]
            f['n_variants'] = len(same_start)
            f['variant_rank'] = sorted(g['len'] for g in same_start).index(f['len'])
            f['r_bmax'] = math.log10(v / vmax) if ok else -9
            f['rank_v'] = uniq.index(v) if ok else -1
            f['n_uniq_b'] = len(uniq)
            f['n_occ_text'] = sum(g['text'] == f['text'] for g in dial)
            f['n_cand_d'] = len(dial)
        rows.extend(dial)
    return pd.DataFrame(rows)


def make_vocab(c, minc=30):
    from collections import Counter
    vocab = {}
    for col, k in [('lw', 1), ('rw', 1), ('mw', 1), ('pw', 1), ('nw', 1)]:
        cnt = Counter()
        for ws in c[col]:
            if col == 'lw':
                cnt.update({'L' + w for w in ws[-2:]}); cnt.update({'L1_' + ws[-1]} if ws else {})
            elif col == 'rw':
                cnt.update({'R' + w for w in ws[:2]}); cnt.update({'R1_' + ws[0]} if ws else {})
            elif col == 'mw':
                cnt.update({'M' + w for w in ws})
            else:
                cnt.update({col[0].upper() + '_' + w for w in ws})
        for w, n in sorted(cnt.items()):
            if n >= minc:
                vocab[w] = len(vocab)
    return vocab


VERT = {'Goods': 0, 'Transport': 1, 'Realty': 2, 'Services': 3}
DROP = {'_row', 'd', 'chat_id', 'text', 'mi', 'a', 'vertical', 'v', 'vn', 'lw', 'rw', 'mw', 'pw', 'nw', 'y', 'lctx', 'rctx', 'praw', 'nraw'}


def matrix(c, vocab):
    import scipy.sparse as sp
    num_cols = [col for col in c.columns if col not in DROP]
    X = c[num_cols].astype(float).values
    vert = c.vertical.map(VERT).values[:, None].astype(float)
    ri, ci = [], []
    for n, (lw, rw, mw, pw, nw) in enumerate(zip(c.lw, c.rw, c.mw, c.pw, c.nw)):
        keys = {'L' + w for w in lw[-2:]} | {'R' + w for w in rw[:2]} | {'M' + w for w in mw} | {'P_' + w for w in pw} | {'N_' + w for w in nw}
        if lw:
            keys.add('L1_' + lw[-1])
        if rw:
            keys.add('R1_' + rw[0])
        for k in keys:
            j = vocab.get(k)
            if j is not None:
                ri.append(n); ci.append(j)
    S = sp.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(c), len(vocab)))
    M = sp.hstack([sp.csr_matrix(np.hstack([vert, X])), S]).tocsr()
    names = ['vertical'] + num_cols + [k for k, _ in sorted(vocab.items(), key=lambda z: z[1])]
    return M, names
