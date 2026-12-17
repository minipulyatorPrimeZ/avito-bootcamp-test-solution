"""Local copy of the Stepik metric: macro-F1 over verticals with exact text match."""
VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']


def f1_by_vertical(vertical, target, pred):
    res = {}
    for v in VERTICALS:
        P = T = C = 0
        for vv, t, p in zip(vertical, target, pred):
            if vv != v:
                continue
            P += p != 'NONE'
            T += t != 'NONE'
            C += (p != 'NONE') and (t != 'NONE') and (p == t)
        res[v] = 2 * C / (P + T) if P + T else 0.0
    res['macro'] = sum(res[v] for v in VERTICALS) / 4
    return res
