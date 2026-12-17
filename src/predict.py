"""answer.csv for any CSV of dialogs (same columns as test.csv) with the saved models - no retraining.

  python predict.py INPUT_CSV WORK OUT_CSV [--cpu]

Needs WORK/models/: stage1.pkl (stage1.py), final.pkl + test_predictions.csv (make_answer.py) and one folder per
transformer (bert_ranker.py --full-fit). Dialogs that are exactly the ones of test.csv (same chat_id and payload) get the
precomputed answer of the full k-fold ensemble; any other dialog goes through the saved models:
candidates -> stage-1 stack -> transformer scores (full-data models) -> final LightGBM -> per-vertical thresholds.
About 1-2 minutes for ~3 000 dialogs on an RTX 3060.
"""
import argparse, hashlib, json, os, pickle, time
import numpy as np
import pandas as pd
import torch
import pipeline as P
from features import build
from make_answer import write_answer


def transformer_scores(model_dir, df, c, s1, dev, log):
    import bert_ranker as B
    model, tok, meta = B.load_scorer(model_dir, dev)
    keep = np.where(s1 >= meta['prune'])[0] if meta['prune'] > 0 else np.arange(len(c))
    out = np.full(len(c), -12.0)
    if len(keep):
        enc = B.encode(tok, df, c.iloc[keep], meta['max_len'])
        amp = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': None}[meta['amp']] if dev == 'cuda' else None
        out[keep] = B.score(model, enc, 64, tok.pad_token_id, dev, amp)
    log(f'  {meta["tag"]}: scored {len(keep)} of {len(c)} candidates')
    del model
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input'); ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--no-precomputed', action='store_true', help='score every dialog with the saved models')
    ap.add_argument('--suffix', default='', help='use final<suffix>.pkl / test_predictions<suffix>.csv')
    args = ap.parse_args()
    t0 = time.time()

    def log(s):
        print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
    M = os.path.join(args.work, 'models')
    dev = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    assert {'chat_id', 'vertical', 'payload'} <= set(df.columns), df.columns
    log(f'{len(df)} dialogs, device {dev}')
    pred = np.array([None] * len(df), dtype=object)
    if not args.no_precomputed and os.path.exists(os.path.join(M, f'test_predictions{args.suffix}.csv')):
        pre = pd.read_csv(os.path.join(M, f'test_predictions{args.suffix}.csv'), dtype=str, keep_default_na=False)
        known = dict(zip(zip(pre.chat_id, pre.payload_hash), pre.pred))
        for i, (cid, p) in enumerate(zip(df.chat_id, df.payload)):
            pred[i] = known.get((cid, hashlib.sha1(p.encode('utf-8')).hexdigest()))
        log(f'{sum(x is not None for x in pred)} dialogs taken from the precomputed test.csv answer')
    todo = np.where([x is None for x in pred])[0]
    if len(todo):
        sub = df.iloc[todo].reset_index(drop=True)
        c = build(sub, with_label=False)
        log(f'{len(todo)} new dialogs, {len(c)} candidates')
        if len(c):
            st1 = pickle.load(open(os.path.join(M, 'stage1.pkl'), 'rb'))
            fin = pickle.load(open(os.path.join(M, f'final{args.suffix}.pkl'), 'rb'))
            P.USE_CAND_LR = fin['use_cand_lr']
            c_st = P.apply_stack(st1['stack'], sub, c)
            s1 = P.predict(st1['lgb'], c_st, st1['vocab'])
            log('stage 1 done')
            cf = c.copy()
            ens_path = os.path.join(M, 'ensemble.json')
            ens = json.load(open(ens_path, encoding='utf-8')) if os.path.exists(ens_path) else {}
            for i, tag in enumerate(fin['extra_tags']):
                parts = ens.get(tag, [tag])  # a feature may be the average of several runs (average_ext.py)
                cf[f'ext{i}'] = np.mean([transformer_scores(os.path.join(M, t), sub, c, s1, dev, log) for t in parts], axis=0)
            cf = P.apply_stack(fin['stack'], sub, cf)
            s = P.predict(fin['lgb'], cf, fin['vocab'])
            p_new, _ = P.decide(sub, cf, s, fin['thr'])
        else:
            p_new = ['NONE'] * len(sub)
        pred[todo] = p_new
    write_answer(df, list(pred), args.out)
    a = pd.read_csv(args.out, dtype=str, keep_default_na=False)
    assert list(a.columns) == ['chat_id', 'target_price'] and len(a) == len(df)
    assert (a.chat_id.values == df.chat_id.values).all() and (a.target_price != '').all()
    assert (a.target_price.values == pred.astype(object)).all()
    log(f'written {args.out}: {len(a)} rows, {(a.target_price != "NONE").sum()} prices; format OK')


if __name__ == '__main__':
    main()
