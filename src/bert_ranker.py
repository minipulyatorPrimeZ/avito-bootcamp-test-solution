"""Cross-encoder candidate scorer (pretrained Russian encoder, fine-tuned).

Each candidate becomes one input: vertical + dialog window around the candidate's message, the candidate occurrence
wrapped in marker tokens, speaker roles spelled out. Target: candidate text == reference price (BCE).
Representation: [CLS] + hidden states of the two marker tokens -> MLP -> logit.

K-fold over ALL labelled dialogs (train+val, grouped by identical payload): every train/val candidate gets an
out-of-fold score; test candidates get the mean over the fold models. The scores are a stacked feature of the
LightGBM ranker (evaluate.py / make_answer.py --extra WORK/ext_TAG). Val stays honest for the ranker: a val
dialog's own score always comes from a model that never saw that dialog.

usage: python bert_ranker.py DATA WORK --model NAME --tag NAME [--folds 5 --epochs 3 --max-len 384 --lr 3e-5]
"""
import argparse, json, os, random, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.backends.cuda.matmul.allow_tf32 = True  # fp32 runs (--amp fp32) use TF32 tensor cores on Ampere
torch.backends.cudnn.allow_tf32 = True
from sklearn.model_selection import GroupKFold
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROLE = {False: 'Покупатель', True: 'Продавец'}
VERT_RU = {'Goods': 'Товары', 'Transport': 'Транспорт', 'Realty': 'Недвижимость', 'Services': 'Услуги'}
L, R = '⟦', '⟧'


def render(tok, msgs, vertical, mi, a, b, max_len, msg_chars=500):
    """(head, body): vertical; dialog window around message mi with span [a, b) of that message marked."""
    head = f'{VERT_RU[vertical]}.'

    def one(i):
        m = msgs[i]
        t = m['text']
        if i == mi:
            lo, hi = max(0, a - msg_chars // 2), min(len(t), b + msg_chars // 2)
            t = ('…' if lo else '') + t[lo:a] + f' {L} ' + t[a:b] + f' {R} ' + t[b:hi] + ('…' if hi < len(t) else '')
        elif len(t) > msg_chars:
            t = t[:msg_chars] + '…'
        return f'{ROLE[m["side"]]}: ' + ' '.join(t.split())

    parts = {mi: one(mi)}
    budget = max_len - 6 - len(tok.tokenize(head)) - len(tok.tokenize(parts[mi]))
    lo, hi = mi - 1, mi + 1
    # two previous messages for every next one: what led to the offer matters more than the reply
    while budget > 0 and (lo >= 0 or hi < len(msgs)):
        for side in ('p', 'p', 'n'):
            if side == 'p' and lo >= 0:
                s = one(lo); n = len(tok.tokenize(s)) + 1
                if n <= budget:
                    parts[lo] = s; budget -= n; lo -= 1
                else:
                    lo = -1
            elif side == 'n' and hi < len(msgs):
                s = one(hi); n = len(tok.tokenize(s)) + 1
                if n <= budget:
                    parts[hi] = s; budget -= n; hi += 1
                else:
                    hi = len(msgs)
    first = min(parts)
    body = ('… ' if first > 0 else '') + ' | '.join(parts[i] for i in sorted(parts))
    return head, body


def encode(tok, df, c, max_len):
    pays = [json.loads(p) for p in df.payload.values]
    verts = df.vertical.values
    out = []
    for d, mi, a, t in zip(c.d.values, c.mi.values, c.a.values, c.text.values):
        head, body = render(tok, pays[d], verts[d], mi, a, a + len(t), max_len)
        out.append(tok(head, body, truncation='only_second', max_length=max_len)['input_ids'])
    return out


def patch_deberta_amp():
    """transformers' DeBERTa (v1) fills masked attention scores with finfo(query.dtype).min; under autocast the query
    is fp32 (fp32 bias added) while the scores are bf16/fp16, so the fill overflows. Use the scores' own dtype."""
    import inspect, textwrap
    import transformers.models.deberta.modeling_deberta as md
    cls = md.DisentangledSelfAttention
    if getattr(cls, '_amp_patched', False):
        return
    src = textwrap.dedent(inspect.getsource(cls.forward))
    bad = 'torch.finfo(query_layer.dtype).min'
    assert src.count(bad) == 1, 'unexpected DeBERTa source, patch not applied'
    ns = {}
    exec(compile(src.replace(bad, 'torch.finfo(attention_scores.dtype).min'), md.__file__, 'exec'), md.__dict__, ns)
    cls.forward = ns['forward']
    cls._amp_patched = True


class Scorer(nn.Module):
    def __init__(self, name, n_vocab, mark_ids, random_init=False, revision=None):
        super().__init__()
        if random_init:  # smoke tests and loading saved scorers
            self.enc = AutoModel.from_config(AutoConfig.from_pretrained(name))
        else:
            self.enc = AutoModel.from_pretrained(name, revision=revision, use_safetensors=True)
        if self.enc.config.model_type == 'deberta':
            patch_deberta_amp()
        if n_vocab > self.enc.get_input_embeddings().weight.shape[0]:
            self.enc.resize_token_embeddings(n_vocab)
        self.mark_ids = mark_ids
        h = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(3 * h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(self, ids, att):
        hs = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        cls = hs[:, 0]
        reps = [cls]
        for mid in self.mark_ids:
            m = (ids == mid)
            has = m.any(1)
            pos = m.float().argmax(1)
            g = hs[torch.arange(len(ids), device=ids.device), pos]
            reps.append(torch.where(has[:, None], g, cls))
        return self.head(torch.cat(reps, -1).float()).squeeze(-1)


def batches(lens, bs, shuffle, rng):
    idx = np.arange(len(lens))
    if not shuffle:
        idx = idx[np.argsort(lens)]
        return [idx[i:i + bs] for i in range(0, len(idx), bs)]
    rng.shuffle(idx)
    out = []
    for i in range(0, len(idx), bs * 64):  # sort inside large chunks: little padding, still random
        ch = idx[i:i + bs * 64]
        ch = ch[np.argsort(lens[ch])]
        out += [ch[j:j + bs] for j in range(0, len(ch), bs)]
    rng.shuffle(out)
    return out


def collate(encs, pad_id):
    n = max(len(e) for e in encs)
    ids = torch.full((len(encs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(encs), n), dtype=torch.long)
    for k, e in enumerate(encs):
        ids[k, :len(e)] = torch.tensor(e); att[k, :len(e)] = 1
    return ids, att


def score(model, enc, bs, pad, dev, amp_dtype):
    model.eval()
    lens = np.array([len(e) for e in enc])
    out = np.zeros(len(enc))
    with torch.no_grad():
        for b in batches(lens, bs, False, None):
            ids, att = collate([enc[j] for j in b], pad)
            with torch.autocast(device_type='cuda', dtype=amp_dtype or torch.float32, enabled=dev == 'cuda' and amp_dtype is not None):
                out[b] = model(ids.to(dev), att.to(dev)).float().cpu().numpy()
    return out


def run_fold(args, tok, mark_ids, enc_tr, y_tr, eval_sets, seed, log):
    model, dev, amp_dtype = train_model(args, tok, mark_ids, enc_tr, y_tr, seed, log)
    outs = [score(model, e, args.bs * 4, tok.pad_token_id, dev, amp_dtype) for e in eval_sets]
    del model
    torch.cuda.empty_cache()
    return outs


def train_model(args, tok, mark_ids, enc_tr, y_tr, seed, log):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.RandomState(seed)
    dev = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': None}[args.amp]
    model = Scorer(args.model, len(tok), mark_ids, args.random_init, args.revision).to(dev)
    if args.freeze_emb:  # large-vocabulary models: no Adam state for the 250k x 1024 word embedding matrix
        model.enc.get_input_embeddings().weight.requires_grad_(False)
    if args.grad_ckpt:
        model.enc.gradient_checkpointing_enable()
    pad = tok.pad_token_id
    lens = np.array([len(e) for e in enc_tr])
    nb = len(batches(lens, args.bs, True, np.random.RandomState(0)))
    steps = args.epochs * nb
    if args.max_steps:
        steps = min(steps, args.max_steps)
    no_decay = ('bias', 'LayerNorm.weight', 'norm.weight', 'layernorm')
    enc_p = [(n, p) for n, p in model.enc.named_parameters() if p.requires_grad]
    groups = [
        {'params': [p for n, p in enc_p if not any(x in n for x in no_decay)], 'weight_decay': 0.01, 'lr': args.lr},
        {'params': [p for n, p in enc_p if any(x in n for x in no_decay)], 'weight_decay': 0.0, 'lr': args.lr},
        {'params': model.head.parameters(), 'weight_decay': 0.0, 'lr': args.lr * args.head_lr_mult},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, (steps - s) / max(1, steps - warm)))
    lossf = nn.BCEWithLogitsLoss()
    y_t = torch.tensor(y_tr, dtype=torch.float)
    use_amp = dev == 'cuda' and amp_dtype is not None
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and amp_dtype == torch.float16)
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        model.train()
        tot, nn_ = 0.0, 0
        for b in batches(lens, args.bs, True, rng):
            ids, att = collate([enc_tr[j] for j in b], pad)
            ids, att, y = ids.to(dev), att.to(dev), y_t[b].to(dev)
            with torch.autocast(device_type='cuda', dtype=amp_dtype or torch.float32, enabled=use_amp):
                logit = model(ids, att)
            loss = lossf(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); nn_ += 1; step += 1
            if step % 100 == 0 and dev == 'cuda':
                torch.cuda.empty_cache()  # variable-length batches fragment the allocator cache; keep VRAM headroom
            if step % 300 == 0:
                log(f'  ep {ep} step {step}/{steps} loss {tot / nn_:.4f} {time.time() - t0:.0f}s')
            if step >= steps:
                break
        if step >= steps:
            break
    del opt
    torch.cuda.empty_cache()
    return model, dev, amp_dtype


def save_scorer(model, tok, out_dir, meta):
    """Weights in bf16 safetensors + tokenizer (with the span markers) + encoder config + meta: loadable offline."""
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    tok.save_pretrained(out_dir)
    model.enc.config.save_pretrained(out_dir)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().clone().cpu() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(out_dir, 'scorer.safetensors'))
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def load_scorer(model_dir, dev):
    from safetensors.torch import load_file
    meta = json.load(open(os.path.join(model_dir, 'meta.json'), encoding='utf-8'))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Scorer(model_dir, len(tok), meta['mark_ids'], random_init=True)
    model.load_state_dict({k: v.float() for k, v in load_file(os.path.join(model_dir, 'scorer.safetensors')).items()})
    return model.to(dev).eval(), tok, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('work')
    ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--max-len', type=int, default=384); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=3e-5); ap.add_argument('--head-lr-mult', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--amp', default='bf16', choices=['bf16', 'fp16', 'fp32'])
    ap.add_argument('--revision', default=None, help='model repo revision (e.g. a safetensors conversion branch)')
    ap.add_argument('--tok-kwargs', default='{}', help='JSON tokenizer options, e.g. {"do_lower_case": false}')
    ap.add_argument('--freeze-emb', action='store_true', help='freeze the word embedding matrix')
    ap.add_argument('--grad-ckpt', action='store_true', help='gradient checkpointing (less memory, slower)')
    ap.add_argument('--random-init', action='store_true', help='smoke test without pretrained weights')
    ap.add_argument('--prune', type=float, default=0.0, help='skip candidates with stage-1 score below this')
    ap.add_argument('--full-fit', action='store_true', help='train one model on all labelled data and save it')
    ap.add_argument('--only-folds', default='', help='comma list of folds to run')
    args = ap.parse_args()
    W = args.work
    out_dir = os.path.join(W, f'bert_{args.tag}'); os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'log.txt'), 'a', encoding='utf-8')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    log(f'== {time.strftime("%Y-%m-%d %H:%M")} {vars(args)}')

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, **json.loads(args.tok_kwargs))
    new = [t for t in (L, R) if len(tok.tokenize(t)) != 1 or tok.tokenize(t) == [tok.unk_token]]
    if new:
        tok.add_tokens(new, special_tokens=True)
    mark_ids = [tok.convert_tokens_to_ids(t) for t in (L, R)]
    log(f'markers {mark_ids} new={new}; example: {tok.tokenize(f"за {L} 1500 р {R} отдадите")}')

    data = {s: pd.read_csv(os.path.join(args.data, f'{s}.csv'), dtype=str, keep_default_na=False) for s in ('train', 'val', 'test')}
    cand = {s: pd.read_pickle(os.path.join(W, f'cand_{s}.pkl')) for s in ('train', 'val', 'test')}
    # labelled pool = train + val dialogs
    ntr = len(data['train'])
    lab_df = pd.concat([data['train'], data['val']], ignore_index=True)
    lab_c = pd.concat([cand['train'], cand['val'].assign(d=cand['val'].d + ntr)], ignore_index=True)
    if args.limit:
        lab_c = lab_c[lab_c.d < args.limit].reset_index(drop=True)
    te_c = cand['test']
    # optional pruning by stage-1 scores (stage1.py): obviously wrong candidates are not worth a transformer pass
    keep_lab = np.ones(len(lab_c), bool); keep_te = np.ones(len(te_c), bool)
    if args.prune > 0:
        keep_lab = np.load(os.path.join(W, 'stage1_lab.npy'))[:len(lab_c)] >= args.prune
        keep_te = np.load(os.path.join(W, 'stage1_test.npy')) >= args.prune
        log(f'prune < {args.prune}: keep lab {keep_lab.mean():.3f} ({int(lab_c.y.values[keep_lab].sum())} of {int(lab_c.y.sum())} positives), test {keep_te.mean():.3f}')
    lab_k, te_k = np.where(keep_lab)[0], np.where(keep_te)[0]
    cache = os.path.join(out_dir, f'enc_{args.max_len}_p{args.prune}.pkl')
    if os.path.exists(cache) and not args.limit:
        enc_lab, enc_te = pd.read_pickle(cache)
    else:
        t0 = time.time()
        enc_lab = encode(tok, lab_df, lab_c.iloc[lab_k], args.max_len)
        enc_te = encode(tok, data['test'], te_c.iloc[te_k], args.max_len)
        if not args.limit:
            pd.to_pickle((enc_lab, enc_te), cache)
        log(f'encoded {len(enc_lab)} + {len(enc_te)} in {time.time() - t0:.0f}s')
    lens = np.array([len(e) for e in enc_lab])
    log(f'tokens: mean {lens.mean():.0f} p50 {np.median(lens):.0f} p95 {np.quantile(lens, 0.95):.0f} at-cap {(lens >= args.max_len).mean():.3f}')
    y = (lab_c.y.values[lab_k] > 0).astype(np.float32)
    groups = lab_df.payload.values[lab_c.d.values[lab_k]]  # identical dialogs share a fold
    folds = list(GroupKFold(args.folds, shuffle=True, random_state=args.seed).split(lab_k, groups=groups))
    if args.full_fit:
        # one model on all labelled candidates, saved for predict.py (new data); also scores test for a sanity check
        out_m = os.path.join(W, 'models', args.tag)
        if os.path.exists(os.path.join(out_m, 'scorer.safetensors')):
            log('full-fit model exists, skip'); return
        t0 = time.time()
        model, dev, amp_dtype = train_model(args, tok, mark_ids, enc_lab, y, args.seed * 100 + 99, log)
        meta = dict(base_model=args.model, mark_ids=mark_ids, max_len=args.max_len, prune=args.prune, amp=args.amp,
                    bs=args.bs, tag=args.tag)
        save_scorer(model, tok, out_m, meta)
        st = score(model, enc_te, args.bs * 4, tok.pad_token_id, dev, amp_dtype)
        full = np.full(len(te_c), -12.0); full[te_k] = st
        np.save(os.path.join(W, f'ext_{args.tag}_test_full.npy'), full)
        log(f'full-fit done in {time.time() - t0:.0f}s, saved to {out_m}')
        return
    only = {int(x) for x in args.only_folds.split(',') if x}
    for k, (a, b) in enumerate(folds):
        if only and k not in only:
            continue
        fn = os.path.join(out_dir, f'fold{k}.npz')
        if os.path.exists(fn):
            log(f'fold {k} done, skip'); continue
        log(f'fold {k}: train cands {len(a)}, oof cands {len(b)}')
        t0 = time.time()
        o_lab, o_te = run_fold(args, tok, mark_ids, [enc_lab[i] for i in a], y[a],
                               [[enc_lab[i] for i in b], enc_te], args.seed * 100 + k, log)
        tmp = fn + '.tmp.npz'
        np.savez(tmp, idx=lab_k[b], oof=o_lab, test=o_te)
        os.replace(tmp, fn)
        from sklearn.metrics import roc_auc_score
        log(f'fold {k} done in {time.time() - t0:.0f}s, oof AUC {roc_auc_score(y[b], o_lab):.4f}')
    if all(os.path.exists(os.path.join(out_dir, f'fold{k}.npz')) for k in range(args.folds)):
        fill = -12.0  # pruned candidates: "certainly not the answer"
        oof = np.full(len(lab_c), fill); te = []
        for k in range(args.folds):
            z = np.load(os.path.join(out_dir, f'fold{k}.npz'))
            oof[z['idx']] = z['oof']; te.append(z['test'])
        te_full = np.full(len(te_c), fill); te_full[te_k] = np.mean(te, 0)
        te_folds = np.full((args.folds, len(te_c)), fill)
        for k in range(args.folds):
            te_folds[k, te_k] = te[k]
        if args.limit:
            log('limit run: not saving ext scores'); return
        ntr_c = len(cand['train'])
        np.save(os.path.join(W, f'ext_{args.tag}_train.npy'), oof[:ntr_c])
        np.save(os.path.join(W, f'ext_{args.tag}_val.npy'), oof[ntr_c:])
        np.save(os.path.join(W, f'ext_{args.tag}_test.npy'), te_full)
        np.save(os.path.join(W, f'ext_{args.tag}_test_folds.npy'), te_folds)  # per fold model, for make_answer
        log(f'saved ext scores {args.tag}')


if __name__ == '__main__':
    main()
