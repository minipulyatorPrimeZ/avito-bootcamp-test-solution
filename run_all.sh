#!/usr/bin/env bash
# Full pipeline: folder with train.csv / val.csv / test.csv  ->  answer.csv (+ saved models for src/predict.py)
# usage: PYTHON=python bash run_all.sh DATA_DIR WORK_DIR OUT_CSV
#        MODELS="tiny2 mbert deb" PYTHON=python bash run_all.sh ...   # lighter variant: CV 0.878 instead of 0.892, ~5 h
# Time on RTX 3060 12 GB + 12 CPU cores, the five cross-encoders of the final model: ~11 h (stage 1 ~15 min,
# k-fold transformers ~8.5 h, full-data refits ~2 h, evaluation + answer ~30 min).
# mbert2 and rubert below are not in the final model (they only enter the ablation ladder, analysis/ladder.sh).
set -euo pipefail
DATA=${1:-data}; WORK=${2:-work}; OUT=${3:-answer.csv}
MODELS=${MODELS:-"tiny2 mbert deb xlmr rrl"}
mkdir -p "$WORK"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=${PYTHON:-python}
SRC="$(cd "$(dirname "$0")" && pwd)/src"

# 1. candidates + stage-1 stack (rules, LightGBM, TF-IDF models). Its out-of-fold scores decide which candidates
#    the larger transformers look at (score < 0.001: 63% of candidates, 0.3% of the correct answers).
"$PY" "$SRC/stage1.py" "$DATA" "$WORK"

# 2. transformer cross-encoders (model revisions pinned to the commits that were used). Each call trains 5 folds over
#    train+val (out-of-fold scores for train/val, per-fold scores for test); with --full-fit it trains one model on
#    all labelled data and saves it for src/predict.py.
ce() { "$PY" "$SRC/bert_ranker.py" "$DATA" "$WORK" "$@"; }
tiny2()  { ce --model cointegrated/rubert-tiny2 --revision e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae --tag tiny2 \
              --epochs 3 --bs 32 --lr 1e-4 --max-len 512 "$@"; }
mbert()  { ce --model deepvk/RuModernBERT-base --revision 797f7ff2a4c6e873525e7c3f0a2afb5746bd226f --tag mbert \
              --prune 0.001 --epochs 3 --bs 16 --lr 4e-5 --max-len 512 "$@"; }
mbert2() { ce --model deepvk/RuModernBERT-base --revision 797f7ff2a4c6e873525e7c3f0a2afb5746bd226f --tag mbert2 \
              --prune 0.001 --epochs 3 --bs 16 --lr 4e-5 --max-len 512 --seed 2 "$@"; }
deb()    { ce --model deepvk/deberta-v1-base --revision bdd30b0e19757e6940c92c7aff19e8fc0a60dff4 --tag deb \
              --prune 0.001 --epochs 3 --bs 16 --lr 2.5e-5 --head-lr-mult 3 --max-len 512 --seed 1 "$@"; }
# ruBert-base: safetensors conversion (PR #8 of the model repo: transformers 5 with torch < 2.6 refuses .bin weights);
# the vocabulary is cased, so lower-casing is switched off
rubert() { ce --model ai-forever/ruBert-base --revision 5d5ff77c00c76b9304231b49567d102c8151f53e \
              --tok-kwargs '{"do_lower_case": false}' --tag rubert \
              --prune 0.001 --epochs 3 --bs 16 --lr 3e-5 --head-lr-mult 3 --max-len 512 --seed 3 "$@"; }
# XLM-R-large on 12 GB: frozen word embeddings (256M of its 560M parameters) + gradient checkpointing
xlmr()   { ce --model FacebookAI/xlm-roberta-large --revision c23d21b0620b635a76227c604d44e43a9f0ee389 --tag xlmr \
              --prune 0.001 --epochs 3 --bs 16 --lr 1e-5 --head-lr-mult 3 --max-len 512 --freeze-emb --grad-ckpt \
              --seed 4 "$@"; }
# ruRoberta-large: safetensors conversion (PR #5 of the model repo). Its tokenizer pads with id 0, while the config
# says pad_token_id 1 (the id of <s>), as in pretraining - kept as is; the two marker tokens take unused rows of the
# embedding matrix, so it is not resized
rrl()    { ce --model ai-forever/ruRoberta-large --revision cc30a74bcda300cab3dacede42fd995094203403 --tag rrl \
              --prune 0.001 --epochs 3 --bs 16 --lr 1e-5 --head-lr-mult 3 --max-len 512 --grad-ckpt --seed 5 "$@"; }
for M in $MODELS; do $M; done

# 3. the same transformers refit on all labelled data (only needed by src/predict.py for new dialogs)
for M in $MODELS; do $M --full-fit; done

EXTRA=(); for M in $MODELS; do EXTRA+=(--extra "$WORK/ext_$M"); done

# 4. local quality check: holdout val (ranker on train only) + 5-fold CV over train+val
"$PY" "$SRC/evaluate.py" "$DATA" "$WORK" --cv --seeds 5 "${EXTRA[@]}" --tag final

# 5. final ranker on train+val, thresholds from CV, answer.csv with format check, models for predict.py
"$PY" "$SRC/make_answer.py" "$DATA" "$WORK" "$OUT" --seeds 5 "${EXTRA[@]}"
