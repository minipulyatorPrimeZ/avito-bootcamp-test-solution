#!/usr/bin/env bash
# Full pipeline: folder with train.csv / val.csv / test.csv  ->  answer.csv (+ saved models for src/predict.py)
# usage: PYTHON=python bash run_all.sh DATA_DIR WORK_DIR OUT_CSV
# Time on RTX 3060 12 GB + 12 CPU cores: ~5 h (stage 1 ~15 min, k-fold transformers ~3 h, full-data refits ~45 min,
# evaluation + answer ~30 min).
set -euo pipefail
DATA=${1:-data}; WORK=${2:-work}; OUT=${3:-answer.csv}
mkdir -p "$WORK"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=${PYTHON:-python}
SRC="$(cd "$(dirname "$0")" && pwd)/src"

# 1. candidates + stage-1 stack (rules, LightGBM, TF-IDF models). Its out-of-fold scores decide which candidates
#    the base-size transformers look at (score < 0.001: 63% of candidates, 0.3% of the correct answers).
"$PY" "$SRC/stage1.py" "$DATA" "$WORK"

# 2. transformer cross-encoders, 5-fold over train+val: out-of-fold scores for train/val, per-fold scores for test
T2="--model cointegrated/rubert-tiny2 --tag tiny2 --epochs 3 --bs 32 --lr 1e-4 --max-len 512"
MB="--model deepvk/RuModernBERT-base --tag mbert --prune 0.001 --epochs 3 --bs 16 --lr 4e-5 --max-len 512"
DB="--model deepvk/deberta-v1-base --tag deb --prune 0.001 --epochs 3 --bs 16 --lr 2.5e-5 --head-lr-mult 3 --max-len 512 --seed 1"
for M in "$T2" "$MB" "$DB"; do "$PY" "$SRC/bert_ranker.py" "$DATA" "$WORK" $M; done

# 3. the same transformers refit on all labelled data and saved (only needed by src/predict.py for new dialogs)
for M in "$T2" "$MB" "$DB"; do "$PY" "$SRC/bert_ranker.py" "$DATA" "$WORK" $M --full-fit; done

EXTRA="--extra $WORK/ext_tiny2 --extra $WORK/ext_mbert --extra $WORK/ext_deb"

# 4. local quality check: holdout val (ranker on train only) + 5-fold CV over train+val
"$PY" "$SRC/evaluate.py" "$DATA" "$WORK" --cv --seeds 5 $EXTRA --tag final

# 5. final ranker on train+val, thresholds from CV, answer.csv with format check, models for predict.py
"$PY" "$SRC/make_answer.py" "$DATA" "$WORK" "$OUT" --seeds 5 $EXTRA
