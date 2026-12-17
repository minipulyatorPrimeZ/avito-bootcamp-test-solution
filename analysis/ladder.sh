#!/usr/bin/env bash
# Ablation ladder under identical conditions (deterministic, 5 LightGBM seeds, same folds): CV + holdout val per rung.
# usage: bash ladder.sh DATA WORK rung...   rungs: base charlr tiny2 mbert deb more xlmr rrl final
set -uo pipefail
DATA=$1; WORK=$2; shift 2
SRC="$(cd "$(dirname "$0")/../src" && pwd)"
export PYTHONIOENCODING=utf-8
for R in "$@"; do
  case $R in
    base)  A="--no-cand-lr" ;;
    charlr) A="" ;;
    tiny2) A="--extra $WORK/ext_tiny2" ;;
    mbert) A="--extra $WORK/ext_tiny2 --extra $WORK/ext_mbert" ;;
    deb)   A="--extra $WORK/ext_tiny2 --extra $WORK/ext_mbert --extra $WORK/ext_deb" ;;
    more)  A="--extra $WORK/ext_tiny2 --extra $WORK/ext_mbert --extra $WORK/ext_mbert2 --extra $WORK/ext_deb --extra $WORK/ext_rubert" ;;
    xlmr)  A="--extra $WORK/ext_tiny2 --extra $WORK/ext_mbert --extra $WORK/ext_mbert2 --extra $WORK/ext_deb --extra $WORK/ext_rubert --extra $WORK/ext_xlmr" ;;
    rrl)   A="--extra $WORK/ext_tiny2 --extra $WORK/ext_mbert --extra $WORK/ext_mbert2 --extra $WORK/ext_deb --extra $WORK/ext_rubert --extra $WORK/ext_xlmr --extra $WORK/ext_rrl" ;;
    final) A="--extra $WORK/ext_tiny2 --extra $WORK/ext_mbert --extra $WORK/ext_deb --extra $WORK/ext_xlmr --extra $WORK/ext_rrl" ;;
    *) echo "unknown rung $R"; continue ;;
  esac
  echo "== $R"
  "${PYTHON:-python}" "$SRC/evaluate.py" "$DATA" "$WORK" --cv --seeds 5 $A --tag L_$R 2>&1 | grep "macro"
done
