#!/usr/bin/env bash
set -euo pipefail

backbone=$1      # GRU4Rec | SASRec | BERT4Rec
use_sem=$2       # True | False

# 1) backbone
case "$backbone" in
  SASRec)
    case "$use_sem" in
      True)
        cmd="python -u main.py --d beauty --b SASRec --m SPRINT \
          --lr 0.0015 --reg 1e-1 --dr 0.4 --ns 2 \
          --use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 10 \
          --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 1"
        ;;
      False)
        cmd="python -u main.py --d beauty --b SASRec --m SPRINT \
          --lr 0.0035 --reg 5e-5 --dr 0.25 --ns 2 \
          --no-use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
          --tau 1 --use_fine --use_ni --use_pi --rank_q 1 --rs 3"
        ;;
      *)
        echo "Error: use_sem must be True or False."
        exit 1
        ;;
    esac
    ;;
  BERT4Rec)
    case "$use_sem" in
      True)
        cmd="python -u main.py --d beauty --b BERT4Rec --m SPRINT \
          --lr 0.002 --reg 5e-6 --dr 0.05 --ns 2 \
          --use_sem --use_fine --use_ni --use_pi \
          --ortho_lambda 1e-1 --intent_lambda 1e-2 \
          --num_k 5 --tau 40  --rs 3 --rank_q 1"
        ;;
      False)
        cmd="python -u main.py --d beauty --b BERT4Rec --m SPRINT \
          --lr 0.002 --reg 5e-6 --dr 0.2 --ns 2 \
          --no-use_sem --use_fine --use_ni --use_pi \
          --ortho_lambda 1e-1 --intent_lambda 1e-2 \
          --num_k 5 --tau 40  --rs 0 --rank_q 1"
        ;;
      *)
        echo "Error: use_sem must be True or False."
        exit 1
        ;;
    esac
    ;;
  *)
    echo "Error: backbone must be one of GRU4Rec, SASRec, BERT4Rec."
    exit 1
    ;;
esac

# 2) 실행
echo "Running: $cmd"
eval "$cmd"