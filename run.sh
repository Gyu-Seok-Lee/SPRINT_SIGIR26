#!/usr/bin/env bash
set -euo pipefail

dataset=$1       # beauty | yelp | book
backbone=$2      # SASRec | BERT4Rec
use_sem=$3       # True | False

case "$dataset" in
  beauty)
    case "$backbone" in
      SASRec)
        case "$use_sem" in
          True)
            cmd="python -u main.py --d beauty --b SASRec --m SPRINT \
              --lr 0.0035 --reg 5e-5 --dr 0.25 --ns 2 \
              --use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 10 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          False)
            cmd="python -u main.py --d beauty --b SASRec --m SPRINT \
              --lr 0.0035 --reg 5e-5 --dr 0.25 --ns 2 \
              --no-use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          *) echo "Error: use_sem must be True or False."; exit 1 ;;
        esac
        ;;
      BERT4Rec)
        case "$use_sem" in
          True)
            cmd="python -u main.py --d beauty --b BERT4Rec --m SPRINT \
              --lr 0.004 --reg 5e-6 --dr 0.05 --ns 2 \
              --use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          False)
            cmd="python -u main.py --d beauty --b BERT4Rec --m SPRINT \
              --lr 0.0035 --reg 5e-5 --dr 0.25 --ns 2 \
              --no-use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          *) echo "Error: use_sem must be True or False."; exit 1 ;;
        esac
        ;;
      *) echo "Error: backbone must be one of SASRec, BERT4Rec."; exit 1 ;;
    esac
    ;;
  yelp)
    case "$backbone" in
      SASRec)
        case "$use_sem" in
          True)
            cmd="python -u main.py --d yelp --b SASRec --m SPRINT \
              --lr 0.001 --reg 1e-3 --dr 0.1 --ns 2 \
              --use_sem --ortho_lambda 1e-2 --intent_lambda 1e-2 --num_k 10 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          False)
            cmd="python -u main.py --d yelp --b SASRec --m SPRINT \
              --lr 0.001 --reg 1e-3 --dr 0.2 --ns 2 \
              --no-use_sem --ortho_lambda 1e-2 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          *) echo "Error: use_sem must be True or False."; exit 1 ;;
        esac
        ;;
      BERT4Rec)
        case "$use_sem" in
          True)
            cmd="python -u main.py --d yelp --b BERT4Rec --m SPRINT \
              --lr 0.001 --reg 1e-4 --dr 0.3 --ns 2 \
              --use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          False)
            cmd="python -u main.py --d yelp --b BERT4Rec --m SPRINT \
              --lr 0.0015 --reg 5e-4 --dr 0.3 --ns 2 \
              --no-use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          *) echo "Error: use_sem must be True or False."; exit 1 ;;
        esac
        ;;
      *) echo "Error: backbone must be one of SASRec, BERT4Rec."; exit 1 ;;
    esac
    ;;
  book)
    case "$backbone" in
      SASRec)
        case "$use_sem" in
          True)
            cmd="python -u main.py --d book --b SASRec --m SPRINT \
              --lr 0.004 --reg 1e-4 --dr 0.4 --ns 2 \
              --use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 20 \
              --tau 160 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          False)
            cmd="python -u main.py --d book --b SASRec --m SPRINT \
              --lr 0.001 --reg 1e-5 --dr 0.3 --ns 2 \
              --no-use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 15 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          *) echo "Error: use_sem must be True or False."; exit 1 ;;
        esac
        ;;
      BERT4Rec)
        case "$use_sem" in
          True)
            cmd="python -u main.py --d book --b BERT4Rec --m SPRINT \
              --lr 0.005 --reg 1e-4 --dr 0.05 --ns 2 \
              --use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          False)
            cmd="python -u main.py --d book --b BERT4Rec --m SPRINT \
              --lr 0.001 --reg 5e-5 --dr 0.25 --ns 2 \
              --no-use_sem --ortho_lambda 1e-1 --intent_lambda 1e-2 --num_k 5 \
              --tau 40 --use_fine --use_ni --use_pi --rank_q 1 --rs 0"
            ;;
          *) echo "Error: use_sem must be True or False."; exit 1 ;;
        esac
        ;;
      *) echo "Error: backbone must be one of SASRec, BERT4Rec."; exit 1 ;;
    esac
    ;;
  *) echo "Error: dataset must be one of beauty, yelp, book."; exit 1 ;;
esac

echo "Running: $cmd"
eval "$cmd"
