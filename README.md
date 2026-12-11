# SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation

Official code for **SPRINT** (SIGIR 2026).

<p align="center">
  <img src="method.png" width="100%">
</p>

## 1. Setup

```bash
conda env create -f env.yml
conda activate SPRINT
```

Python 3.10, PyTorch 2.5.1, CUDA 12.1.

## 2. Data

```bash
# Beauty (included in this repo)
mkdir -p dataset && tar -xzf dataset.tar.gz -C dataset   # -> dataset/beauty/
tar -xzf uncertainty.tar.gz                              # -> uncertainty/<data>/<backbone>/ (all datasets)

# Yelp and Book (download from Releases: https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26/releases/tag/v1.0)
tar -xzf dataset_yelp.tar.gz                             # -> dataset/yelp/
tar -xzf dataset_book.tar.gz                             # -> dataset/book/
```

The code reads data from `./dataset/<dataset>/`.

## 3. Run

| | SPRINT | SPRINT+LE |
|---|---|---|
| `run.sh` flag | `False` | `True` |
| Step 1: backbone warm-up | required | not used (see note) |
| Step 2: uncertainty | skip, use the shipped files | skip, use the shipped files |

**Step 1: backbone warm-up**

```bash
python main.py --d <dataset> --b <backbone> --m backbone --rs <seed> \
  --ckpt_folder ./ckpt/backbone/<dataset>/<backbone>
```

**Step 2: uncertainty estimation** (optional; the shipped files in uncertainty.tar.gz were generated this way)

```bash
PYTHONPATH=. python analysis/uncertainty.py --d <dataset> --b <backbone> --rs <seed>
```

**Step 3: SPRINT training**

```bash
./run.sh <dataset> <backbone> <True|False>   # e.g. ./run.sh beauty SASRec False
```

Notes:
- `<dataset>`: `beauty`, `yelp`, `book`. `<backbone>`: `SASRec`, `BERT4Rec`.
- Reported numbers are the mean over seeds 0-4. `run.sh` uses `--rs 0`; change it to run other seeds.
- The Beauty test set has only 465 sessions, so single-seed results vary substantially.
- SPRINT+LE halves the hidden size, so the 64-d Step 1 checkpoint does not match and the backbone starts from random initialization. This is expected.
- Check the log for `Warmup backbone not found` when running SPRINT. If it appears, Step 1 was skipped.

## 4. Code update (December 2026)

The initial release differed from the paper in four places. The code now follows the paper:

- **Negative sampling (Sec 4.2.3):** one random and one hard negative (an item mispredicted in the P&C loop) per session; two random negatives if no hard negative exists.
- **Value projection (Eq 8):** intent embeddings are projected by `W_v` before aggregation.
- **Label enrichment (Eq 14):** self and neighbor labels are averaged.
- **Uncertainty (Eq 3):** the target-item term is the negative log-probability. The shipped uncertainty files were regenerated accordingly.

Hyperparameters were re-selected on the validation set for three settings (see `run.sh`).
Results with the updated code (mean over seeds 0-4, H@20 / N@20):

| Dataset | Backbone | SPRINT | SPRINT (paper) | SPRINT+LE | SPRINT+LE (paper) |
|---|---|---|---|---|---|
| Beauty | SASRec | 0.1174 / 0.0468 | 0.0740 / 0.0316 | 0.1015 / 0.0385 | 0.0568 / 0.0270 |
| Beauty | BERT4Rec | 0.0555 / 0.0259 | 0.0680 / 0.0316 | 0.0903 / 0.0381 | 0.0817 / 0.0372 |
| Yelp | SASRec | 0.1447 / 0.0599 | 0.1272 / 0.0535 | 0.1494 / 0.0615 | 0.1263 / 0.0519 |
| Yelp | BERT4Rec | 0.1525 / 0.0631 | 0.1550 / 0.0644 | 0.1579 / 0.0661 | 0.1577 / 0.0671 |
| Book | SASRec | 0.1398 / 0.0624 | 0.0796 / 0.0352 | 0.0900 / 0.0383 | 0.0378 / 0.0170 |
| Book | BERT4Rec | 0.1112 / 0.0591 | 0.1196 / 0.0655 | 0.1261 / 0.0666 | 0.1250 / 0.0676 |

Most settings match or exceed the reported results; SPRINT with BERT4Rec on Beauty and Book is slightly lower.
The code used for the paper's results is available at commit `7faad43`.

## Citation

```bibtex
@inproceedings{lee2026sprint,
  author    = {Lee, Gyuseok and Kweon, Wonbin and Yue, Zhenrui and Liu, Yaokun and Liu, Yifan and Yoon, Susik and Wang, Dong and Kang, SeongKu},
  title     = {SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation},
  booktitle = {Proceedings of the 49th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  series    = {SIGIR '26},
  year      = {2026},
  pages     = {902--912},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3805712.3809756}
}
```
