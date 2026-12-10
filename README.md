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
tar -xzf uncertainty.tar.gz                              # -> uncertainty/beauty/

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
| Step 2: uncertainty (Beauty) | skip, use the shipped files | skip, use the shipped files |
| Step 2: uncertainty (Yelp, Book) | required | required |

**Step 1: backbone warm-up**

```bash
python main.py --d <dataset> --b <backbone> --m backbone --rs <seed> \
  --ckpt_folder ./ckpt/backbone/<dataset>/<backbone>
```

**Step 2: uncertainty estimation** (Yelp and Book only; requires the Step 1 checkpoint)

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

## 4. Implementation notes

Some details of the released code, which produced the reported results, differ from the paper's description:

- **Negative sampling (Sec 4.2.3).** Random negatives and LLM-mispredicted hard samples are concatenated, sorted by item ID, and truncated to the sequence length. This is not an explicit 1 random + 1 hard negative per session.
- **Value projection (Eq 8).** `v_proj` is defined but not applied; intent embeddings are aggregated directly.
- **Label enrichment (Eq 14).** Self and neighbor labels are combined with an element-wise max followed by a 0.5 threshold, not an average.
- **Uncertainty (Eq 3).** The target-item term uses the Bernoulli entropy of the target probability, not its negative log-probability. The shipped uncertainty files were generated this way.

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
