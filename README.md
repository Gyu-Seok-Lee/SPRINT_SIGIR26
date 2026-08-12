# SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation

This repository provides the source code of our paper: **"SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation"**, accepted at **SIGIR 2026**.

<p align="center">
  <img src="method.png" width="100%">
</p>

---

## Environment Setup

```bash
# Create the Conda environment
conda env create -f env.yml

# Activate the environment
conda activate SPRINT
```

**Requirements**: Python 3.10, PyTorch 2.5.1, CUDA 12.1

---

## Dataset

1. **Unzip the dataset and uncertainty files**

   ```bash
   tar -xzvf dataset.tar.gz
   tar -xzvf uncertainty.tar.gz
   ```

   The repository includes the **Beauty** dataset. Yelp and Book datasets can be downloaded from the [Releases](https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26/releases/tag/v1.0) page.

   ```bash
   # Download and extract Yelp and Book datasets
   tar -xzvf dataset_yelp.tar.gz
   tar -xzvf dataset_book.tar.gz
   ```

---

## Usage

The full pipeline consists of three stages that must be run **in order**.

| Argument | Options |
|----------|---------|
| `dataset` | `beauty`, `yelp`, `book` |
| `backbone` | `SASRec`, `BERT4Rec` |
| `use_LLM_embeddings` | `True` (SPRINT+LE), `False` (SPRINT) |

### Step 1 — Backbone warm-up training

Train the backbone recommender and save its checkpoint to
`./ckpt/backbone/<dataset>/<backbone>/rs_<seed>.pth`, which the next step loads.

```bash
python main.py --d <dataset> --b <backbone> --m backbone --rs <seed> \
  --ckpt_folder ./ckpt/backbone/<dataset>/<backbone>
```

> The `--ckpt_folder` argument is required — without it the checkpoint is not saved
> and Step 2 fails with `FileNotFoundError`.

### Step 2 — Uncertainty estimation

Generate the per-session uncertainty scores (`rank_rrf`) to
`./uncertainty/<dataset>/<backbone>/rs_<seed>.csv`.

```bash
PYTHONPATH=. python analysis/uncertainty.py --d <dataset> --b <backbone> --rs <seed>
```

> `PYTHONPATH=.` is needed so the script (under `analysis/`) can import the
> repository-root modules (`data_loader`, `utils`, `load_method`).
>
> **This step is mandatory.** `run.sh` uses `--rank_q 1` for all three datasets, so
> Step 3 reads the uncertainty CSV produced here. The Beauty uncertainty CSVs are
> shipped in `uncertainty.tar.gz`, but **Yelp and Book have no shipped CSVs — skipping
> this step means `run.sh` cannot run on Yelp/Book** (it dies with `FileNotFoundError`).

### Step 3 — SPRINT training

```bash
./run.sh <dataset> <backbone> <use_LLM_embeddings>
```

**Examples**:

```bash
# SPRINT with SASRec on Beauty
./run.sh beauty SASRec False

# SPRINT+LE with BERT4Rec on Beauty
./run.sh beauty BERT4Rec True
```

---

## Reproducibility

> **Note:** The beauty test set contains 465 sessions, so single-seed results vary
> substantially (CoV ~20% for H@20). This is sampling noise from the small evaluation
> set, not training instability. Report the mean over seeds 0-4 as in the paper.

---

## Citation

If you find this work useful, please cite our paper:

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
