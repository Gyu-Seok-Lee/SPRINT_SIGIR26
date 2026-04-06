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

   The repository includes the **Beauty** dataset. Yelp and Book datasets can be downloaded from the [Releases](https://github.com/Gyu-Seok0/SPRINT_SIGIR26/releases/tag/v1.0) page.

   ```bash
   # Download and extract Yelp and Book datasets
   tar -xzvf dataset_yelp.tar.gz
   tar -xzvf dataset_book.tar.gz
   ```

---

## Usage

```bash
./run.sh <dataset> <backbone> <use_LLM_embeddings>
```

| Argument | Options |
|----------|---------|
| `dataset` | `beauty`, `yelp`, `book` |
| `backbone` | `SASRec`, `BERT4Rec` |
| `use_LLM_embeddings` | `True` (SPRINT+LE), `False` (SPRINT) |

**Examples**:

```bash
# SPRINT with SASRec on Beauty
./run.sh beauty SASRec False

# SPRINT+LE with BERT4Rec on Beauty
./run.sh beauty BERT4Rec True
```

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{lee2025sprint,
  title={SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation},
  author={Lee, Gyuseok and Kweon, Wonbin and Yue, Zhenrui and Liu, Yaokun and Liu, Yifan and Yoon, Susik and Wang, Dong and Kang, SeongKu},
  journal={arXiv preprint arXiv:2508.00570},
  year={2025}
}
```
