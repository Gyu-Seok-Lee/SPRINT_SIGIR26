# Overview

This repository contains the source code for our paper: **SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation**.

<p align="center">
  <img src="method.png" width="100%">
</p>

---

# Environment Setup

```bash
# Create the Conda environment
conda env create -f env.yml

# Activate the environment
conda activate SPRINT
```

---

# Usage

1. **Unzip the dataset**

   ```bash
   tar -xzvf dataset.tar.gz
   tar -xzvf uncertainty.tar.gz
   ```
2. **Run the model**
   ```bash
   ./run.sh <backbone> <use_LLM_embeddings>
   ```
* Supported bakcbones: `BERT4Rec`, `SASRec`
* Two options for use_LLM_embeddings: `True` or `False`

    Example: 
    ``` bash
    ./run.sh SASRec True 
    ```
