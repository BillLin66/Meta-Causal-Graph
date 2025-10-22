# Curious Causality-Seeking Agents Learn Meta Causal World


![Figure](README-images/image.png)

This repository includes the official code of the paper:
> **Curious Causality-Seeking Agents Learn Meta Causal World**

## Overview

### Install
```
# Install dependencies:
conda env create -f environment.yml
```

### Run experiments
Change "wandb_dir" in policy_params.json
```
# Run MCG (Ours)
bash scripts/run_ours.sh

# Run FCDL
bash scripts/run_fcdl.sh

# Run MLP
bash scripts/run_mlp.sh

# Run GNN
bash scripts/run_gnn.sh

# Run NCD
bash scripts/run_ncd.sh

# Run Oracle
bash scripts/run_oracle.sh
```

### Arguments
* `local_causal_rule`: environments; choices: ['full_fork', 'full_chain']
* `test_params`: downstream tasks where n is the number of noisy nodes in Chemical:
  * `test1`: n=2
  * `test2`: n=4
  * `test3`: n=6
* `codebook_size, code_dim`: quantization degree (K) and dimension for each latent code; default is (16, 16) but other choices also work well; (4, 8), (8, 16), (32, 16), etc
* `vqvae_ema`: using EMA to update the codebook; default is True
* `code_labeling`: default is False for FCDL and True for NCD but any choices work well for both methods
* `reg_coef`: $\lambda$ in Eq. (6); default is 0.001
* `commit_coef`: $\beta$ in Eq. (6); default is 0.25

## Acknowledgements
Our implementation is based on [FCDL](https://github.com/iwhwang/Fine-Grained-Causal-RL). Thanks for the implementation!
