# Predicting International Coalition Formation with Relational Graph Neural Networks

A temporal heterogeneous graph approach with rich pooling for coalition-formation prediction.

## Overview

This repository contains the code accompanying the paper:

> **Predicting International Coalition Formation with Relational Graph Neural Networks: A Temporal Heterogeneous Approach with Rich Pooling.**

We model the international system as a temporal heterogeneous graph (1946–2016, approximately 180 countries per year) with four relation types (military alliances, trade, UN General Assembly voting agreement, and conflict) and train a Relational Graph Convolutional Network (RGCN) to predict the validity of historical coalitions. The final model attains **AUC = 0.9384** and **F1 = 0.8218** on a held-out 2010–2016 temporal test set, outperforming feature-only baselines (Logistic Regression, Random Forest, MLP) with statistically significant gains under a paired bootstrap (95% CI).

## Key Contributions

1. **Heterogeneous temporal graph modelling.** Four relation types (allies, trades, votes_with, conflicts_with) handled via RGCN.
2. **Self-supervised pre-training.** Masked feature reconstruction combined with link prediction to mitigate label scarcity.
3. **Rich-pool coalition head.** Four-statistic pooling (mean + std + max + min) for both GNN embeddings and raw node features, with a bilinear pairwise-interaction term and a size feature.
4. **Multi-task learning.** Validity (BCE with label smoothing), duration (regression), and cohesion (regression).
5. **Staged fine-tuning.** Encoder LR (1e-4) below head LR (1e-3) to preserve information transferred from pre-training.
6. **Methodological finding.** Component ablation results are *pooling-strategy dependent*: components that appear harmful under mean-only pooling become beneficial under rich pooling.

## Results

| Metric        | Validation (random 15%) | Test (2010–2016) |
|---------------|-------------------------|------------------|
| AUC           | 0.9989                  | **0.9384**       |
| PR-AUC        | 0.9976                  | 0.8369           |
| F1 (optimal)  | 0.9833                  | **0.8218**       |

### Fair comparison against MLP baseline

Both trained on 1946–2009; evaluated on 2010–2016 (n = 358). Paired bootstrap, 1000 resamples, 95% CI.

| Metric | Full GNN [CI]         | MLP [CI]              | Δ (GNN − MLP) [CI]            | Significant |
|--------|-----------------------|-----------------------|-------------------------------|-------------|
| AUC    | 0.939 [0.912, 0.962]  | 0.901 [0.868, 0.931]  | **+0.038 [+0.008, +0.069]**   | Yes         |
| PR-AUC | 0.839 [0.756, 0.907]  | 0.799 [0.730, 0.863]  | +0.040 [-0.034, +0.115]       | No          |
| F1     | 0.825 [0.765, 0.877]  | 0.740 [0.675, 0.807]  | **+0.085 [+0.012, +0.153]**   | Yes         |

## Repository Structure

The pipeline is organised as sequential Jupyter notebooks:

| Notebook | Purpose |
|----------|---------|
| [01_download_data_v2.ipynb](01_download_data_v2.ipynb) | Download raw data from 9 sources |
| [02_preprocessing.ipynb](02_preprocessing.ipynb) | Raw data → canonical tables → PyG snapshots |
| [02b_fix_normalization.ipynb](02b_fix_normalization.ipynb) | z-score normalisation and snapshot rebuild |
| [03_coalition_samples.ipynb](03_coalition_samples.ipynb) | Positive / negative coalition sample construction |
| [04_model.ipynb](04_model.ipynb) | Initial model (baseline reference, Test AUC = 0.82) |
| [04a_pretrain.ipynb](04a_pretrain.ipynb) | GNN encoder self-supervised pre-training |
| [04b_temporal.ipynb](04b_temporal.ipynb) | Temporal attention experiment (abandoned due to degraded performance) |
| [05_ablation.ipynb](05_ablation.ipynb) | Baselines (LR / RF / MLP) and component ablations |
| [06_redesign.ipynb](06_redesign.ipynb) | Simplified GNN + rich pool (intermediate, Test AUC = 0.91) |
| [07_full_gnn_rich.ipynb](07_full_gnn_rich.ipynb) | **Final model**: full architecture + rich pool + bootstrap CI |
| [08_case_studies.ipynb](08_case_studies.ipynb) | v(S) trajectories: NATO, EU, Warsaw Pact, ASEAN, BRICS |
| [09_error_analysis.ipynb](09_error_analysis.ipynb) | Confusion matrix, per-year / per-type / per-size analysis, calibration |

[data/](data/) contains:
- `canonical/`: cleaned input tables
- `snapshots/`: PyG temporal heterogeneous-graph snapshots
- `coalitions/`: positive and negative coalition samples
- `checkpoints/`: model checkpoints

## Data Sources

- **Correlates of War (COW)**: alliances, militarised disputes, national material capabilities
- **Alliance Treaty Obligations and Provisions (ATOP)**: alliance-treaty detail
- **UCDP**: armed conflict
- **IMF Direction of Trade Statistics (DOTS)**: bilateral trade flows
- **UN General Assembly voting records**: voting agreement
- **World Bank World Development Indicators**: economic and demographic indicators

## Final Model Architecture

```
Input: Temporal heterogeneous graph (1946–2016, ~180 nodes/year, 4 relation types)
  ↓
RGCN encoder (2 layers, hidden 128, embed 128, LayerNorm, dropout 0.3)
  ↓  (initialised from self-supervised pre-training)
Node embeddings z_i ∈ R^128
  ↓
Rich coalition head:
  • z_pool = [mean, std, max, min] of member embeddings    ∈ R^(4·128)
  • x_pool = [mean, std, max, min] of raw member features  ∈ R^(4·D)
  • pair   = (1 / k(k-1)) · Σ_{i≠j} z_i^T W_pair z_j        ∈ R
  • size   = |S| / 20                                       ∈ R
  ↓
Validity MLP   →  BCE with label smoothing
Duration MLP   →  MSE (positive samples only)
Cohesion MLP   →  MSE (positive samples only)
```

## Training Protocol

- **Pre-training.** 106 epochs of masked reconstruction and link prediction (`04a_pretrain.ipynb`); converged at val_loss = 0.43.
- **Fine-tuning.** 150-epoch limit, cosine LR schedule, early stopping with patience 25.
- **Optimiser.** Adam; head LR 1e-3, encoder LR 1e-4 (staged).
- **Loss.** BCE(label_smoothing = 0.1) + 0.3·MSE(log-duration) + 0.3·MSE(cohesion).
- **Regularisation.** Dropout 0.3, weight_decay 1e-3, gradient clip 1.0, positive class weight 2.5.
- **Validation split.** 1946–2009 train and val merged; 15% random internal validation.
- **Test split.** 2010–2016 temporal hold-out; untouched during model selection.

## Reproduction

Notebooks were developed on Google Colab (A100 GPU). Recommended order:

1. [01_download_data_v2.ipynb](01_download_data_v2.ipynb): fetch raw data.
2. [02_preprocessing.ipynb](02_preprocessing.ipynb) and [02b_fix_normalization.ipynb](02b_fix_normalization.ipynb): build canonical tables and snapshots.
3. [03_coalition_samples.ipynb](03_coalition_samples.ipynb): generate samples.
4. [04a_pretrain.ipynb](04a_pretrain.ipynb): pre-train the encoder.
5. [07_full_gnn_rich.ipynb](07_full_gnn_rich.ipynb): train the final model and compute bootstrap CIs.
6. [08_case_studies.ipynb](08_case_studies.ipynb) and [09_error_analysis.ipynb](09_error_analysis.ipynb): downstream analyses.
7. [05_ablation.ipynb](05_ablation.ipynb): baselines and component ablations.

## Dependencies

- Python ≥ 3.10
- PyTorch ≥ 2.0
- PyTorch Geometric ≥ 2.4
- pandas, numpy, scikit-learn, matplotlib, seaborn

## Citation

```bibtex
@article{coalition_gnn_2026,
  title   = {Predicting International Coalition Formation with Relational Graph Neural Networks:
             A Temporal Heterogeneous Approach with Rich Pooling},
  author  = {Kutsal, Mücahit},
  journal = {Expert Systems with Applications (under review)},
  year    = {2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for the full text.

Copyright (c) 2026 Mücahit Kutsal.
