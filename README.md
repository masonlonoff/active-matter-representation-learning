# Gap-Aware Representation Learning for Active Matter Dynamics

This repository contains a self-supervised representation learning project for physical simulation data. The goal is to train an encoder that learns useful representations of active matter dynamics without using parameter labels during pretraining, then evaluate whether those learned embeddings can recover the underlying physical parameters of each simulation.

The project builds on the Physics-JEPA idea of predicting future latent representations from past simulation frames. We reproduce a baseline JEPA-style model and then introduce a gap-aware upgraded architecture designed to preserve temporal information and improve downstream prediction of the active matter parameters `alpha` and `zeta`.

---

## Project Summary

Active matter simulations contain rod-like particles moving in a fluid. Each simulation is governed by two parameters:

- `alpha`: controls how strongly the particles push the fluid.
- `zeta`: controls the degree of particle alignment.

During self-supervised training, the model does **not** use these labels. Instead, it learns by taking a context window of simulation frames and predicting the representation of a future target window. After pretraining, the encoder is frozen and evaluated using simple downstream methods, including linear probing and kNN regression on saved embeddings.

The central question is:

> Can a self-supervised video/physics encoder learn representations that recover meaningful physical parameters from active matter simulations?

---

## Main Contributions

This project includes three main pieces:

1. **Baseline Physics-JEPA reproduction**  
   A convolutional JEPA model is trained on active matter trajectories and evaluated through frozen-encoder regression.

2. **Gap-aware predictive learning setup**  
   Instead of predicting immediately adjacent frames, the upgraded model predicts a future target window separated from the context by a temporal gap. This encourages the encoder to capture longer-range dynamics instead of only local frame-to-frame continuity.

3. **Architecture and training improvements**  
   The upgraded model adds wider encoder channels, an EMA target encoder, temporal preservation, a temporal mixer, a channel stem, improved normalization, and adjusted VICReg-style loss coefficients to reduce collapse risk.

---

## Method Overview

The training pipeline follows a JEPA-style latent prediction setup:

1. A context window of simulation frames is passed through the online encoder.
2. A future target window is passed through an EMA target encoder.
3. A predictor maps the context embedding toward the target embedding.
4. A VICReg-style loss encourages prediction accuracy, non-collapsed variance, and covariance regularization.
5. After pretraining, the predictor is discarded and only the encoder is used for downstream evaluation.

The final upgraded configuration uses:

- 16 context frames
- 8-frame context-target gap
- 11 physical input channels
- 224 × 224 spatial resolution
- Wider convolutional encoder dimensions: `[32, 64, 128, 256, 256]`
- Channel stem enabled
- Temporal mixer enabled
- Temporal dimension preserved deeper into the encoder
- Deeper predictor with scale factor `3` and depth `2`
- Loss coefficients: `sim=10`, `std=25`, `cov=1`

The exact final training configuration is saved in [`checkpoints/final/config.yaml`](checkpoints/final/config.yaml).

---

## Results

The main evaluation metric is mean squared error on normalized `alpha` and `zeta` labels using frozen encoder embeddings. kNN regression is run for `k ∈ {1, 3, 5, 10, 20}`. Lower MSE is better.

| Run | Result File | Best Avg. kNN MSE | Notes |
|---|---:|---:|---|
| Baseline JEPA | [`results/baseline_knn_val.csv`](results/baseline_knn_val.csv) | 0.303 | Reproduction baseline with narrower encoder and no upgraded temporal components. |
| Upgraded JEPA | [`results/upgraded_sim10_std25_knn_val.csv`](results/upgraded_sim10_std25_knn_val.csv) | 0.124 | Final reported configuration with gap-aware training, temporal/channel architectural upgrades, and tuned VICReg-style loss coefficients. |

The upgraded model substantially improves over the baseline, especially for recovering `zeta`, which is more directly connected to alignment dynamics in the simulation. The results suggest that preserving temporal structure and forcing prediction across a time gap helps the encoder learn more physically meaningful representations than a simpler adjacent-frame latent prediction setup.

Additional ablation and validation results are included in [`results/`](results/) to show how performance changes when removing components such as the temporal gap, channel stem, temporal mixer, or temporal preservation.

For a detailed explanation of the result files, see [`results/README.md`](results/README.md).

---

## Key Takeaways

- **Gap-aware prediction helped the model learn dynamics rather than only short-term visual continuity.** By separating the context and target windows, the model had to predict a later state of the system instead of relying on nearly adjacent frames.

- **Temporal modeling mattered.** Preserving temporal information deeper into the encoder and adding temporal mixing improved the quality of the learned embeddings.

- **Representation collapse was a major training concern.** The final model used an EMA target encoder and adjusted VICReg-style loss coefficients to stabilize training and encourage useful embedding variance.

- **Simple frozen-encoder evaluation was enough to show improvement.** The encoder was evaluated using linear probing and kNN regression rather than a large supervised head, so the results mainly reflect the quality of the learned representation.

---

## Repository Structure

```text
active-matter-representation-learning/
├── physics_jepa/                 # Main training, model, and evaluation package
│   ├── train.py                  # Base trainer and training loop
│   ├── train_jepa.py             # JEPA trainer with EMA target encoder
│   ├── model.py                  # Model and loss factory
│   ├── finetune.py               # Linear probe entry point
│   ├── finetuner.py              # Frozen-encoder evaluation pipeline
│   ├── data.py                   # Context/target dataset construction
│   └── utils/                    # Model blocks, schedulers, tensor helpers, summaries
│
├── src/
│   └── dataset.py                # ActiveMatterDataset and normalization logic
│
├── configs/                      # Hydra/OmegaConf experiment configs
│   ├── train_baseline.yaml       # Baseline JEPA training config
│   ├── train_physics_jepa_upgraded.yaml
│   ├── eval_baseline_linear.yaml
│   ├── eval_upgraded_linear.yaml
│   ├── dataset/active_matter.yaml
│   ├── model/conv_small.yaml
│   └── ft/linear.yaml
│
├── scripts/                      # Utility and evaluation scripts
│   ├── compute_stats.py          # Compute train-split normalization statistics
│   ├── test_dataset.py           # Validate dataset loading and preprocessing
│   ├── eval_knn.py               # kNN regression on saved embeddings
│   ├── collapse_check.py         # Representation collapse diagnostics
│   └── slurm/                    # Original NYU HPC training scripts
│
├── checkpoints/final/            # Final encoder checkpoint and config
├── data/stats/                   # Precomputed train-split normalization stats
├── results/                      # kNN and ablation result CSVs
├── logs/                         # Training/evaluation logs
├── ENV.md                        # Original environment and reproduction notes
├── requirements.txt              # Python dependencies
└── csci2572finalproj_report.pdf  # Final project report
```

---

## Important Files

| File | Purpose |
|---|---|
| [`physics_jepa/train_jepa.py`](physics_jepa/train_jepa.py) | Main entry point for JEPA pretraining. |
| [`physics_jepa/model.py`](physics_jepa/model.py) | Builds the encoder, predictor, and loss function. |
| [`physics_jepa/data.py`](physics_jepa/data.py) | Creates context and target windows, including the gap-aware setup. |
| [`physics_jepa/finetune.py`](physics_jepa/finetune.py) | Runs frozen-encoder evaluation and saves embeddings. |
| [`scripts/eval_knn.py`](scripts/eval_knn.py) | Evaluates saved embeddings using kNN regression. |
| [`scripts/collapse_check.py`](scripts/collapse_check.py) | Checks embedding variance to diagnose representation collapse. |
| [`configs/train_physics_jepa_upgraded.yaml`](configs/train_physics_jepa_upgraded.yaml) | Final upgraded model configuration. |
| [`configs/train_baseline.yaml`](configs/train_baseline.yaml) | Baseline training configuration. |
| [`results/`](results/) | Validation results and ablation CSVs. |
| [`csci2572finalproj_report.pdf`](csci2572finalproj_report.pdf) | Full writeup with motivation, methods, experiments, and discussion. |

---

## Evaluation Details

The kNN evaluation script:

1. Loads train and validation embeddings saved by the linear probe pipeline.
2. Applies global average pooling if embeddings still contain spatial or temporal dimensions.
3. Standardizes features using train-split statistics only.
4. Standardizes labels using train-split statistics only.
5. Runs distance-weighted kNN regression.
6. Reports MSE for `alpha`, `zeta`, and their average.

This evaluation is intentionally simple. It tests whether the frozen encoder already organizes simulations by their physical parameters, without relying on a highly expressive supervised downstream model.

---

## Ablations

The repository includes ablations that remove one upgraded component at a time:

| Ablation | Component Removed |
|---|---|
| `abl_no_gap_s10.csv` | Context-target temporal gap |
| `abl_no_stem_s10.csv` | Channel stem |
| `abl_no_mixer_s10.csv` | Temporal mixer |
| `abl_no_temporal_s10.csv` | Temporal preservation through the encoder |
| `abl_baseline_loss_s10.csv` | Final loss coefficients, reverting to baseline coefficients |

These ablations help isolate which changes contributed most to the final representation quality.

---

## Minimal Usage Notes

This repository was originally developed on NYU HPC using Python 3.10, CUDA 11.8, PyTorch, and an NVIDIA A100 GPU. The full training pipeline is computationally expensive and is not expected to be rerun casually.

For reference, the main commands are:

```bash
# Install dependencies
pip install -r requirements.txt

# Set the dataset parent directory
export THE_WELL_DATA_DIR=/path/to/data

# Train the upgraded JEPA model
python -m physics_jepa.train_jepa configs/train_physics_jepa_upgraded.yaml

# Run frozen-encoder evaluation
python -u -m physics_jepa.finetune \
  --trained_model_path checkpoints/final/ConvEncoder_29.pth \
  configs/eval_upgraded_linear.yaml

# Run kNN evaluation on saved embeddings
python scripts/eval_knn.py \
  --embeddings_dir ./embeddings/upgraded \
  --output_csv results/final_knn.csv
```

The original environment and HPC-specific details are preserved in [`ENV.md`](ENV.md), but they are mainly included for documentation rather than as the focus of this repository.

---

## Data

This project uses the `active_matter` dataset from The Well / HuggingFace. The repository includes precomputed training-split normalization statistics in:

```text
data/stats/train_stats.json
```

These statistics are computed only from the training split to avoid validation/test leakage.

---

## Report

The final project report is included as:

```text
csci2572finalproj_report.pdf
```

It contains the full motivation, related work, architecture explanation, ablation discussion, and result interpretation.

---

## Authors

- Mason Lonoff
- Aditi Rai
- Nikhila Sundar

---

## Acknowledgements

This project uses the active matter dataset from The Well / HuggingFace and builds on the Physics-JEPA approach for self-supervised representation learning on physical systems.
