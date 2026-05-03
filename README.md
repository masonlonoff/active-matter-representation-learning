# Active Matter Representation Learning
CSCI-GA 2572 Deep Learning — Spring 2026

Self-supervised representation learning on the `active_matter` subset of [The Well](https://huggingface.co/datasets/polymathic-ai/active_matter). A JEPA-style encoder is trained from scratch with no access to the physical parameter labels (α, ζ); the frozen encoder is then evaluated by linear probing and kNN regression against the normalized labels.

For environment setup and reproduction commands, see [ENV.md](ENV.md).

---

## Repository Layout

```
active-matter-representation/
├── physics_jepa/            Main codebase (training + evaluation)
│   ├── train.py             Base Trainer with lifecycle hooks
│   ├── train_jepa.py        JepaTrainer — EMA target encoder, JEPA forward pass
│   ├── model.py             Model factory
│   ├── finetuner.py         Linear probe pipeline
│   ├── finetune.py          Linear probe entry point
│   ├── data.py              JEPA context/target dataloaders
│   └── utils/               Encoder, predictor, schedulers, DDP, summaries
├── src/dataset.py           ActiveMatterDataset (per-channel z-score normalization)
├── configs/                 Hydra configs (training + eval)
├── data/stats/              Pre-computed train-split normalization stats
├── scripts/
│   ├── eval_knn.py          kNN regression on saved embeddings
│   ├── collapse_check.py    Representation collapse diagnostics
│   ├── compute_stats.py     Recompute normalization stats
│   └── slurm/               Slurm submission scripts
├── results/                 Evaluation CSVs
├── ENV.md                   Environment setup + run commands
├── requirements.txt
└── README.md
```

---

## Configs

| Config | Purpose |
|--------|---------|
| [configs/train_physics_jepa_upgraded.yaml](configs/train_physics_jepa_upgraded.yaml) | Final model training |
| [configs/eval_upgraded_linear.yaml](configs/eval_upgraded_linear.yaml) | Linear probe eval (final model) |
| [configs/train_baseline.yaml](configs/train_baseline.yaml) | Baseline model training |
| [configs/eval_baseline_linear.yaml](configs/eval_baseline_linear.yaml) | Linear probe eval (baseline) |
| [configs/dataset/active_matter.yaml](configs/dataset/active_matter.yaml) | Dataset defaults |
| [configs/model/conv_small.yaml](configs/model/conv_small.yaml) | Encoder/predictor architecture defaults |
| [configs/ft/linear.yaml](configs/ft/linear.yaml) | Linear probe defaults |

---

## Dataset

Each .hdf5 file in `train/`, `valid/`, `test/` corresponds to one (α, ζ) parameter combination, with 5 trajectories of 81 timesteps at 256×256 resolution.

**11 input channels:**

| Index | Field | Source |
|-------|-------|--------|
| 0 | Concentration | `t0_fields/concentration` |
| 1–2 | Velocity (x, y) | `t1_fields/velocity` |
| 3–6 | Orientation tensor D | `t2_fields/D` (2×2 flattened) |
| 7–10 | Strain-rate tensor E | `t2_fields/E` (2×2 flattened) |

**Labels (withheld during SSL):** α (5 values), ζ (9 values), 45 unique combinations.

**Sampling.** Sliding windows of `2 × num_frames + gap_frames` per trajectory; context = first `num_frames`, target = last `num_frames`, with `gap_frames` between. Random 256→224 spatial crop and random H/V flips during training; center crop and no flips during eval.

---

## Reproducing Results

Full setup is in [ENV.md](ENV.md). The minimal pipeline:

```bash
# 1. Train the final model (auto-resumes from latest checkpoint)
python -m physics_jepa.train_jepa configs/train_physics_jepa_upgraded.yaml

# 2. Linear probe — also extracts and saves frozen embeddings
python -u -m physics_jepa.finetune \
    --trained_model_path checkpoints/final/ConvEncoder_29.pth \
    configs/eval_upgraded_linear.yaml

# 3. kNN regression on the saved embeddings from step 2
python scripts/eval_knn.py \
    --embeddings_dir ./embeddings/upgraded \
    --output_csv results/upgraded_knn_val.csv
```

Slurm submission:

```bash
sbatch scripts/slurm/run_upgraded_jepa_seed.sbatch
```

---

## Rules Compliance

- Trained from scratch — no pretrained weights of any kind.
- Only the `active_matter` training split is used for representation learning.
- Physical parameter labels (α, ζ) are not exposed to the encoder during SSL.
- Validation split used only for model selection; test split reserved for final evaluation.
- Frozen encoder evaluated only with a single linear layer and kNN regression — no MLPs, no attentive pooling.
- Total parameter count is under 100M (see report for breakdown).
