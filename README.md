# Active Matter Representation Learning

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
