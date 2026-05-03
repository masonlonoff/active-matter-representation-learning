# Environment Setup

This project was run on NYU HPC Cloud Bursting through Open OnDemand using the `active_matter` Conda environment.

## System Used

- Platform: NYU HPC Cloud Bursting / Google Cloud spot instances
- GPU used for final runs: NVIDIA A100 40GB
- Python: 3.10
- CUDA/PyTorch build: CUDA 11.8
- Main Conda environment: `active_matter`
- Dataset: `polymathic-ai/active_matter`
- Experiment tracking: Weights & Biases

## Parameter count

Trained from scratch; total well under the 100M cap.

| Component | Parameters |
|-----------|------------|
| Encoder (`ConvEncoder`) | 9,969,377 |
| Predictor (`ConvPredictor`) | 13,124,608 |
| **Total** | **23,093,985** |

Numbers come from `physics_jepa.utils.model_summary` and are printed at the start of every training run (search the run logs for `num encoder parameters`). Only the encoder is used for downstream evaluation; the predictor is discarded after self-supervised pre-training.

## 1. Create the Conda Environment

From an NYU HPC terminal:

```bash
cd /scratch/$USER

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /scratch/$USER/miniconda3

source /scratch/$USER/miniconda3/etc/profile.d/conda.sh
conda create -n active_matter python=3.10 -y
conda activate active_matter
```

If Miniconda is already installed, only run:

```bash
source /scratch/$USER/miniconda3/etc/profile.d/conda.sh
conda activate active_matter
```

## 2. Install Dependencies

Install PyTorch with CUDA 11.8 support first:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

## 3. Set Up Weights & Biases

```bash
wandb login
```

The final experiments were logged to the team W&B project for active matter representation learning.

## 4. Download the Dataset

This project uses only the `active_matter` dataset from The Well / HuggingFace.

```bash
mkdir -p /scratch/$USER/data
hf auth login   # if "hf" isn't found, use: huggingface-cli login
hf download polymathic-ai/active_matter --repo-type dataset --local-dir /scratch/$USER/data/active_matter
```

(On older versions of the HuggingFace CLI, replace `hf auth login` with `huggingface-cli login` and `hf download` with `huggingface-cli download`.)

Set the dataset root expected by the training and evaluation code:

```bash
export THE_WELL_DATA_DIR=/scratch/$USER/data
```

To make this persistent across sessions:

```bash
echo 'export THE_WELL_DATA_DIR=/scratch/$USER/data' >> ~/.bashrc
```

## 5. Verify the Environment

Run this on a GPU node:

```bash
python - <<'PY'
import torch
import h5py
import numpy as np
import sklearn
import wandb
import omegaconf

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY
```

Expected result: CUDA should be available on a GPU node, and the GPU name should print successfully.

## 6. Training Statistics

The repository includes `data/stats/train_stats.json`, computed from the training split only. These per-channel statistics are used for z-score normalization.

To recompute the statistics:

```bash
python scripts/compute_stats.py \
  --root /scratch/$USER/data/active_matter \
  --split train \
  --output data/stats/train_stats.json
```

## 7. Train the Final Model

Set the dataset root and CUDA allocator config before training:

```bash
export THE_WELL_DATA_DIR=/scratch/$USER/data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Run training directly:

```bash
python -m physics_jepa.train_jepa configs/train_physics_jepa_upgraded.yaml
```

Or submit with Slurm, using the provided Slurm scripts:

```bash
sbatch scripts/slurm/run_upgraded_jepa_seed.sbatch
```

This is the seeded final-model training script. It auto-resumes from the latest checkpoint if one already exists in `checkpoints/upgraded-jepa/`.

The final reported model used:

- Seed: `0`
- Objective: JEPA / latent prediction
- Labels during SSL training: not used
- Mixed precision: not used in the final reported run
- Training-time checkpoints saved to `./checkpoints/upgraded-jepa/` (per `out_path` in the train config)
- The final reported encoder checkpoint is bundled at `checkpoints/final/ConvEncoder_29.pth`, with the exact training config preserved at `checkpoints/final/config.yaml`
- Slurm jobs used `#SBATCH --requeue` for spot-instance recovery
- CUDA / cuDNN determinism flags (`cudnn.deterministic`, `use_deterministic_algorithms`) were not set during training. Seeds for `random`, `numpy`, and `torch` are fixed via `cfg.seed`, so run-level reproducibility is enforced, but bitwise reproducibility across hardware or driver versions is not guaranteed.

## 8. Run Linear Probe Evaluation

The encoder is frozen during evaluation. The final reported encoder checkpoint is bundled at `checkpoints/final/ConvEncoder_29.pth`.

```bash
python -u -m physics_jepa.finetune \
  --trained_model_path checkpoints/final/ConvEncoder_29.pth \
  configs/eval_upgraded_linear.yaml
```

This does two things:
1. Extracts encoder embeddings for the train and val splits and saves them to `./embeddings/upgraded/*_embeddings_train.h5` and `*_embeddings_val.h5` (path comes from `cfg.ft.embeddings_dir`).
2. Trains a single linear regression layer on top of the frozen encoder and reports MSE for normalized alpha and zeta.

The saved embedding files are reused by the kNN evaluation in the next step, so run this step first.

## 9. Run kNN Evaluation

The kNN script reads the embedding files generated by step 8 — it does not take a checkpoint or config directly.

```bash
python scripts/eval_knn.py \
  --embeddings_dir ./embeddings/upgraded \
  --output_csv results/final_knn.csv
```

Optional: `--ks 1 3 5 10 20` (this is also the default).