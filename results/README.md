# Results

Each CSV contains kNN regression MSE on the validation split for `k ∈ {1, 3, 5, 10, 20}`. Columns: `k, alpha_mse, zeta_mse, avg_mse`. Labels are z-score normalized using training-split statistics; features are L2-normalized via `StandardScaler`. See [scripts/eval_knn.py](../scripts/eval_knn.py).

## Final reported results

| File | Run | Notes |
|------|-----|-------|
| [upgraded_seed_knn_val.csv](upgraded_seed_knn_val.csv) | Final upgraded JEPA, seeded | Bundled checkpoint at [`checkpoints/final/`](../checkpoints/final). Trained with [configs/train_physics_jepa_upgraded.yaml](../configs/train_physics_jepa_upgraded.yaml) and [run_upgraded_jepa_seed.sbatch](../scripts/slurm/run_upgraded_jepa_seed.sbatch). |
| [baseline_knn_val.csv](baseline_knn_val.csv) | Baseline JEPA | Pre-improvement model (narrow dims, no EMA, no temporal preservation). [configs/train_baseline.yaml](../configs/train_baseline.yaml). |

## Seeded ablations (deterministic seed)

Each ablation toggles off one component of the final upgraded model; all share the seed used for the final reported run.

| File | Component removed | Slurm script |
|------|-------------------|--------------|
| [abl_no_gap_s10.csv](abl_no_gap_s10.csv) | `gap_frames` | [run_ablation_no_gap_seed.sbatch](../scripts/slurm/run_ablation_no_gap_seed.sbatch) |
| [abl_no_stem_s10.csv](abl_no_stem_s10.csv) | Channel stem | [run_ablation_no_stem_seed.sbatch](../scripts/slurm/run_ablation_no_stem_seed.sbatch) |
| [abl_no_mixer_s10.csv](abl_no_mixer_s10.csv) | Temporal mixer | [run_ablation_no_mixer_seed.sbatch](../scripts/slurm/run_ablation_no_mixer_seed.sbatch) |
| [abl_no_temporal_s10.csv](abl_no_temporal_s10.csv) | `preserve_temporal` (temporal axis kept through encoder) | [run_ablation_no_temporal_seed.sbatch](../scripts/slurm/run_ablation_no_temporal_seed.sbatch) |
| [abl_baseline_loss_s10.csv](abl_baseline_loss_s10.csv) | Reverts VICReg coefficients to baseline `sim=2, std=40, cov=2` | [run_ablation_baseline_loss_seed.sbatch](../scripts/slurm/run_ablation_baseline_loss_seed.sbatch) |

## Unseeded ablations (early, superseded)

Earlier single-run versions of the same ablations, kept for reference. The seeded versions above are the ones reported.

| File | Component removed |
|------|-------------------|
| [ablation_no_gap_knn_val.csv](ablation_no_gap_knn_val.csv) | `gap_frames` |
| [ablation_no_temporal_knn_val.csv](ablation_no_temporal_knn_val.csv) | `preserve_temporal` |
| [ablation_baseline_loss_knn_val.csv](ablation_baseline_loss_knn_val.csv) | Baseline loss coefficients |

## Augmentation-pipeline exploration (early)

Single-run experiments labelled by which subset of augmentation components was active. `A1` = gap frames, `A2` = channel stem, `A3` = temporal preservation, `A4` = predictor depth/scale. Superseded by the seeded ablations above; retained for transparency.

| File | Configuration |
|------|---------------|
| [A0_knn_val.csv](A0_knn_val.csv) | Base (no extra components) |
| [A1_knn_val.csv](A1_knn_val.csv) | + gap |
| [A12_gap_stem_180773_knn_val.csv](A12_gap_stem_180773_knn_val.csv) | + gap + stem |
| [A123_no_pred_knn_val.csv](A123_no_pred_knn_val.csv) | gap + stem + temporal, no predictor change |
| [A124_no_temporal_knn_val.csv](A124_no_temporal_knn_val.csv) | gap + stem + predictor, no temporal preservation |
| [A134_no_stem_knn_val.csv](A134_no_stem_knn_val.csv) | gap + temporal + predictor, no stem |
| [A234_no_gap_knn_val.csv](A234_no_gap_knn_val.csv) | stem + temporal + predictor, no gap |
| [full_A1_A2_A3_A4_knn_val.csv](full_A1_A2_A3_A4_knn_val.csv) | All four components active |

## Other

| File | Notes |
|------|-------|
| [upgraded_knn_val.csv](upgraded_knn_val.csv) | Earlier unseeded run of the upgraded model. Superseded by `upgraded_seed_knn_val.csv`. |
| [upgraded_sim10_std25_knn_val.csv](upgraded_sim10_std25_knn_val.csv) | Loss-coefficient sweep variant (`sim=10, std=25`). Same coefficients ended up in the final reported config. |
