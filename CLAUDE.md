# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This project implements **LoRA-NSP** — a continual learning method for CLIP-based vision models. We fine-tune CLIP's ViT image encoder with LoRA adapters, use Null-Space Projection (NSP) to prevent catastrophic forgetting, and classify with an ensemble of LR-RGDA (statistical classifier) + Zero-shot CLIP. The target benchmark is X-TAIL (10 datasets, 1100 classes).

The primary baseline we compare against is **LADA** (ICML 2025). Key difference: LADA places label-specific memory vectors *after* a frozen image encoder; we modify the encoder *internally* via LoRA with NSP gradient constraints.

## Entry Points

There are three entry points, with `main_joint.py` and `main_incremental.py` being the current ones:

```bash
# Joint training (all tasks at once, upper-bound reference)
python main_joint.py --root /path/to/X-TAIL --num_shots 16 --iterations 800

# Incremental training (main method — sequential tasks with NSP)
python main_incremental.py --root /path/to/X-TAIL --num_shots 16 --iterations 800 \
  --dataset_sequence aircraft caltech101 dtd eurosat flowers food101 mnist oxford_pets stanford_cars sun397

# Alpha sensitivity sweep (post-training, on the final incremental model)
python main_incremental.py ... --alpha_sensitivity
```

`main.py` is the original monolithic entry point (joint + incremental via `--incremental_mode` flag). Prefer `main_joint.py` / `main_incremental.py` for new work.

## Architecture

### Training Pipeline (Incremental)

```
Task 1 (aircraft)
  ├─ LoRA-NSP training (cross-entropy + FD distillation + CD distillation on Flickr8k)
  ├─ Extract layer-wise covariance matrices from LoRA adapter inputs
  ├─ Eigendecomposition → build NSP projection matrix P
  ├─ merge LoRA into base weights → reset LoRA parameters for next task
  ├─ Extract L2-normalized features → GaussianStatistics (per-class mean + cov)
  ├─ Build LR-RGDA classifier from accumulated stats_dict
  └─ Evaluate: ZS / RGDA / Ensemble accuracy on all seen tasks
       ↓
Task 2 (caltech101) — same flow, but LoRA updates are projected through P
       ↓
    ... (repeat for 10 tasks)
```

### Core Modules

- **`src/trainers/lora_nsp_trainer.py`** — Trainer that orchestrates LoRA training, covariance extraction, and NSP projection. Trains the LoRA-wrapped model with optional FD/CD distillation on reference data.
- **`src/models/lora_sgp.py`** — LoRA adapter implementations (SGPBaseLoRA, SGPBaseDoRA) with NSP/SGP projection logic. `build_projection()` computes the projection matrix from accumulated covariance history. `set_projection()` applies it to LoRA A weights.
- **`src/models/utils.py`** — Knowledge distillation losses: `feature_distillation_loss()` (cosine similarity between student and teacher image features) and `cross_modal_distillation_loss()` (KL divergence on image-text matching distributions).
- **`src/classifiers/gaussian_classifier.py`** — LDA, QDA, and LR-RGDA classifiers. LR-RGDA uses Woodbury matrix identity for efficient per-class covariance computation via low-rank SVD.
- **`src/classifiers/lr_rgda_classifier.py`** — Wraps LR-RGDA and provides `EnsembleClassifier`: `logits = (1-α)*ZS + α*RGDA`, where RGDA only contributes to ID classes.
- **`src/detectors/ood_detector.py`** — Mahalanobis distance OOD detector and ClassifierBasedOODDetector (1 - max softmax probability).
- **`src/routing/adaptive_router.py`** — Routes OOD samples to ZS classifier, ID samples to Ensemble classifier based on OOD score threshold.
- **`src/utils/feature_extractor.py`** — Extracts L2-normalized features from a DataLoader.
- **`src/utils/continual_metrics.py`** — Transfer / Average / Last metrics matching LADA paper definitions.
- **`src/utils/reference_loader.py`** — Loads and caches Flickr8k features for FD/CD distillation. Uses pre-extracted CLIP features for teacher.

### NSP Projection Flow

1. After training task k, `extract_layer_covariances()` computes `C = X^T @ X` for each LoRA layer's input features.
2. `update_covariance_history()` eigendecomposes C, keeps eigenvectors sorted by eigenvalue.
3. `build_projection()` selects top eigenvectors (cumulative energy > `nsp_eps` for hard NSP; all vectors reweighted for soft SGP).
4. `set_projection(A, P)` returns `A @ P`, forcing future LoRA updates into the null space of previous task features.
5. `finalize_task_for_incremental()`: merge LoRA → reset → build next projection.

## Key Design Decisions

- **LoRA rank = 4** by default, applied to both attention (q, k, v, o) and MLP (fc1, fc2, proj) layers in all ViT blocks.
- **FD/CD require Flickr8k** as external reference data. The teacher is a frozen pretrained CLIP. NSP alone (without FD/CD) works without reference data — this is a key ablation point for fair comparison with LADA.
- **Stats dict accumulates**: each task's GaussianStatistics are merged into the global dict. LR-RGDA is rebuilt from scratch each step from all accumulated stats.
- **Label offsets**: each task's class labels are shifted by cumulative offset to avoid collisions in the 1100-class joint label space.
- **L2 normalization** is applied to all features before building stats and before classification — this is critical for LR-RGDA performance.
- **Merge-then-reset**: After each task, LoRA weights are merged into the base ViT and LoRA parameters are reinitialized. This prevents parameter bloat — inference cost is constant regardless of number of tasks.

## Running Experiments

### Minimum viable command
```bash
python main_incremental.py --root /path/to/X-TAIL
```

### Key arguments
| Flag | Default | Role |
|------|---------|------|
| `--num_shots` | 16 | Samples per class; 16-shot matches LADA paper |
| `--iterations` | 800 | Training steps per task |
| `--lora_type` | lora_nsp | `lora_nsp` for NSP, `lora_sgp` for soft SGP, `lora_vanilla` for no projection |
| `--fd_weight` | 1.0 | Feature distillation weight (0 to disable) |
| `--cd_weight` | 1.0 | Cross-modal distillation weight (0 to disable) |
| `--alpha` | 0.5 | Ensemble weight: `(1-α)*ZS + α*RGDA` |
| `--nsp_eps` | 0.05 | Cumulative energy threshold for NSP eigenvector selection |
| `--nsp_weight` | 0.02 | Interpolation weight between projection and identity |
| `--lora_rank` | 4 | LoRA decomposition rank |

### Ablation experiments
```bash
# NSP only (no distillation — fair comparison with LADA, no reference data needed)
python main_incremental.py --lora_type lora_nsp --fd_weight 0.0 --cd_weight 0.0

# Distillation only (vanilla LoRA, no projection)
python main_incremental.py --lora_type lora_vanilla --fd_weight 1.0 --cd_weight 1.0

# CE only (lower bound)
python main_incremental.py --lora_type lora_vanilla --fd_weight 0.0 --cd_weight 0.0
```

### Joint training (upper bound)
```bash
python main_joint.py --num_shots 16 --iterations 800 --alpha 0.5
```

### Zero-shot baseline
```bash
python main_joint.py --tune_student false --num_shots 16
```

## Evaluation Protocol

The `print_paper_metrics()` function (shared across all entry points) computes three metrics matching LADA:
- **Transfer**: accuracy on future (unseen) tasks after training on current task — measures forward forgetting
- **Average**: mean accuracy across all time steps — holistic measure
- **Last**: final accuracy after all tasks — measures backward forgetting

**Note**: Currently `main_incremental.py` only evaluates seen tasks each step (not all K tasks). To match LADA's Transfer definition, the evaluation loop should also predict unseen tasks using the zero-shot classifier. See [EXPERIMENT_PLAN.md section 6.3](EXPERIMENT_PLAN.md).

Results are saved as JSON in `experiments/` with full accuracy matrices and computed metrics.

## Data Dependencies

- **X-TAIL dataset**: 10 image classification datasets (Aircraft, Caltech101, DTD, EuroSAT, Flowers, Food101, MNIST, OxfordPets, StanfordCars, SUN397)
- **Flickr8k**: reference dataset for FD/CD distillation (see `src/utils/reference_loader.py`)
- Default root: `/data1/open_datasets/X-TAIL` — override with `--root`
- Uses `HF_ENDPOINT=https://hf-mirror.com` for model download
- Base model: `openai/clip-vit-base-patch16`
