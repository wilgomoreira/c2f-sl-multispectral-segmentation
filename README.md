# C2F-SL: A Calibrated Cascade Framework for Soft Label Generation in Multispectral Segmentation

This repository contains the code for **C2F-SL**, a three-stage
calibration-aware framework for soft label generation in multispectral
segmentation.

The submitted paper is:

> **C2F-SL: A Calibrated Cascade Framework for Soft Label Generation in Multispectral Segmentation**  
> Wilgo Nunes, Gil Goncalves, Cristiano Premebida

C2F-SL replaces hard training labels with per-pixel soft targets produced by a
calibrated generator model. A second calibration step is then applied to the
final model output, allowing the framework to improve both segmentation quality
and probabilistic reliability.

## Framework Overview

C2F-SL consists of three stages:

1. **Generator training:** train a segmentation model on hard annotations using
   class-weighted supervision.
2. **Soft-label generation:** calibrate the generator on validation logits and
   generate calibrated per-pixel probability maps for the training set.
3. **Final model training and calibration:** train a second model with
   supervision from the soft labels, then apply an independent post-hoc
   calibration step to the final model output.

Both models use the same architecture. Performance differences are therefore
attributed to the supervision/calibration framework, not model capacity.

## Project Structure

```text
configs/        Experiment configuration files
scripts/        Command-line entry points
src/            Training, calibration, data loading, and evaluation code
requirements.txt
README.md
```

Generated folders:

```text
checkpoints/    Saved teacher/generator and student/model weights
logs/           Training logs
results/        Metrics, summaries, and calibrator metadata
soft_labels/    Cached calibrated generator probability maps
splits/         Frozen train/validation/test splits
```

## Environment

Install with `venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or with Conda:

```bash
conda create -n c2f-sl python=3.10
conda activate c2f-sl
pip install -r requirements.txt
```

If using CUDA, install the PyTorch build that matches your local CUDA version.

## Dataset Layout

Set the dataset root in the YAML files:

```yaml
dataset:
  base_path: /path/to/greenal_split
```

Expected layout:

```text
greenal_split/
  qbaixo/
    altum/
      images/*.tif
      masks/*.tif
  esac/
    altum/
      images/*.tif
      masks/*.tif
  valdoeiro/
    altum/
      images/*.npy
      masks/*.npy
```

Images are 240 x 240 multispectral tiles from a Micasense Altum sensor and are
resized to 224 x 224 during training. Inputs are truncated/padded to 5 channels.
Masks are binarized with `mask > 0`.

Dataset statistics reported in the paper:

| Dataset | Images | Foreground | Background | Imbalance |
|---|---:|---:|---:|---|
| VALDOEIRO | 150 | 7.5% | 92.5% | Severe |
| QBAIXO | 120 | 18.6% | 81.4% | Moderate |
| ESAC | 189 | 23.3% | 76.7% | Mild |

## Main C2F-SL Experiment

Run the submitted framework with Temperature Scaling:

In this implementation, both calibration stages are instantiated with
Temperature Scaling, following the standard post-hoc calibration protocol used
in the paper experiments.

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets qbaixo valdoeiro esac \
  --calibrator temperature \
  --calibrate-student \
  --student-calibrator temperature \
  --run-name-prefix c2f_sl_temperature
```

Note: the entry-point name `run_adaptive_smoothing.py` is historical. With the
fixed settings above, it runs the C2F-SL pipeline used for the paper:
calibrated generator soft labels plus final output calibration.

Each dataset writes one result folder:

```text
results/c2f_sl_temperature_<dataset>_afg0p00_abg0p00_temperature/
```

Important files:

```text
metrics.json              Full metric payload
metrics.csv               One-row scalar metric table
config.json               Effective experiment configuration
calibrator.json           Generator calibration metadata
student_calibrator.json   Final model calibration metadata
training_logs.json        Generator/model training histories
```

## Consolidate Results

After running experiments:

```bash
python3 scripts/consolidate_adaptive_smoothing_summary.py
```

Summary files:

```text
results/adaptive_smoothing_summary/adaptive_smoothing_summary.csv
results/adaptive_smoothing_summary/adaptive_smoothing_summary.json
```

## Paper Results

The final paper reports the following test-set results.

| Method | VAL IoU | VAL ECE | VAL Brier | QBAIXO IoU | QBAIXO ECE | QBAIXO Brier | ESAC IoU | ESAC ECE | ESAC Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard labels | 0.716 | 0.049 | 0.024 | 0.589 | 0.052 | 0.054 | 0.776 | 0.021 | 0.039 |
| Hard labels + output calibration | 0.716 | 0.035 | 0.020 | 0.589 | 0.023 | 0.050 | 0.776 | 0.011 | 0.038 |
| Soft labels, raw generator | 0.720 | 0.068 | 0.025 | 0.524 | 0.141 | 0.086 | 0.761 | 0.047 | 0.048 |
| Soft labels, calibrated generator | 0.706 | 0.055 | 0.027 | 0.511 | 0.151 | 0.099 | 0.763 | 0.044 | 0.046 |
| **C2F-SL (ours)** | **0.759** | **0.011** | **0.017** | **0.606** | **0.023** | **0.034** | 0.768 | **0.008** | **0.035** |

The key observation is that neither output calibration alone nor calibrated
soft-label generation alone improves both segmentation accuracy and calibration.
The full C2F-SL pipeline is the configuration that jointly improves IoU and ECE
in the imbalanced datasets while giving the strongest calibration results across
all datasets.

## Ablation Commands

The paper table corresponds to the following conceptual configurations.

### Hard Labels

Train/evaluate the hard-label generator:

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets qbaixo valdoeiro esac \
  --no-calibration \
  --run-name-prefix ablation_raw_soft_labels
```

The generator metrics inside each `metrics.json` correspond to the hard-label
generator before it is reused for soft-label training.

### Hard Labels + Output Calibration

Evaluate the trained generator with post-hoc Temperature Scaling only:

```bash
python3 scripts/run_teacher_calibrated_eval.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets qbaixo valdoeiro esac
```

### Soft Labels, Raw Generator

Train the final model using uncalibrated generator probabilities:

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets qbaixo valdoeiro esac \
  --no-calibration \
  --run-name-prefix ablation_raw_generator
```

### Soft Labels, Calibrated Generator

Train on Temperature-calibrated generator soft labels, without final output
calibration:

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets qbaixo valdoeiro esac \
  --calibrator temperature \
  --run-name-prefix ablation_calibrated_generator
```

### C2F-SL

Train on Temperature-calibrated generator soft labels and apply final output
calibration:

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets qbaixo valdoeiro esac \
  --calibrator temperature \
  --calibrate-student \
  --student-calibrator temperature \
  --run-name-prefix c2f_sl_temperature
```

## Reproducibility Notes

- Default seed: `42`
- Architecture: ResNet34 encoder with a lightweight upsampling decoder
- Input channels: `5`
- Image size: `224 x 224`
- Training epochs: `50`
- Optimizer: Adam
- Learning rate: `1e-4`
- Batch size: `8`
- Evaluation threshold: `0.5`
- Calibration bins for ECE: `15`
- Splits are saved under `splits/` and reused when available
- Soft labels are cached under `soft_labels/` and reused when available

To force regeneration of cached soft labels, delete the corresponding `.npy`
file in `soft_labels/`.

## Citation

If you use this code, please cite the C2F-SL paper once the final proceedings
citation is available.
