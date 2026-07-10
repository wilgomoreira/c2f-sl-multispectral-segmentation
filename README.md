# C2F-SL: A Calibrated Cascade Framework for Soft Label Generation in Multispectral Segmentation

This repository contains the experimental code for **C2F-SL**, a
calibration-aware cascade framework for replacing hard supervision with
generator-derived soft targets in multispectral segmentation.

The code accompanies the conference paper:

> **C2F-SL: A Calibrated Cascade Framework for Soft Label Generation in Multispectral Segmentation**  
> Wilgo Nunes, Gil Goncalves, Cristiano Premebida

C2F-SL studies how calibrated soft-label generation and final output
calibration interact. The framework first trains a generator model on hard
annotations, calibrates its validation logits, uses the calibrated
probabilities as soft targets for a final model, and then applies an
independent post-hoc calibration step to the final model output.

![Temperature scaling effect fitted on the vineyard datasets](figures/temperature_scaling_fitted_effect.png)

## Method Overview

C2F-SL has three stages:

1. **Generator training**: train a segmentation model on the original hard
   annotations.
2. **Calibrated soft-label generation**: fit a post-hoc calibrator on
   generator validation logits and generate per-pixel soft targets for the
   training images.
3. **Final model training and calibration**: train a second model using the
   generated soft targets, then calibrate its output probabilities on the
   validation set.

In the paper experiments, both calibration stages use **Temperature Scaling**.
The generator and final model share the same ResNet34-based architecture so
that observed differences are attributed to the supervision and calibration
pipeline rather than to model capacity.

## Repository Structure

```text
configs/        YAML experiment configurations
scripts/        Command-line entry points
src/            Data loading, models, training, calibration, and evaluation
requirements.txt
README.md
```

The following folders are generated during experiments and are ignored by Git:

```text
checkpoints/    Model weights
logs/           Training logs
results/        Metrics, summaries, and calibration metadata
soft_labels/    Cached generated soft-label arrays
splits/         Reused train/validation/test split files
```

## Environment

Create an environment and install the dependencies:

```bash
conda create -n c2f-sl python=3.10
conda activate c2f-sl
pip install -r requirements.txt
```

If using CUDA, install the PyTorch build that matches your CUDA version before
running the experiments.

## Dataset Layout

The datasets are not included in this repository. The vineyard data used in the
paper are derived from the **GREEN AI** dataset released with the original
vineyard segmentation study:

> Cybonic, **DL_vineyard_segmentation_study**  
> https://github.com/Cybonic/DL_vineyard_segmentation_study

After preparing the tiles locally, set the dataset root in the configuration
file:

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

The experiments use 5-channel multispectral tiles from a Micasense Altum
sensor. Tiles are resized to `224 x 224` for training and evaluation.

Dataset statistics reported in the paper:

| Dataset | Images | Foreground | Background | Imbalance |
|---|---:|---:|---:|---|
| VALDOEIRO | 150 | 7.5% | 92.5% | Severe |
| QBAIXO | 120 | 18.6% | 81.4% | Moderate |
| ESAC | 189 | 23.3% | 76.7% | Mild |

## Run C2F-SL

The main paper configuration is `configs/adaptive_smoothing.yaml`. The script
name is historical; with the default neutral smoothing settings in the config,
the command below runs the C2F-SL pipeline used in the paper.

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets valdoeiro qbaixo esac \
  --calibrator temperature \
  --calibrate-student \
  --student-calibrator temperature \
  --run-name-prefix c2f_sl
```

Each dataset creates a result directory under `results/`. The most important
files are:

```text
metrics.json              Full metric payload
metrics.csv               One-row scalar metric table
config.json               Effective configuration
calibrator.json           Generator calibration metadata
student_calibrator.json   Final model calibration metadata
training_logs.json        Training histories
```

Splits and generated soft labels are reused when available. To force soft-label
regeneration, delete the corresponding `.npy` file under `soft_labels/`.

## Component Ablations

The paper table isolates four components: hard-label training, output
calibration, raw generator soft labels, calibrated generator soft labels, and
the complete C2F-SL pipeline.

### Hard Labels

The hard-label baseline corresponds to the generator/teacher model trained on
the original annotations. It is trained as part of the C2F-SL run and reused
through its checkpoint.

### Hard Labels + Output Calibration

Evaluate the trained generator with post-hoc calibration only:

```bash
python3 scripts/run_teacher_calibrated_eval.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets valdoeiro qbaixo esac
```

### Soft Labels, Raw Generator

Train the final model using raw generator probabilities:

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets valdoeiro qbaixo esac \
  --no-calibration \
  --run-name-prefix raw_generator
```

### Soft Labels, Calibrated Generator

Train the final model using temperature-calibrated generator soft labels,
without final output calibration:

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets valdoeiro qbaixo esac \
  --calibrator temperature \
  --run-name-prefix calibrated_generator
```

### C2F-SL

Train on temperature-calibrated generator soft labels and calibrate the final
model output:

```bash
python3 scripts/run_adaptive_smoothing.py \
  --config configs/adaptive_smoothing.yaml \
  --datasets valdoeiro qbaixo esac \
  --calibrator temperature \
  --calibrate-student \
  --student-calibrator temperature \
  --run-name-prefix c2f_sl
```

## Results

Camera-ready test-set results:

| Method | VAL IoU | VAL ECE | VAL Brier | QBAIXO IoU | QBAIXO ECE | QBAIXO Brier | ESAC IoU | ESAC ECE | ESAC Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard labels | 0.689 | 0.069 | 0.0290 | 0.500 | 0.143 | 0.0965 | 0.753 | 0.055 | 0.0499 |
| Hard labels + output cal. | 0.689 | 0.048 | 0.0293 | 0.500 | 0.144 | 0.0963 | 0.753 | 0.053 | 0.0501 |
| Soft labels, raw gen. | **0.720** | 0.068 | **0.0245** | 0.524 | 0.141 | 0.0858 | **0.761** | 0.047 | **0.0480** |
| Soft labels, calib. generator | 0.708 | 0.053 | 0.0246 | **0.549** | 0.129 | **0.0752** | 0.759 | 0.044 | **0.0480** |
| **C2F-SL (ours)** | 0.708 | **0.032** | 0.0255 | **0.549** | **0.099** | 0.0754 | 0.759 | **0.038** | 0.0485 |

Macro-average over the three vineyard datasets:

| Method | Mean IoU | Mean ECE | Mean Brier |
|---|---:|---:|---:|
| Hard labels | 0.647 | 0.089 | 0.0585 |
| C2F-SL | 0.672 | 0.056 | 0.0498 |

The results show complementary roles for the two calibration stages:
soft-label supervision can change the learned segmentation model, while final
output calibration provides the strongest reduction in ECE.

Qualitative examples from QBAIXO:

![Qualitative comparison on QBAIXO](figures/qbaixo_qualitative_comparison_two_examples.png)

## Reproducibility Notes

- Default seed: `42`
- Architecture: ResNet34 encoder with lightweight upsampling decoder
- Input channels: `5`
- Image size: `224 x 224`
- Training epochs: `50`
- Optimizer: Adam
- Learning rate: `1e-4`
- Batch size: `8`
- Evaluation threshold: `0.5`
- ECE bins: `15`

## Citation

If you use this code, please cite the C2F-SL paper. The final proceedings
reference will be added when available.
