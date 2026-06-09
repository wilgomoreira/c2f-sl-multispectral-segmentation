from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import json

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from .calibration import ACTIVE_CALIBRATION_METHODS


@dataclass
class RuntimeConfig:
    seed: int = 42
    device: str = "auto"
    num_workers: int = 4
    pin_memory: bool = True
    deterministic: bool = True
    reuse_teacher_checkpoint: bool = True
    save_split: bool = True


@dataclass
class DatasetConfig:
    base_path: str = "/mnt/0D6BEAD6291820B7/Wilgo/Datasets/greenal_split"
    dataset_names: list[str] = field(default_factory=lambda: ["esac"])
    max_channels: int = 5
    image_size: int = 224
    binarize_masks: bool = True
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class ModelConfig:
    name: str = "resnet34"
    input_channels: int = 5
    pretrained: bool = True


@dataclass
class CalibrationConfig:
    method: str = "temperature"
    methods_to_compare: list[str] = field(default_factory=lambda: ACTIVE_CALIBRATION_METHODS.copy())
    max_calibration_samples: int = 100000
    temperature_min: float = 0.5
    temperature_max: float = 3.0
    temperature_steps: int = 30
    ece_bins: int = 15


@dataclass
class DistillationConfig:
    teacher_epochs: int = 50
    student_epochs: int = 50
    batch_size: int = 8
    learning_rate: float = 1e-4
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    gradient_clip_norm: float = 1.0
    weight_mode: str = "uniform"


@dataclass
class CascadeConfig:
    method: str = "anchored_cascade"
    beta: float = 0.5
    selection_metric: str = "iou"
    lambda_ece: float = 0.5
    max_generations: int = 2


@dataclass
class FPSmoothingConfig:
    enabled: bool = False
    auto_select: bool = True
    selection_metric: str = "f1"
    fp_threshold: float = 0.7
    smoothing_alpha: float = 0.5
    fp_threshold_grid: list[float] = field(default_factory=lambda: [0.7, 0.8, 0.9])
    smoothing_alpha_grid: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.3])
    target_value: float = 0.5


@dataclass
class AdaptiveSmoothingConfig:
    alpha_fg: float = 0.0
    alpha_bg: float = 0.0
    calibrator_method: str = "temperature"
    output_calibrator: str = "temperature"
    soft_labels_dir: str = "soft_labels"
    reuse_soft_labels: bool = True
    alpha_fg_grid: list[float] = field(default_factory=lambda: [0.0])
    alpha_bg_grid: list[float] = field(default_factory=lambda: [0.0])


@dataclass
class OutputConfig:
    experiment_name: str = "baseline"
    results_dir: str = "results"
    checkpoints_dir: str = "checkpoints"
    splits_dir: str = "splits"
    logs_dir: str = "logs"
    save_json: bool = True
    save_csv: bool = True


@dataclass
class ExperimentConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    fp_smoothing: FPSmoothingConfig = field(default_factory=FPSmoothingConfig)
    adaptive_smoothing: AdaptiveSmoothingConfig = field(default_factory=AdaptiveSmoothingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload.get("output", {}).get("experiment_name") != "cascade":
            payload.pop("cascade", None)
        if payload.get("output", {}).get("experiment_name") != "fp_smoothing":
            payload.pop("fp_smoothing", None)
        if payload.get("output", {}).get("experiment_name") != "adaptive_smoothing":
            payload.pop("adaptive_smoothing", None)
        return payload


def _deep_update(target: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            target[key] = _deep_update(target[key], value)
        else:
            target[key] = value
    return target


def _from_dict(data: dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        runtime=RuntimeConfig(**data.get("runtime", {})),
        dataset=DatasetConfig(**data.get("dataset", {})),
        model=ModelConfig(**data.get("model", {})),
        calibration=CalibrationConfig(**data.get("calibration", {})),
        distillation=DistillationConfig(**data.get("distillation", {})),
        cascade=CascadeConfig(**data.get("cascade", {})),
        fp_smoothing=FPSmoothingConfig(**data.get("fp_smoothing", {})),
        adaptive_smoothing=AdaptiveSmoothingConfig(**data.get("adaptive_smoothing", {})),
        output=OutputConfig(**data.get("output", {})),
    )


def load_experiment_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    base = ExperimentConfig().to_dict()
    if path is not None:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        if config_path.suffix in {".yaml", ".yml"}:
            if yaml is None:
                raise ImportError("PyYAML is required to load YAML configuration files.")
            loaded = yaml.safe_load(config_path.read_text()) or {}
        elif config_path.suffix == ".json":
            loaded = json.loads(config_path.read_text())
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
        experiment_name = loaded.get("experiment", {}).get("name")
        if experiment_name is not None:
            loaded.setdefault("output", {}).setdefault("experiment_name", experiment_name)
        loaded.pop("experiment", None)
        _deep_update(base, loaded)
    if overrides:
        _deep_update(base, overrides)
    config = _from_dict(base)
    config.model.input_channels = config.dataset.max_channels
    return config


def format_experiment_config(config: ExperimentConfig) -> str:
    payload = json.dumps(config.to_dict(), indent=2, sort_keys=False)
    return f"Active experiment configuration:\n{payload}"


def print_experiment_config(config: ExperimentConfig) -> None:
    print(format_experiment_config(config))
