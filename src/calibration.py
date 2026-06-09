from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .evaluate import brier_score, expected_calibration_error


ACTIVE_CALIBRATION_METHODS = [
    "raw",
    "temperature",
    "platt",
    "isotonic",
]

LEGACY_ENSEMBLE_CALIBRATION_METHODS = [
    "ensemble_uniform",
    "ensemble_weighted_brier",
    "ensemble_weighted_ece",
    "ensemble_platt_isotonic",
    "ensemble_weighted_platt_isotonic_brier",
    "ensemble_weighted_platt_isotonic_ece",
]

SUPPORTED_CALIBRATION_METHODS = ACTIVE_CALIBRATION_METHODS + LEGACY_ENSEMBLE_CALIBRATION_METHODS


class EnsembleCalibrator:
    def __init__(
        self,
        max_calibration_samples: int = 100000,
        temperature_min: float = 0.5,
        temperature_max: float = 3.0,
        temperature_steps: int = 30,
        ece_bins: int = 15,
    ) -> None:
        self.platt = LogisticRegression(C=1e9, solver="lbfgs", max_iter=200)
        self.isotonic = IsotonicRegression(out_of_bounds="clip")
        self.temperature = 1.0
        self.fitted = False
        self.max_calibration_samples = max_calibration_samples
        self.temperature_min = temperature_min
        self.temperature_max = temperature_max
        self.temperature_steps = temperature_steps
        self.ece_bins = ece_bins
        self.ensemble_weights: dict[str, np.ndarray | None] = {
            "uniform_3": np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32),
            "brier_3": None,
            "ece_3": None,
            "uniform_2": np.array([1 / 2, 1 / 2], dtype=np.float32),
            "brier_2": None,
            "ece_2": None,
        }
        self.calibrator_metrics: dict[str, dict[str, float]] = {}

    @staticmethod
    def _sigmoid_np(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-values))

    @staticmethod
    def normalize_weights(weights: list[float] | np.ndarray, eps: float = 1e-12) -> np.ndarray:
        array = np.asarray(weights, dtype=np.float32)
        array = np.clip(array, eps, None)
        return array / array.sum()

    def compute_all_predictions_np(self, logits_np: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "temperature": self._sigmoid_np(logits_np / self.temperature),
            "platt": self.platt.predict_proba(logits_np.reshape(-1, 1))[:, 1],
            "isotonic": self.isotonic.predict(self._sigmoid_np(logits_np)),
        }

    def compute_validation_metrics_per_calibrator(
        self, logits_np: np.ndarray, masks_np: np.ndarray
    ) -> dict[str, dict[str, float]]:
        predictions = self.compute_all_predictions_np(logits_np)
        return {
            name: {
                "ece": expected_calibration_error(preds, masks_np, n_bins=self.ece_bins),
                "brier": brier_score(preds, masks_np),
            }
            for name, preds in predictions.items()
        }

    def fit(self, logits_tensor: torch.Tensor, masks_tensor: torch.Tensor) -> None:
        logits_np = logits_tensor.detach().cpu().numpy().flatten()
        masks_np = masks_tensor.detach().cpu().numpy().flatten().astype(np.float32)

        max_samples = min(self.max_calibration_samples, len(logits_np))
        sample_indices = np.random.choice(len(logits_np), max_samples, replace=False)
        logits_sub = logits_np[sample_indices]
        masks_sub = masks_np[sample_indices]

        self.platt.fit(logits_sub.reshape(-1, 1), masks_sub)
        probs_sub = self._sigmoid_np(logits_sub)
        self.isotonic.fit(probs_sub, masks_sub)

        logits_t = torch.from_numpy(logits_sub).float()
        masks_t = torch.from_numpy(masks_sub).float()
        best_temp = 1.0
        best_loss = float("inf")
        for temperature in np.linspace(self.temperature_min, self.temperature_max, self.temperature_steps):
            loss = F.binary_cross_entropy_with_logits(logits_t / float(temperature), masks_t).item()
            if loss < best_loss:
                best_loss = loss
                best_temp = float(temperature)
        self.temperature = best_temp

        self.calibrator_metrics = self.compute_validation_metrics_per_calibrator(logits_sub, masks_sub)
        eps = 1e-8

        brier_weights_3 = [
            1.0 / (self.calibrator_metrics["temperature"]["brier"] + eps),
            1.0 / (self.calibrator_metrics["platt"]["brier"] + eps),
            1.0 / (self.calibrator_metrics["isotonic"]["brier"] + eps),
        ]
        ece_weights_3 = [
            1.0 / (self.calibrator_metrics["temperature"]["ece"] + eps),
            1.0 / (self.calibrator_metrics["platt"]["ece"] + eps),
            1.0 / (self.calibrator_metrics["isotonic"]["ece"] + eps),
        ]
        brier_weights_2 = [
            1.0 / (self.calibrator_metrics["platt"]["brier"] + eps),
            1.0 / (self.calibrator_metrics["isotonic"]["brier"] + eps),
        ]
        ece_weights_2 = [
            1.0 / (self.calibrator_metrics["platt"]["ece"] + eps),
            1.0 / (self.calibrator_metrics["isotonic"]["ece"] + eps),
        ]

        self.ensemble_weights["brier_3"] = self.normalize_weights(brier_weights_3)
        self.ensemble_weights["ece_3"] = self.normalize_weights(ece_weights_3)
        self.ensemble_weights["brier_2"] = self.normalize_weights(brier_weights_2)
        self.ensemble_weights["ece_2"] = self.normalize_weights(ece_weights_2)
        self.fitted = True

    def predict_single(self, logits: torch.Tensor, method: str = "platt") -> torch.Tensor:
        if method not in SUPPORTED_CALIBRATION_METHODS:
            raise ValueError(f"Unknown calibration method: {method}")

        original_shape = logits.shape
        logits_np = logits.detach().cpu().numpy().flatten()

        if method == "raw":
            probs = self._sigmoid_np(logits_np)
        else:
            if not self.fitted:
                raise RuntimeError("Calibrator must be fitted before calibrated prediction.")
            predictions = self.compute_all_predictions_np(logits_np)
            p_temp = predictions["temperature"]
            p_platt = predictions["platt"]
            p_isotonic = predictions["isotonic"]

            if method == "temperature":
                probs = p_temp
            elif method == "platt":
                probs = p_platt
            elif method == "isotonic":
                probs = p_isotonic
            elif method == "ensemble_uniform":
                weights = self.ensemble_weights["uniform_3"]
                probs = weights[0] * p_temp + weights[1] * p_platt + weights[2] * p_isotonic
            elif method == "ensemble_weighted_brier":
                weights = self.ensemble_weights["brier_3"]
                probs = weights[0] * p_temp + weights[1] * p_platt + weights[2] * p_isotonic
            elif method == "ensemble_weighted_ece":
                weights = self.ensemble_weights["ece_3"]
                probs = weights[0] * p_temp + weights[1] * p_platt + weights[2] * p_isotonic
            elif method == "ensemble_platt_isotonic":
                weights = self.ensemble_weights["uniform_2"]
                probs = weights[0] * p_platt + weights[1] * p_isotonic
            elif method == "ensemble_weighted_platt_isotonic_brier":
                weights = self.ensemble_weights["brier_2"]
                probs = weights[0] * p_platt + weights[1] * p_isotonic
            else:
                weights = self.ensemble_weights["ece_2"]
                probs = weights[0] * p_platt + weights[1] * p_isotonic

        return torch.tensor(probs, dtype=torch.float32, device=logits.device).reshape(original_shape)

    def compute_method_metrics(
        self,
        logits_tensor: torch.Tensor,
        masks_tensor: torch.Tensor,
        methods: list[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        logits_np = logits_tensor.detach().cpu().numpy().flatten()
        masks_np = masks_tensor.detach().cpu().numpy().flatten().astype(np.float32)
        selected_methods = methods or ACTIVE_CALIBRATION_METHODS
        metrics: dict[str, dict[str, float]] = {}
        for method in selected_methods:
            if method == "raw":
                predictions = self._sigmoid_np(logits_np)
            else:
                predictions = self.predict_single(logits_tensor, method=method).detach().cpu().numpy().flatten()
            metrics[method] = {
                "ece": expected_calibration_error(predictions, masks_np, n_bins=self.ece_bins),
                "brier": brier_score(predictions, masks_np),
            }
        return metrics

    def summary(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "calibrator_metrics": self.calibrator_metrics,
            "ensemble_weights": {
                key: value.tolist() if isinstance(value, np.ndarray) else None
                for key, value in self.ensemble_weights.items()
            },
        }
