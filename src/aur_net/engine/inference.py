"""Validation-only calibration, frozen thresholds and predictive uncertainty."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, xlogy

from aur_net.metrics.validation_guard import ValidationSplitGuard


def draw_probabilities(logits, temperature):
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 3 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite logits with shape [images, draws, classes]")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    return expit(values / temperature)


def binary_entropy(probabilities):
    return -xlogy(probabilities, probabilities) - xlogy(1 - probabilities, 1 - probabilities)


def summarize_draws(draws):
    mean = draws.mean(axis=1)
    entropy = binary_entropy(mean)
    return mean, {
        "predictive_entropy": entropy, "predictive_variance": draws.var(axis=1),
        "mutual_information": np.maximum(0.0, entropy - binary_entropy(draws).mean(axis=1)),
    }


def validation_guard(root, hashes, count):
    names = {"indices": "validate_indices.npy", "targets": "evaluation_targets.npy", "mask": "evaluation_mask.npy"}
    return ValidationSplitGuard(Path(root) / "labels_v1",
                                expected_hashes={k: hashes["labels_v1/" + v] for k, v in names.items()},
                                expected_count=count)


def fit_temperature(validation, guard, bounds):
    logits = validation["logits"]
    targets, mask = validation["targets"], validation["mask"]
    guard.verify(split="validate", indices=validation["indices"], targets=targets, evaluation_mask=mask,
                 probabilities=draw_probabilities(logits, 1.0).mean(axis=1))
    if not mask.any():
        raise ValueError("No explicit validation labels")
    y = targets[mask]

    def loss(log_t):
        probs = draw_probabilities(logits, np.exp(log_t)).mean(axis=1)[mask]
        p = np.clip(probs, 1e-7, 1 - 1e-7)
        return float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean())

    limits = np.log(bounds)
    result = minimize_scalar(loss, bounds=limits, method="bounded")
    if not result.success:
        raise ValueError("Validation temperature optimization failed")
    candidates = [0., float(result.x), *limits]
    best = min(candidates, key=loss)
    return {"temperature": float(np.exp(best)), "validation_nll_before": loss(0.),
            "validation_nll_after": loss(best), "split": "validate", "explicit_labels": int(mask.sum())}
