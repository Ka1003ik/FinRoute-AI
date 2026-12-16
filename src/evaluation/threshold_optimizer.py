"""Per-class threshold optimization for macro-F1 maximization."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


@dataclass(frozen=True)
class PerClassThresholds:
    """Optimized thresholds per class for maximum macro-F1."""
    thresholds: Dict[str, float]
    macro_f1: float
    per_class_f1: Dict[str, float]


def optimize_thresholds_per_class(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: List[str],
    threshold_range: Tuple[float, float] = (0.01, 0.99),
    step: float = 0.01,
) -> PerClassThresholds:
    """
    Find optimal threshold per class for macro-F1.

    Uses one-vs-rest approach: for each class, find threshold that maximizes
    F1 for that class vs all others.
    """
    n_classes = len(labels)
    best_thresholds = {}
    per_class_f1 = {}

    for class_idx in range(n_classes):
        best_f1 = 0.0
        best_thresh = 0.5

        # Binary labels: 1 for this class, 0 for all others
        binary_true = (y_true == class_idx).astype(int)

        # Search threshold space
        thresholds = np.arange(threshold_range[0], threshold_range[1] + step, step)
        for thresh in thresholds:
            binary_pred = (y_proba[:, class_idx] >= thresh).astype(int)
            f1 = f1_score(binary_true, binary_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(thresh)

        best_thresholds[labels[class_idx]] = best_thresh
        per_class_f1[labels[class_idx]] = best_f1

    # Evaluate overall macro-F1 with optimized thresholds
    y_pred = np.zeros_like(y_true)
    for class_idx in range(n_classes):
        y_pred[y_proba[:, class_idx] >= best_thresholds[labels[class_idx]]] = class_idx

    # Handle unassigned samples (no threshold met) - assign to max prob
    unassigned = np.ones_like(y_true, dtype=bool)
    for class_idx in range(n_classes):
        unassigned &= (y_proba[:, class_idx] < best_thresholds[labels[class_idx]])
    if unassigned.any():
        y_pred[unassigned] = y_proba[unassigned].argmax(axis=1)

    overall_macro_f1 = f1_score(y_true, y_pred, labels=range(n_classes), average='macro', zero_division=0)

    return PerClassThresholds(
        thresholds=best_thresholds,
        macro_f1=float(overall_macro_f1),
        per_class_f1=per_class_f1
    )


def apply_per_class_thresholds(
    y_proba: np.ndarray,
    labels: List[str],
    thresholds: Dict[str, float],
) -> np.ndarray:
    """Apply per-class thresholds to probability predictions."""
    n_classes = len(labels)
    n_samples = y_proba.shape[0]
    y_pred = np.zeros(n_samples, dtype=int)

    # Track which samples get assigned
    assigned = np.zeros(n_samples, dtype=bool)

    for class_idx, label in enumerate(labels):
        thresh = thresholds[label]
        mask = (y_proba[:, class_idx] >= thresh) & ~assigned
        y_pred[mask] = class_idx
        assigned[mask] = True

    # For unassigned samples, use argmax
    if not assigned.all():
        unassigned = ~assigned
        y_pred[unassigned] = y_proba[unassigned].argmax(axis=1)

    return y_pred


def optimize_thresholds_global_macro_f1(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: List[str],
    threshold_range: Tuple[float, float] = (0.01, 0.99),
    step: float = 0.01,
) -> PerClassThresholds:
    """
    Joint optimization: find per-class thresholds that maximize global macro-F1.

    Uses coordinate ascent - optimize one class at a time while holding others fixed.
    """
    n_classes = len(labels)
    thresholds = {label: 0.5 for label in labels}

    def compute_macro_f1(current_thresholds: Dict[str, float]) -> float:
        y_pred = apply_per_class_thresholds(y_proba, labels, current_thresholds)
        return f1_score(y_true, y_pred, labels=range(n_classes), average='macro', zero_division=0)

    best_macro_f1 = compute_macro_f1(thresholds)
    per_class_f1 = {}

    # Coordinate ascent
    improved = True
    max_iterations = 50
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        for class_idx, label in enumerate(labels):
            best_thresh = thresholds[label]
            best_class_f1 = 0.0

            # Search threshold space for this class
            thresh_candidates = np.arange(threshold_range[0], threshold_range[1] + step, step)
            for thresh in thresh_candidates:
                test_thresholds = thresholds.copy()
                test_thresholds[label] = float(thresh)
                macro_f1 = compute_macro_f1(test_thresholds)

                # Also compute per-class F1
                y_pred = apply_per_class_thresholds(y_proba, labels, test_thresholds)
                class_f1 = f1_score(y_true == class_idx, y_pred == class_idx, zero_division=0)

                if macro_f1 > best_macro_f1 + 1e-6:
                    best_macro_f1 = macro_f1
                    best_thresh = float(thresh)
                    best_class_f1 = class_f1
                    improved = True

            thresholds[label] = best_thresh
            per_class_f1[label] = best_class_f1

    return PerClassThresholds(
        thresholds=thresholds,
        macro_f1=float(best_macro_f1),
        per_class_f1=per_class_f1
    )


def select_best_threshold_strategy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: List[str],
) -> Tuple[PerClassThresholds, str]:
    """
    Compare multiple threshold strategies and return the best.

    Strategies:
    1. Per-class independent optimization (one-vs-rest)
    2. Global coordinate ascent (joint macro-F1)
    3. Fixed 0.5 baseline
    """
    # Strategy 1: Per-class independent
    independent = optimize_thresholds_per_class(y_true, y_proba, labels)

    # Strategy 2: Global coordinate ascent
    global_opt = optimize_thresholds_global_macro_f1(y_true, y_proba, labels)

    # Strategy 3: Baseline 0.5
    baseline_pred = y_proba.argmax(axis=1)
    baseline_macro = f1_score(y_true, baseline_pred, labels=range(len(labels)), average='macro', zero_division=0)
    baseline_per_class = {}
    for i, label in enumerate(labels):
        baseline_per_class[label] = f1_score(y_true == i, baseline_pred == i, zero_division=0)

    baseline = PerClassThresholds(
        thresholds={label: 0.5 for label in labels},
        macro_f1=float(baseline_macro),
        per_class_f1=baseline_per_class
    )

    # Select best
    strategies = [
        (independent, "independent_per_class"),
        (global_opt, "global_coordinate_ascent"),
        (baseline, "fixed_0.5_baseline"),
    ]

    best = max(strategies, key=lambda x: x[0].macro_f1)
    return best