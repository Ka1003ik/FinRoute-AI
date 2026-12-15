"""Post-hoc logit calibration and top-2 ambiguity routing utilities."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute numerically stable softmax probabilities."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def probabilities_to_logits(probabilities: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert probabilities to centered log-probabilities suitable for offset tuning."""
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0)
    log_probs = np.log(clipped)
    return log_probs - np.mean(log_probs, axis=1, keepdims=True)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=np.arange(num_classes),
            average="macro",
            zero_division=0,
        )
    )


def fit_logit_offsets(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    num_passes: int = 3,
    offset_bounds: tuple[float, float] = (-2.5, 2.5),
    grid_size: int = 101,
    l2_penalty: float = 1e-3,
) -> np.ndarray:
    """Fit per-class additive logit offsets on validation logits to maximize macro-F1.

    Uses coordinate ascent with a small L2 penalty to stabilize rare-class offsets.
    Returned offsets are zero-centered so argmax behavior is shift-invariant.
    """
    scores = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    if scores.ndim != 2:
        raise ValueError("logits must be a 2D array of shape (n_samples, n_classes).")
    if len(targets) != scores.shape[0]:
        raise ValueError("y_true length must match logits row count.")

    num_classes = scores.shape[1]
    offsets = np.zeros(num_classes, dtype=np.float64)
    candidates = np.linspace(offset_bounds[0], offset_bounds[1], grid_size)

    def objective(vec: np.ndarray) -> float:
        preds = (scores + vec[None, :]).argmax(axis=1)
        return _macro_f1(targets, preds, num_classes) - l2_penalty * float(np.sum(vec**2))

    best_obj = objective(offsets)

    for _ in range(num_passes):
        improved = False
        for class_idx in range(num_classes):
            # Precompute best competing score per row so each grid step is O(N) vector compare.
            other_mask = np.ones(num_classes, dtype=bool)
            other_mask[class_idx] = False
            adjusted_others = scores[:, other_mask] + offsets[other_mask][None, :]
            other_best_local = adjusted_others.argmax(axis=1)
            other_classes = np.flatnonzero(other_mask)
            other_best_class = other_classes[other_best_local]
            other_best_score = adjusted_others[np.arange(len(targets)), other_best_local]
            class_scores = scores[:, class_idx]

            best_delta = offsets[class_idx]
            for cand in candidates:
                take_class = (class_scores + cand) > other_best_score
                preds = np.where(take_class, class_idx, other_best_class)
                cand_vec = offsets.copy()
                cand_vec[class_idx] = cand
                obj = _macro_f1(targets, preds, num_classes) - l2_penalty * float(np.sum(cand_vec**2))
                if obj > best_obj + 1e-9:
                    best_obj = obj
                    best_delta = float(cand)
                    improved = True

            offsets[class_idx] = best_delta
        if not improved:
            break

    return offsets - np.mean(offsets)


def cross_validated_offset_predictions(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    **fit_kwargs,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Run stratified K-fold out-of-fold logit offset calibration on validation data."""
    scores = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    oof_logits = np.empty_like(scores)
    fold_offsets: list[np.ndarray] = []

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, eval_idx in splitter.split(scores, targets):
        offsets = fit_logit_offsets(scores[train_idx], targets[train_idx], **fit_kwargs)
        oof_logits[eval_idx] = scores[eval_idx] + offsets[None, :]
        fold_offsets.append(offsets)

    return oof_logits, fold_offsets


def calibrate_with_oof_guardrail(
    val_logits: np.ndarray,
    y_val: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    **fit_kwargs,
) -> dict:
    """Apply logit offsets only if 5-fold OOF macro-F1 beats raw validation macro-F1."""
    scores = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(y_val, dtype=np.int64)
    num_classes = scores.shape[1]

    raw_macro_f1 = _macro_f1(targets, scores.argmax(axis=1), num_classes)
    oof_logits, fold_offsets = cross_validated_offset_predictions(
        scores, targets, n_splits=n_splits, random_state=random_state, **fit_kwargs
    )
    oof_macro_f1 = _macro_f1(targets, oof_logits.argmax(axis=1), num_classes)

    if oof_macro_f1 > raw_macro_f1:
        offsets = fit_logit_offsets(scores, targets, **fit_kwargs)
        offsets_applied = True
        routing_logits = oof_logits
    else:
        offsets = np.zeros(num_classes, dtype=np.float64)
        offsets_applied = False
        routing_logits = scores

    return {
        "offsets": offsets,
        "offsets_applied": offsets_applied,
        "raw_val_macro_f1": raw_macro_f1,
        "oof_val_macro_f1": oof_macro_f1,
        "oof_logits": oof_logits,
        "routing_val_logits": routing_logits,
        "fold_offsets": fold_offsets,
    }


@dataclass(frozen=True)
class RoutingSummary:
    margin_threshold: float
    total_samples: int
    auto_routed_count: int
    escalated_count: int
    auto_routed_fraction: float
    escalated_fraction: float
    auto_routed_accuracy: float
    auto_routed_macro_f1: float
    escalated_top1_accuracy: float
    escalated_top2_coverage: float
    overall_top2_coverage: float


def summarize_ambiguity_routing(
    calibrated_logits: np.ndarray,
    y_true: np.ndarray,
    margin_threshold: float = 0.25,
) -> dict:
    """Evaluate confidence-margin routing into single-queue vs top-2 human review."""
    probs = softmax(calibrated_logits, axis=1)
    targets = np.asarray(y_true, dtype=np.int64)
    num_classes = probs.shape[1]

    order = np.argsort(probs, axis=1)
    top1_idx = order[:, -1]
    top2_idx = order[:, -2]
    row_idx = np.arange(len(targets))
    margins = probs[row_idx, top1_idx] - probs[row_idx, top2_idx]

    auto_mask = margins >= margin_threshold
    esc_mask = ~auto_mask
    top2_hit = (top1_idx == targets) | (top2_idx == targets)

    auto_count = int(auto_mask.sum())
    esc_count = int(esc_mask.sum())
    total = len(targets)

    auto_acc = float((top1_idx[auto_mask] == targets[auto_mask]).mean()) if auto_count else 0.0
    auto_f1 = _macro_f1(targets[auto_mask], top1_idx[auto_mask], num_classes) if auto_count else 0.0
    esc_top1 = float((top1_idx[esc_mask] == targets[esc_mask]).mean()) if esc_count else 0.0
    esc_top2 = float(top2_hit[esc_mask].mean()) if esc_count else 0.0

    summary = RoutingSummary(
        margin_threshold=float(margin_threshold),
        total_samples=int(total),
        auto_routed_count=auto_count,
        escalated_count=esc_count,
        auto_routed_fraction=float(auto_count / total) if total else 0.0,
        escalated_fraction=float(esc_count / total) if total else 0.0,
        auto_routed_accuracy=auto_acc,
        auto_routed_macro_f1=auto_f1,
        escalated_top1_accuracy=esc_top1,
        escalated_top2_coverage=esc_top2,
        overall_top2_coverage=float(top2_hit.mean()) if total else 0.0,
    )
    return summary.__dict__


def select_margin_threshold(
    calibrated_logits: np.ndarray,
    y_true: np.ndarray,
    target_auto_accuracy: float = 0.90,
    candidate_thresholds: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50),
) -> dict:
    """Pick the smallest margin threshold on validation achieving target auto-routed accuracy."""
    evaluated = [
        summarize_ambiguity_routing(calibrated_logits, y_true, threshold)
        for threshold in candidate_thresholds
    ]
    qualifying = [
        item for item in evaluated
        if item["auto_routed_count"] > 0 and item["auto_routed_accuracy"] >= target_auto_accuracy
    ]
    if qualifying:
        chosen = min(qualifying, key=lambda item: item["margin_threshold"])
    else:
        chosen = max(evaluated, key=lambda item: item["auto_routed_accuracy"])
    return {
        "selected_threshold": chosen["margin_threshold"],
        "selected_validation_summary": chosen,
        "sweep": evaluated,
    }
