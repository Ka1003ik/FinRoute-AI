"""Shared evaluation utilities for model training and comparison."""

from .threshold_optimizer import (
    optimize_thresholds_per_class,
    apply_per_class_thresholds,
    optimize_thresholds_global_macro_f1,
    select_best_threshold_strategy,
    PerClassThresholds,
)
from .metrics import metrics_from_predictions, metrics_for_model
from .calibration import (
    softmax,
    probabilities_to_logits,
    fit_logit_offsets,
    cross_validated_offset_predictions,
    calibrate_with_oof_guardrail,
    summarize_ambiguity_routing,
    select_margin_threshold,
    RoutingSummary,
)
from .conformal import (
    SplitConformalPredictor,
    AdaptiveConformalPredictor,
    ClusteredConformalPredictor,
    ConformalResult,
    compute_conformal_metrics,
    run_conformal_evaluation,
)

__all__ = [
    "metrics_from_predictions",
    "metrics_for_model",
    "softmax",
    "probabilities_to_logits",
    "fit_logit_offsets",
    "cross_validated_offset_predictions",
    "calibrate_with_oof_guardrail",
    "summarize_ambiguity_routing",
    "select_margin_threshold",
    "RoutingSummary",
    "optimize_thresholds_per_class",
    "apply_per_class_thresholds",
    "optimize_thresholds_global_macro_f1",
    "select_best_threshold_strategy",
    "PerClassThresholds",
    "SplitConformalPredictor",
    "AdaptiveConformalPredictor",
    "ClusteredConformalPredictor",
    "ConformalResult",
    "compute_conformal_metrics",
    "run_conformal_evaluation",
]
