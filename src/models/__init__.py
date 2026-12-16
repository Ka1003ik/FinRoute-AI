"""Reusable machine-learning estimator definitions."""

from .focal_loss import (
    FocalLoss,
    ClassBalancedFocalLoss,
    LabelSmoothingFocalLoss,
    compute_class_weights,
)
from .label_mapping import build_label_mappings

__all__ = [
    "build_label_mappings",
    "FocalLoss",
    "ClassBalancedFocalLoss",
    "LabelSmoothingFocalLoss",
    "compute_class_weights",
    "XGBoostTextClassifier",
    "load_distilbert_classifier",
    "EnsembleClassifier",
    "EnsembleConfig",
    "create_ensemble_from_v3_artifacts",
]

_loaded = {}


def __getattr__(name: str):
    if name in _loaded:
        return _loaded[name]
    if name == "XGBoostTextClassifier":
        from .xgboost_model import XGBoostTextClassifier
        _loaded[name] = XGBoostTextClassifier
        return XGBoostTextClassifier
    if name == "load_distilbert_classifier":
        from .distilbert import load_distilbert_classifier
        _loaded[name] = load_distilbert_classifier
        return load_distilbert_classifier
    if name in ("EnsembleClassifier", "EnsembleConfig", "create_ensemble_from_v3_artifacts"):
        from .ensemble import EnsembleClassifier, EnsembleConfig, create_ensemble_from_v3_artifacts
        _loaded["EnsembleClassifier"] = EnsembleClassifier
        _loaded["EnsembleConfig"] = EnsembleConfig
        _loaded["create_ensemble_from_v3_artifacts"] = create_ensemble_from_v3_artifacts
        return _loaded[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
