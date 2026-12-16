"""Verify post-hoc logit calibration & top-2 routing on classical v3 validation split.

Runs 5-fold out-of-fold calibration strictly on validation.csv (keeping test.csv
untouched) using the saved classical_best.joblib model so the calibration pipeline
can be empirically verified without GPU/PyTorch dependencies.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "splits_v3"
MODEL_PATH = ROOT / "outputs" / "experiments" / "v3" / "classical" / "model" / "classical_best.joblib"
OUTPUT_DIR = ROOT / "outputs" / "experiments" / "v3" / "classical_calibrated"

TEXT_COLUMN = "Consumer complaint narrative"
LABEL_COLUMN = "Product"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.calibration import (  # noqa: E402
    calibrate_with_oof_guardrail,
    probabilities_to_logits,
    select_margin_threshold,
    summarize_ambiguity_routing,
)
from src.evaluation.metrics import metrics_from_predictions  # noqa: E402
from src.evaluation.threshold_optimizer import (  # noqa: E402
    select_best_threshold_strategy,
    apply_per_class_thresholds,
)


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    vectorizer = bundle["vectorizer"]
    classifier = bundle["classifier"]
    labels = [str(label) for label in classifier.classes_]
    label_to_id = {label: idx for idx, label in enumerate(labels)}

    validation = pd.read_csv(
        SPLIT_DIR / "validation.csv",
        usecols=[TEXT_COLUMN, LABEL_COLUMN],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    y_text = validation[LABEL_COLUMN].tolist()
    y_ids = np.asarray([label_to_id[label] for label in y_text], dtype=np.int64)

    features = vectorizer.transform(validation[TEXT_COLUMN])
    probs = classifier.predict_proba(features)
    logits = probabilities_to_logits(probs)

    raw_preds = [labels[idx] for idx in logits.argmax(axis=1)]
    raw_metrics, _ = metrics_from_predictions(y_text, raw_preds, labels, rankings=logits)

    cal = calibrate_with_oof_guardrail(logits, y_ids, n_splits=5, l2_penalty=1e-3)
    routing_logits = cal["routing_val_logits"]

    # Fit per-class thresholds on validation set (after calibration)
    routing_probs = 1.0 / (1.0 + np.exp(-routing_logits))  # sigmoid for logits
    thresholds, threshold_strategy = select_best_threshold_strategy(
        y_ids, routing_probs, labels
    )

    # Apply per-class thresholds for OOF evaluation
    oof_preds = apply_per_class_thresholds(routing_probs, labels, thresholds.thresholds)
    oof_metrics, oof_confusion = metrics_from_predictions(
        y_text, oof_preds, labels, rankings=routing_logits
    )

    routing_selection = select_margin_threshold(routing_logits, y_ids, target_auto_accuracy=0.90)
    routing_summary = summarize_ambiguity_routing(
        routing_logits, y_ids, margin_threshold=routing_selection["selected_threshold"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oof_confusion, index=labels, columns=labels).to_csv(
        OUTPUT_DIR / "validation_oof_calibrated_confusion.csv", encoding="utf-8"
    )
    report = {
        "project": "FinRoute AI",
        "dataset_version": "v3",
        "model_source": str(MODEL_PATH),
        "test_rows_loaded": 0,
        "test_rows_evaluated": 0,
        "offsets_applied": cal["offsets_applied"],
        "raw_validation_macro_f1": cal["raw_val_macro_f1"],
        "oof_validation_macro_f1": cal["oof_val_macro_f1"],
        "applied_offsets": {
            label: float(val) for label, val in zip(labels, cal["offsets"], strict=True)
        },
        "validation_raw_metrics": raw_metrics,
        "validation_calibrated_metrics": oof_metrics,
        "validation_ambiguity_routing": routing_selection,
        "threshold_optimization": {
            "strategy": threshold_strategy,
            "per_class_thresholds": {
                label: float(thresholds.thresholds[label])
                for label in labels
            },
        },
    }
    (OUTPUT_DIR / "validation_calibrated.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Offsets applied: {cal['offsets_applied']} | "
        f"Validation Macro-F1: {raw_metrics['macro_f1']:.4f} -> {oof_metrics['macro_f1']:.4f} "
        f"(Acc: {raw_metrics['accuracy']:.4f} -> {oof_metrics['accuracy']:.4f})",
        flush=True,
    )
    for target in ("Prepaid card", "Debt or credit management"):
        before = raw_metrics["classification_report"][target]
        after = oof_metrics["classification_report"][target]
        print(
            f"  {target}: F1 {before['f1-score']:.4f}->{after['f1-score']:.4f} "
            f"(P {before['precision']:.4f}->{after['precision']:.4f}, "
            f"R {before['recall']:.4f}->{after['recall']:.4f})",
            flush=True,
        )
    print(
        f"  Ambiguity routing (margin >= {routing_summary['margin_threshold']:.2f}): "
        f"auto={routing_summary['auto_routed_fraction']:.1%} "
        f"(acc={routing_summary['auto_routed_accuracy']:.4f}), "
        f"escalated={routing_summary['escalated_fraction']:.1%} "
        f"(top2_cov={routing_summary['escalated_top2_coverage']:.4f})",
        flush=True,
    )
    print(
        f"  Threshold Strategy: {threshold_strategy}",
        flush=True,
    )
    for label in labels:
        print(
            f"    {label}: threshold={thresholds.thresholds[label]:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
