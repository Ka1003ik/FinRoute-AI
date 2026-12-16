"""Post-hoc validation logit calibration and top-2 routing for DistilBERT v3.

Loads the frozen saved DistilBERT v3 model without modifying v3 weights or v3
reports, tunes per-class logit offsets and a top-2 ambiguity margin threshold on
validation.csv (using 5-fold out-of-fold validation checks to guard against
overfitting), and evaluates once on test.csv into a separate output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "splits_v3"
MODEL_DIR = ROOT / "models" / "transformer" / "distilbert_product_classifier_v3"
V3_OUTPUT_DIR = ROOT / "outputs" / "experiments" / "v3" / "distilbert"
CALIBRATED_DIR = ROOT / "outputs" / "experiments" / "v3" / "distilbert_calibrated"

TEXT_COLUMN = "Consumer complaint narrative"
LABEL_COLUMN = "Product"
BATCH_SIZE = 16

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.calibration import (  # noqa: E402
    calibrate_with_oof_guardrail,
    select_margin_threshold,
    summarize_ambiguity_routing,
)
from src.evaluation.metrics import metrics_from_predictions  # noqa: E402
from src.evaluation.threshold_optimizer import (  # noqa: E402
    select_best_threshold_strategy,
    apply_per_class_thresholds,
)
from src.features.bert_tokenizer import MAX_TOKEN_LENGTH, TextBatchCollator  # noqa: E402


class ComplaintDataset(Dataset):
    def __init__(self, texts: list[str], encoded_labels: np.ndarray) -> None:
        self.texts = texts
        self.labels = np.asarray(encoded_labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {"text": self.texts[index], "labels": int(self.labels[index])}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split_logits(
    split_path: Path,
    model,
    tokenizer,
    label_to_id: dict[str, int],
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    frame = pd.read_csv(
        split_path,
        usecols=[TEXT_COLUMN, LABEL_COLUMN],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    y_text = frame[LABEL_COLUMN].tolist()
    y_ids = np.asarray([label_to_id[label] for label in y_text], dtype=np.int64)
    dataset = ComplaintDataset(frame[TEXT_COLUMN].tolist(), y_ids)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=TextBatchCollator(tokenizer, max_length=MAX_TOKEN_LENGTH),
    )

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for step, batch in enumerate(loader, start=1):
            batch.pop("labels")
            inputs = {
                name: tensor.to(device, non_blocking=(device.type == "cuda"))
                for name, tensor in batch.items()
            }
            logits = model(**inputs).logits
            chunks.append(logits.float().cpu().numpy())
            if step % 200 == 0:
                print(
                    f"Scored {min(step * batch_size, len(dataset)):,}/{len(dataset):,} rows from {split_path.name}",
                    flush=True,
                )
    return np.concatenate(chunks, axis=0), y_ids, y_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate DistilBERT v3 logits and top-2 routing.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--target-auto-accuracy", type=float, default=0.90)
    parser.add_argument("--l2-penalty", type=float, default=1e-3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    report_path = CALIBRATED_DIR / "calibrated_report.json"
    confusion_path = CALIBRATED_DIR / "calibrated_test_confusion.csv"
    if (report_path.exists() or confusion_path.exists()) and not args.overwrite:
        raise FileExistsError(
            f"Calibrated output already exists in {CALIBRATED_DIR}. Pass --overwrite to replace it."
        )

    mapping = json.loads((MODEL_DIR / "label_mapping.json").read_text(encoding="utf-8"))
    labels: list[str] = mapping["labels"]
    label_to_id: dict[str, int] = mapping["label_to_id"]

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR), local_files_only=True, use_safetensors=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    val_logits, y_val_ids, y_val_text = load_split_logits(
        SPLIT_DIR / "validation.csv", model, tokenizer, label_to_id, device, args.batch_size
    )
    cal = calibrate_with_oof_guardrail(
        val_logits, y_val_ids, n_splits=5, l2_penalty=args.l2_penalty
    )
    offsets = cal["offsets"]
    routing_val_logits = cal["routing_val_logits"]

    # Fit per-class thresholds on validation set (after calibration)
    val_probs = torch.nn.functional.softmax(torch.tensor(routing_val_logits), dim=-1).numpy()
    thresholds, threshold_strategy = select_best_threshold_strategy(
        y_val_ids, val_probs, labels
    )

    val_pred_text = [labels[idx] for idx in routing_val_logits.argmax(axis=1)]
    oof_metrics, _ = metrics_from_predictions(
        y_val_text, val_pred_text, labels, rankings=routing_val_logits
    )
    routing_selection = select_margin_threshold(
        routing_val_logits, y_val_ids, target_auto_accuracy=args.target_auto_accuracy
    )
    margin_threshold = routing_selection["selected_threshold"]

    test_logits, y_test_ids, y_test_text = load_split_logits(
        SPLIT_DIR / "test.csv", model, tokenizer, label_to_id, device, args.batch_size
    )
    raw_test_pred = [labels[idx] for idx in test_logits.argmax(axis=1)]
    raw_test_metrics, _ = metrics_from_predictions(
        y_test_text, raw_test_pred, labels, rankings=test_logits
    )

    calibrated_test_logits = test_logits + offsets[None, :]
    test_probs = torch.nn.functional.softmax(torch.tensor(calibrated_test_logits), dim=-1).numpy()

    # Apply per-class thresholds on test set
    cal_test_pred = apply_per_class_thresholds(test_probs, labels, thresholds.thresholds)
    cal_test_metrics, cal_test_confusion = metrics_from_predictions(
        y_test_text, cal_test_pred, labels, rankings=calibrated_test_logits
    )
    test_routing = summarize_ambiguity_routing(
        calibrated_test_logits, y_test_ids, margin_threshold=margin_threshold
    )

    CALIBRATED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cal_test_confusion, index=labels, columns=labels).to_csv(
        confusion_path, encoding="utf-8"
    )
    report = {
        "project": "FinRoute AI",
        "dataset_version": "v3",
        "method": "post_hoc_validation_logit_calibration_and_top2_routing_with_per_class_thresholds",
        "source_model_directory": str(MODEL_DIR),
        "v3_artifacts_modified": False,
        "l2_penalty": args.l2_penalty,
        "offsets_applied": cal["offsets_applied"],
        "raw_validation_macro_f1": cal["raw_val_macro_f1"],
        "oof_validation_macro_f1": cal["oof_val_macro_f1"],
        "logit_offsets": {label: float(offset) for label, offset in zip(labels, offsets, strict=True)},
        "validation_oof_metrics": oof_metrics,
        "validation_routing_selection": routing_selection,
        "test_raw_baseline_metrics": raw_test_metrics,
        "test_calibrated_metrics": cal_test_metrics,
        "test_ambiguity_routing": test_routing,
        "threshold_optimization": {
            "strategy": threshold_strategy,
            "per_class_thresholds": {
                label: float(thresholds.thresholds[label])
                for label in labels
            },
        },
        "input_sha256": {
            "validation_csv": sha256_file(SPLIT_DIR / "validation.csv"),
            "test_csv": sha256_file(SPLIT_DIR / "test.csv"),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nCALIBRATED DISTILBERT V3 RESULTS", flush=True)
    print(
        f"Test Macro-F1: {raw_test_metrics['macro_f1']:.4f} -> {cal_test_metrics['macro_f1']:.4f}",
        flush=True,
    )
    for target in ("Prepaid card", "Debt or credit management"):
        before = raw_test_metrics["classification_report"][target]
        after = cal_test_metrics["classification_report"][target]
        print(
            f"{target}: F1 {before['f1-score']:.4f}->{after['f1-score']:.4f} "
            f"(P {before['precision']:.4f}->{after['precision']:.4f}, "
            f"R {before['recall']:.4f}->{after['recall']:.4f})",
            flush=True,
        )
    print(
        f"Top-2 Routing (margin >= {margin_threshold:.2f}): "
        f"auto={test_routing['auto_routed_fraction']:.1%} (acc={test_routing['auto_routed_accuracy']:.4f}), "
        f"escalated={test_routing['escalated_fraction']:.1%} (top2_cov={test_routing['escalated_top2_coverage']:.4f})",
        flush=True,
    )
    print(
        f"Threshold Strategy: {threshold_strategy}",
        flush=True,
    )
    for label in labels:
        print(
            f"  {label}: threshold={thresholds.thresholds[label]:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
