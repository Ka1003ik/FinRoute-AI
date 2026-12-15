"""Reusable inference wrapper for the saved, calibrated DistilBERT model."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.features.bert_tokenizer import MAX_TOKEN_LENGTH
from src.preprocessing.clean_text import clean_narrative


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "latest"
LEGACY_MODEL_DIR = PROJECT_ROOT / "models" / "transformer" / "distilbert_product_classifier_v3"
LEGACY_CALIBRATION_REPORT = (
    PROJECT_ROOT / "outputs" / "experiments" / "v3" / "distilbert_calibrated" / "calibrated_report.json"
)


class DistilBertPredictor:
    """Load once and serve calibrated single- or multi-text predictions."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        labels: list[str],
        logit_offsets: list[float],
        margin_threshold: float,
        device: torch.device | str = "cpu",
    ) -> None:
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("The model must have a non-empty list of unique labels.")
        if len(logit_offsets) != len(labels) or not np.isfinite(logit_offsets).all():
            raise ValueError("Calibration offsets must be finite and match the model labels.")
        if not np.isfinite(margin_threshold) or not 0 <= margin_threshold <= 1:
            raise ValueError("The calibrated routing threshold must be between 0 and 1.")

        self.model = model
        self.tokenizer = tokenizer
        self.labels = labels
        self.logit_offsets = torch.tensor(logit_offsets, dtype=torch.float32)
        self.margin_threshold = float(margin_threshold)
        self.device = torch.device(device)
        self._inference_lock = threading.Lock()

    @classmethod
    def from_artifacts(
        cls,
        model_dir: Path | str | None = None,
        calibration_report: Path | str | None = None,
        device: torch.device | str | None = None,
    ) -> "DistilBertPredictor":
        """Load the model, tokenizer, label mapping, and validation calibration once."""
        model_dir = Path(
            model_dir or os.environ.get("MODEL_DIR") or DEFAULT_MODEL_DIR
        ).expanduser()
        if calibration_report is not None:
            report_path = Path(calibration_report)
            if not report_path.is_file():
                raise FileNotFoundError(f"Required prediction artifact is missing: {report_path}")
        else:
            report_path = model_dir / "calibrated_report.json"
            if (
                not report_path.is_file()
                and model_dir.resolve() == LEGACY_MODEL_DIR.resolve()
                and LEGACY_CALIBRATION_REPORT.is_file()
            ):
                report_path = LEGACY_CALIBRATION_REPORT
        mapping_path = model_dir / "label_mapping.json"
        for path in (model_dir, mapping_path):
            if not path.exists():
                raise FileNotFoundError(f"Required prediction artifact is missing: {path}")

        with mapping_path.open(encoding="utf-8") as file:
            mapping = json.load(file)
        labels = mapping.get("labels")
        label_to_id = mapping.get("label_to_id")
        if (
            not isinstance(labels, list)
            or not isinstance(label_to_id, dict)
            or label_to_id != {label: index for index, label in enumerate(labels)}
        ):
            raise ValueError("The saved model label mapping is missing or inconsistent.")

        if report_path.is_file():
            with report_path.open(encoding="utf-8") as file:
                report = json.load(file)
            offsets_by_label = report.get("logit_offsets")
            selection = report.get("validation_routing_selection", {})
            margin_threshold = selection.get("selected_threshold")
            if not isinstance(offsets_by_label, dict) or set(offsets_by_label) != set(labels):
                raise ValueError("The calibration report does not contain offsets for every model label.")
            offsets = [offsets_by_label[label] for label in labels]
            if margin_threshold is None:
                raise ValueError("The calibration report is missing its selected routing threshold.")
        else:
            offsets = [0.0] * len(labels)
            margin_threshold = 0.25

        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_fast=True,
        )
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(resolved_device)
        model.eval()
        return cls(model, tokenizer, labels, offsets, margin_threshold, resolved_device)

    def predict(self, texts: list[str], top_k: int = 3) -> list[dict[str, Any]]:
        """Predict labels and calibrated ambiguity routing for a batch of texts."""
        if not texts:
            raise ValueError("At least one text is required.")
        if not 1 <= top_k <= len(self.labels):
            raise ValueError(f"top_k must be between 1 and {len(self.labels)}.")

        cleaned_texts = [clean_narrative(text) for text in texts]
        if any(not text for text in cleaned_texts):
            raise ValueError("Text must contain non-whitespace content after normalization.")

        encoded = self.tokenizer(
            cleaned_texts,
            padding=True,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        inputs = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        with self._inference_lock, torch.inference_mode():
            logits = self.model(**inputs).logits.float()
            calibrated_logits = logits + self.logit_offsets.to(self.device)
            probabilities = torch.softmax(calibrated_logits, dim=-1).cpu().numpy()

        if probabilities.shape != (len(texts), len(self.labels)) or not np.isfinite(probabilities).all():
            raise RuntimeError("The model returned invalid prediction probabilities.")

        results: list[dict[str, Any]] = []
        for row in probabilities:
            ranking = np.argsort(row)[::-1]
            first, second = int(ranking[0]), int(ranking[1])
            margin = float(row[first] - row[second])
            escalated = margin < self.margin_threshold
            results.append({
                "label": self.labels[first],
                "confidence": float(row[first]),
                "top_k_predictions": [
                    {"label": self.labels[int(index)], "confidence": float(row[index])}
                    for index in ranking[:top_k]
                ],
                "confidence_margin": margin,
                "margin_threshold": self.margin_threshold,
                "ambiguous": escalated,
                "escalated": escalated,
                "routing_decision": "human_review" if escalated else "auto_route",
            })
        return results
