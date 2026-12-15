"""Reusable, local-only prediction pipeline for the saved DistilBERT v3 model."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, TypedDict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.features.bert_tokenizer import MAX_TOKEN_LENGTH
from src.preprocessing.clean_text import clean_narrative


_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = _ROOT / "models" / "latest"
LEGACY_MODEL_DIR = _ROOT / "models" / "transformer" / "distilbert_product_classifier_v3"
LEGACY_CALIBRATION_REPORT = (
    _ROOT / "outputs" / "experiments" / "v3" / "distilbert_calibrated" / "calibrated_report.json"
)


def _default_calibration_path(model_dir: Path) -> Path | None:
    bundled_report = model_dir / "calibrated_report.json"
    if bundled_report.is_file():
        return bundled_report
    if model_dir == LEGACY_MODEL_DIR.resolve() and LEGACY_CALIBRATION_REPORT.is_file():
        return LEGACY_CALIBRATION_REPORT
    return None


class TopKPrediction(TypedDict):
    """One label and its calibrated probability in a prediction ranking."""

    label: str
    score: float


class PredictionResult(TypedDict):
    """Prediction fields returned to API and UI consumers."""

    label: str
    confidence: float
    top_k: list[TopKPrediction]
    margin: float
    auto_route: bool
    requires_review: bool
    margin_threshold: float
    device: str
    elapsed_ms: float


class Predictor:
    """Thread-safe predictor around the saved model and optional validation calibration.

    Constructing a predictor is cheap; tokenizer/model artifacts are loaded lazily on
    the first prediction. Use :func:`get_predictor` to share a cached instance.
    """

    _instances: dict[tuple[Any, ...], "Predictor"] = {}
    _instances_lock = threading.Lock()

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        *,
        calibration_report_path: str | Path | None = None,
        device: str | torch.device | None = None,
        margin_threshold: float | None = None,
        batch_size: int = 8,
        max_length: int = MAX_TOKEN_LENGTH,
        apply_calibration: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        if calibration_report_path is None:
            self.calibration_report_path = _default_calibration_path(self.model_dir)
        else:
            self.calibration_report_path = Path(calibration_report_path).expanduser().resolve()
        self._requested_device = str(device) if device is not None else "auto"
        self.device = self._select_device(device)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer.")
        self.batch_size = batch_size
        self.max_length = max_length
        self.apply_calibration = bool(apply_calibration)
        self._threshold_override = margin_threshold
        self._validate_threshold(margin_threshold)

        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._labels: list[str] | None = None
        self._offsets: torch.Tensor | None = None
        self.margin_threshold: float | None = None

    @classmethod
    def get_instance(cls, **kwargs: Any) -> "Predictor":
        """Return one cached predictor per model and inference configuration."""
        model_dir = Path(kwargs.get("model_dir", DEFAULT_MODEL_DIR)).expanduser().resolve()
        report_arg = kwargs.get("calibration_report_path")
        report_path = (
            Path(report_arg).expanduser().resolve()
            if report_arg is not None
            else _default_calibration_path(model_dir)
        )
        key = (
            str(model_dir),
            str(report_path) if report_path is not None else None,
            str(kwargs.get("device")) if kwargs.get("device") is not None else "auto",
            kwargs.get("margin_threshold"),
            kwargs.get("batch_size", 8),
            kwargs.get("max_length", MAX_TOKEN_LENGTH),
            kwargs.get("apply_calibration", True),
        )
        with cls._instances_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(**kwargs)
            return cls._instances[key]

    @staticmethod
    def _select_device(device: str | torch.device | None) -> torch.device:
        if device is None or str(device).lower() == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        selected = torch.device(device)
        if selected.type not in {"cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or a CUDA device.")
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return selected

    @staticmethod
    def _validate_threshold(threshold: float | None) -> None:
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError("margin_threshold must be a number between 0 and 1.")
            if not 0 <= threshold <= 1:
                raise ValueError("margin_threshold must be between 0 and 1.")

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return

            mapping_path = self.model_dir / "label_mapping.json"
            model_files = (
                self.model_dir / "model.safetensors",
                self.model_dir / "pytorch_model.bin",
            )
            for path in (self.model_dir / "config.json", mapping_path):
                if not path.is_file():
                    raise FileNotFoundError(f"Saved model artifact not found: {path}")
            if not any(path.is_file() for path in model_files):
                raise FileNotFoundError(
                    f"Saved model weights not found; expected one of: {', '.join(map(str, model_files))}"
                )

            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
            if not isinstance(mapping, dict):
                raise ValueError("label_mapping.json must contain a JSON object.")
            labels = mapping.get("labels")
            label_to_id = mapping.get("label_to_id")
            if not isinstance(labels, list) or not labels or not all(
                isinstance(label, str) and label for label in labels
            ):
                raise ValueError("label_mapping.json must contain a non-empty list of labels.")
            if len(set(labels)) != len(labels):
                raise ValueError("label_mapping.json labels must be unique.")
            expected_mapping = {label: index for index, label in enumerate(labels)}
            if label_to_id != expected_mapping:
                raise ValueError("Saved label_to_id does not match the label order.")

            offsets = [0.0] * len(labels)
            selected_threshold = 0.25
            report_path = self.calibration_report_path
            if report_path is not None:
                if not report_path.is_file():
                    raise FileNotFoundError(f"Calibration report not found: {report_path}")
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if not isinstance(report, dict):
                    raise ValueError("Calibration report must contain a JSON object.")
                if report.get("project") != "FinRoute AI":
                    raise ValueError("Calibration report is not for FinRoute AI.")
                offsets_applied = report.get("offsets_applied", False)
                if not isinstance(offsets_applied, bool):
                    raise ValueError("Calibration report offsets_applied must be a boolean.")
                if offsets_applied and self.apply_calibration:
                    saved_offsets = report.get("logit_offsets", {})
                    if not isinstance(saved_offsets, dict) or set(saved_offsets) != set(labels):
                        raise ValueError("Calibration offsets do not match the saved model labels.")
                    if any(
                        isinstance(value, bool) or not isinstance(value, (int, float))
                        for value in saved_offsets.values()
                    ):
                        raise ValueError("Calibration offsets must be numeric.")
                    offsets = [float(saved_offsets[label]) for label in labels]
                    if not all(math.isfinite(offset) for offset in offsets):
                        raise ValueError("Calibration offsets must be finite.")
                selection = report.get("validation_routing_selection")
                if not isinstance(selection, dict):
                    raise ValueError("Calibration report is missing validation routing selection.")
                saved_threshold = selection.get("selected_threshold")
                if saved_threshold is None:
                    raise ValueError("Calibration report is missing its selected routing threshold.")
                self._validate_threshold(saved_threshold)
                selected_threshold = float(saved_threshold)

            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir), local_files_only=True, use_fast=True
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_dir), local_files_only=True, use_safetensors=True
            )
            if int(model.config.num_labels) != len(labels):
                raise ValueError("Saved model output dimension does not match label_mapping.json.")
            saved_id2label = {
                int(index): str(label) for index, label in model.config.id2label.items()
            }
            if saved_id2label != {index: label for index, label in enumerate(labels)}:
                raise ValueError("Saved model label order does not match label_mapping.json.")

            model.to(self.device)
            model.eval()
            self._tokenizer = tokenizer
            self._model = model
            self._labels = labels
            self._offsets = torch.tensor(offsets, dtype=torch.float32, device=self.device)
            self.margin_threshold = (
                float(self._threshold_override)
                if self._threshold_override is not None
                else selected_threshold
            )

    @staticmethod
    def _clean_input(text: str, index: int | None = None) -> str:
        where = f" at index {index}" if index is not None else ""
        if not isinstance(text, str):
            raise TypeError(f"Input{where} must be a string.")
        cleaned = clean_narrative(text)
        if not cleaned:
            raise ValueError(f"Input{where} must contain non-whitespace text.")
        return cleaned

    def predict(self, text: str, *, top_k: int = 3) -> dict[str, Any]:
        """Classify one narrative and return top-k probabilities and routing status."""
        return self.predict_batch([text], top_k=top_k)[0]

    def predict_batch(
        self, texts: list[str] | tuple[str, ...], *, top_k: int = 3
    ) -> list[dict[str, Any]]:
        """Classify narratives in batches; ``elapsed_ms`` is amortized per input."""
        if isinstance(texts, (str, bytes)) or not isinstance(texts, (list, tuple)):
            raise TypeError("texts must be a list or tuple of strings.")
        if not texts:
            raise ValueError("texts must contain at least one narrative.")
        cleaned_texts = [self._clean_input(text, index) for index, text in enumerate(texts)]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        self._load()
        assert self._labels is not None
        if top_k > len(self._labels):
            raise ValueError(f"top_k cannot exceed the number of labels ({len(self._labels)}).")

        started = time.perf_counter()
        outputs: list[dict[str, Any]] = []
        with self._predict_lock, torch.inference_mode():
            for start in range(0, len(cleaned_texts), self.batch_size):
                batch_texts = cleaned_texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                )
                model_inputs = {
                    name: tensor.to(self.device)
                    for name, tensor in encoded.items()
                    if name in {"input_ids", "attention_mask", "token_type_ids"}
                }
                logits = self._model(**model_inputs).logits.float()
                expected_shape = (len(batch_texts), len(self._labels))
                if tuple(logits.shape) != expected_shape:
                    raise RuntimeError(
                        f"Model returned logits with shape {tuple(logits.shape)}; "
                        f"expected {expected_shape}."
                    )
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Model returned non-finite logits.")
                calibrated_logits = logits + self._offsets
                probabilities = torch.softmax(calibrated_logits, dim=1)
                if not torch.isfinite(probabilities).all():
                    raise RuntimeError("Model returned non-finite prediction probabilities.")
                routing_scores, _ = torch.topk(
                    probabilities, k=min(2, len(self._labels)), dim=1
                )
                top_scores, top_indices = torch.topk(probabilities, k=top_k, dim=1)
                top_scores = top_scores.cpu().tolist()
                top_indices = top_indices.cpu().tolist()
                routing_scores = routing_scores.cpu().tolist()
                rows = probabilities.shape[0]
                for row in range(rows):
                    scores = [
                        {"label": self._labels[index], "score": float(score)}
                        for index, score in zip(top_indices[row], top_scores[row])
                    ]
                    margin = (
                        routing_scores[row][0] - routing_scores[row][1]
                        if len(self._labels) > 1
                        else 1.0
                    )
                    outputs.append(
                        {
                            "label": scores[0]["label"],
                            "confidence": scores[0]["score"],
                            "top_k": scores,
                            "margin": margin,
                            "auto_route": margin >= self.margin_threshold,
                            "requires_review": margin < self.margin_threshold,
                            "margin_threshold": self.margin_threshold,
                            "device": str(self.device),
                        }
                    )

        elapsed_per_input = (time.perf_counter() - started) * 1000 / len(texts)
        for output in outputs:
            output["elapsed_ms"] = elapsed_per_input
        return outputs


def get_predictor(**kwargs: Any) -> Predictor:
    """Return the shared predictor, using service environment paths when unset."""
    if "model_dir" not in kwargs:
        model_dir = os.environ.get("MODEL_DIR") or os.environ.get("FINROUTE_MODEL_DIR")
        if model_dir:
            kwargs["model_dir"] = model_dir
    if "calibration_report_path" not in kwargs:
        calibration_report_path = os.environ.get("FINROUTE_CALIBRATION_REPORT")
        if calibration_report_path:
            kwargs["calibration_report_path"] = calibration_report_path
    return Predictor.get_instance(**kwargs)


def predict(text: str, top_k: int = 3) -> PredictionResult:
    """Predict one narrative with the process-wide shared predictor."""
    return get_predictor().predict(text, top_k=top_k)
