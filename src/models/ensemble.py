"""Ensemble classifier combining classical and transformer models."""

from __future__ import annotations

import json
import numpy as np
import joblib
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.evaluation.metrics import metrics_from_predictions
from src.evaluation.threshold_optimizer import (
    apply_per_class_thresholds,
    select_best_threshold_strategy,
    PerClassThresholds,
)
from src.features.bert_tokenizer import MAX_TOKEN_LENGTH, TextBatchCollator
from src.preprocessing.text_vectorizer import make_base_vectorizer


@dataclass
class EnsembleConfig:
    """Configuration for ensemble model."""
    classical_weight: float = 0.4
    distilbert_weight: float = 0.6
    use_per_class_thresholds: bool = True
    threshold_strategy: str = "global_coordinate_ascent"


class EnsembleClassifier:
    """
    Soft-voting ensemble of classical TF-IDF model and DistilBERT.

    Combines calibrated probabilities from both models with configurable weights.
    """

    def __init__(
        self,
        classical_model_path: Union[str, Path],
        distilbert_model_path: Union[str, Path],
        labels: List[str],
        config: Optional[EnsembleConfig] = None,
        device: Optional[torch.device] = None,
    ):
        self.labels = labels
        self.label_to_id = {label: i for i, label in enumerate(labels)}
        self.config = config or EnsembleConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load classical model
        self.classical_bundle = joblib.load(classical_model_path)
        self.classical_vectorizer = self.classical_bundle["vectorizer"]
        self.classical_classifier = self.classical_bundle["classifier"]

        # Load DistilBERT
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(distilbert_model_path), local_files_only=True, use_fast=True
        )
        self.distilbert_model = AutoModelForSequenceClassification.from_pretrained(
            str(distilbert_model_path), local_files_only=True, use_safetensors=True
        )
        self.distilbert_model.to(self.device)
        self.distilbert_model.eval()

        # Per-class thresholds (fitted on validation)
        self.thresholds: Optional[PerClassThresholds] = None
        self.collator = TextBatchCollator(self.tokenizer, max_length=MAX_TOKEN_LENGTH)

    def predict_proba_classical(self, texts: List[str]) -> np.ndarray:
        """Get calibrated probabilities from classical model."""
        features = self.classical_vectorizer.transform(texts)
        return self.classical_classifier.predict_proba(features)

    def predict_proba_distilbert(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """Get probabilities from DistilBERT."""
        from src.evaluation.calibration import softmax

        class InferenceDataset:
            def __init__(self, texts):
                self.texts = texts

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, idx):
                return {"text": self.texts[idx]}

        dataset = InferenceDataset(texts)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self.collator,
        )

        all_logits = []
        with torch.inference_mode():
            for batch in loader:
                batch.pop("labels", None)
                inputs = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                logits = self.distilbert_model(**inputs).logits
                all_logits.append(logits.float().cpu().numpy())

        logits = np.concatenate(all_logits, axis=0)
        return softmax(logits, axis=1)

    def predict_proba(
        self,
        texts: List[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Get ensemble probabilities.

        Returns weighted average of both models' probabilities.
        """
        classical_probs = self.predict_proba_classical(texts)
        distilbert_probs = self.predict_proba_distilbert(texts, batch_size)

        # Weighted average
        w_classical = self.config.classical_weight
        w_distilbert = self.config.distilbert_weight
        total_w = w_classical + w_distilbert

        ensemble_probs = (
            (w_classical * classical_probs + w_distilbert * distilbert_probs) / total_w
        )

        return ensemble_probs

    def predict(
        self,
        texts: List[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Get ensemble predictions using optimized thresholds.
        """
        probs = self.predict_proba(texts, batch_size)

        if self.config.use_per_class_thresholds and self.thresholds is not None:
            return apply_per_class_thresholds(probs, self.labels, self.thresholds.thresholds)
        else:
            return probs.argmax(axis=1)

    def fit_thresholds(
        self,
        val_texts: List[str],
        val_labels: List[str],
    ) -> PerClassThresholds:
        """Fit per-class thresholds on validation data."""
        val_probs = self.predict_proba(val_texts)
        val_ids = np.array([self.label_to_id[label] for label in val_labels])

        self.thresholds, strategy = select_best_threshold_strategy(
            val_ids, val_probs, self.labels
        )
        self.config.threshold_strategy = strategy
        return self.thresholds

    def evaluate(
        self,
        texts: List[str],
        true_labels: List[str],
        batch_size: int = 16,
    ) -> Tuple[dict, np.ndarray]:
        """Evaluate ensemble on test data."""
        true_ids = np.array([self.label_to_id[label] for label in true_labels])
        probs = self.predict_proba(texts, batch_size)

        if self.config.use_per_class_thresholds and self.thresholds is not None:
            preds = apply_per_class_thresholds(probs, self.labels, self.thresholds.thresholds)
        else:
            preds = probs.argmax(axis=1)

        pred_labels = [self.labels[p] for p in preds]
        metrics, confusion = metrics_from_predictions(
            true_labels, pred_labels, self.labels, rankings=probs
        )
        return metrics, confusion


def create_ensemble_from_v3_artifacts(
    classical_path: Union[str, Path],
    distilbert_path: Union[str, Path],
    validation_csv: Union[str, Path],
    labels: List[str],
    config: Optional[EnsembleConfig] = None,
) -> EnsembleClassifier:
    """
    Factory to create and calibrate ensemble from v3 artifacts.

    Args:
        classical_path: Path to classical_best.joblib
        distilbert_path: Path to DistilBERT model directory
        validation_csv: Path to validation.csv for threshold fitting
        labels: List of 11 product labels
        config: Optional ensemble configuration

    Returns:
        Calibrated EnsembleClassifier ready for inference
    """
    import pandas as pd

    ensemble = EnsembleClassifier(
        classical_model_path=classical_path,
        distilbert_model_path=distilbert_path,
        labels=labels,
        config=config,
    )

    # Load validation data
    val_df = pd.read_csv(
        validation_csv,
        usecols=["Consumer complaint narrative", "Product"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    val_texts = val_df["Consumer complaint narrative"].tolist()
    val_labels = val_df["Product"].tolist()

    # Fit thresholds
    ensemble.fit_thresholds(val_texts, val_labels)

    return ensemble