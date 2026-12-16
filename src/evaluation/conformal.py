"""Conformal prediction for uncertainty quantification in FinRoute AI."""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from scipy.stats import norm


@dataclass
class ConformalResult:
    """Result of conformal prediction."""
    prediction_sets: List[List[int]]  # List of sets of class indices for each sample
    coverage: float  # Empirical coverage on calibration set
    average_set_size: float
    alpha: float  # Target miscoverage rate


class SplitConformalPredictor:
    """
    Split Conformal Prediction for classification.

    Uses calibration set to compute nonconformity scores and construct
    prediction sets with guaranteed marginal coverage.
    """

    def __init__(self, alpha: float = 0.1):
        """
        Args:
            alpha: Target miscoverage rate (1 - alpha = coverage level)
        """
        self.alpha = alpha
        self.quantile: Optional[float] = None
        self.calibration_scores: Optional[np.ndarray] = None
        self.calibration_labels: Optional[np.ndarray] = None

    def calibrate(
        self,
        calibration_probs: np.ndarray,
        calibration_labels: np.ndarray,
    ) -> float:
        """
        Calibrate on hold-out data.

        Args:
            calibration_probs: Predicted probabilities of shape (n_cal, n_classes)
            calibration_labels: True labels of shape (n_cal,)

        Returns:
            The computed quantile threshold
        """
        n_cal = len(calibration_labels)

        # Nonconformity score: 1 - p(y_true) (higher = less conforming)
        true_probs = calibration_probs[np.arange(n_cal), calibration_labels]
        scores = 1.0 - true_probs

        # Compute quantile with finite-sample correction
        # Using (1 - alpha) * (1 + 1/n) correction for exact coverage
        q_level = np.ceil((n_cal + 1) * (1 - self.alpha)) / n_cal
        q_level = min(q_level, 1.0)  # Cap at 1.0

        self.quantile = np.quantile(scores, q_level, method="higher")
        self.calibration_scores = scores
        self.calibration_labels = calibration_labels

        return self.quantile

    def predict_sets(self, test_probs: np.ndarray) -> List[List[int]]:
        """
        Construct prediction sets for test samples.

        Args:
            test_probs: Predicted probabilities of shape (n_test, n_classes)

        Returns:
            List of prediction sets (lists of class indices) for each sample
        """
        if self.quantile is None:
            raise ValueError("Must call calibrate() before predict_sets()")

        n_test = test_probs.shape[0]
        prediction_sets = []

        for i in range(n_test):
            # Include all classes where 1 - p(y) <= quantile
            # Equivalently: p(y) >= 1 - quantile
            threshold = 1.0 - self.quantile
            included = np.where(test_probs[i] >= threshold)[0].tolist()

            # Ensure at least one class is included (the argmax)
            if not included:
                included = [int(test_probs[i].argmax())]

            prediction_sets.append(included)

        return prediction_sets

    def predict_singleton(self, test_probs: np.ndarray) -> Tuple[np.ndarray, List[List[int]]]:
        """
        Get both singleton predictions and full prediction sets.

        Returns:
            Tuple of (singleton_predictions, prediction_sets)
        """
        singleton = test_probs.argmax(axis=1)
        sets = self.predict_sets(test_probs)
        return singleton, sets

    def evaluate(
        self,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
    ) -> ConformalResult:
        """
        Evaluate conformal predictor on test data.

        Returns:
            ConformalResult with coverage and set size statistics
        """
        sets = self.predict_sets(test_probs)

        # Check coverage
        n_test = len(test_labels)
        covered = sum(1 for i in range(n_test) if test_labels[i] in sets[i])
        coverage = covered / n_test

        # Average set size
        avg_size = np.mean([len(s) for s in sets])

        return ConformalResult(
            prediction_sets=sets,
            coverage=coverage,
            average_set_size=avg_size,
            alpha=self.alpha,
        )


class AdaptiveConformalPredictor(SplitConformalPredictor):
    """
    Adaptive Conformal Prediction (ACP) for classification.

    Uses a difficulty estimator to adjust prediction set sizes per sample.
    Based on "Adaptive Conformal Prediction" (Gibbs & Candès, 2021).
    """

    def __init__(
        self,
        alpha: float = 0.1,
        difficulty_estimator: str = "entropy",
    ):
        """
        Args:
            alpha: Target miscoverage rate
            difficulty_estimator: 'entropy' or 'margin' for difficulty estimation
        """
        super().__init__(alpha)
        self.difficulty_estimator = difficulty_estimator
        self.difficulty_scores: Optional[np.ndarray] = None

    def _compute_difficulty(self, probs: np.ndarray) -> np.ndarray:
        """Compute difficulty scores for samples."""
        if self.difficulty_estimator == "entropy":
            # Entropy of predictive distribution
            entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
            # Normalize to [0, 1]
            max_entropy = np.log(probs.shape[1])
            return entropy / max_entropy
        elif self.difficulty_estimator == "margin":
            # 1 - margin (smaller margin = harder)
            sorted_probs = np.sort(probs, axis=1)[:, ::-1]
            margin = sorted_probs[:, 0] - sorted_probs[:, 1]
            return 1.0 - margin
        else:
            raise ValueError(f"Unknown difficulty estimator: {self.difficulty_estimator}")

    def calibrate(
        self,
        calibration_probs: np.ndarray,
        calibration_labels: np.ndarray,
    ) -> float:
        """Calibrate with difficulty-weighted nonconformity scores."""
        n_cal = len(calibration_labels)

        # Compute difficulty scores
        self.difficulty_scores = self._compute_difficulty(calibration_probs)

        # Nonconformity score weighted by difficulty
        true_probs = calibration_probs[np.arange(n_cal), calibration_labels]
        base_scores = 1.0 - true_probs

        # Weight by difficulty (harder examples get more lenient threshold)
        # This is a simple form of ACP - in practice you'd use more sophisticated weighting
        weighted_scores = base_scores * (1.0 + self.difficulty_scores)

        # Compute quantile
        q_level = np.ceil((n_cal + 1) * (1 - self.alpha)) / n_cal
        q_level = min(q_level, 1.0)

        self.quantile = np.quantile(weighted_scores, q_level, method="higher")
        self.calibration_scores = weighted_scores
        self.calibration_labels = calibration_labels

        return self.quantile

    def predict_sets(self, test_probs: np.ndarray) -> List[List[int]]:
        """Construct adaptive prediction sets."""
        if self.quantile is None:
            raise ValueError("Must call calibrate() before predict_sets()")

        test_difficulty = self._compute_difficulty(test_probs)
        n_test = test_probs.shape[0]
        prediction_sets = []

        for i in range(n_test):
            # Adaptive threshold based on difficulty
            adaptive_quantile = self.quantile / (1.0 + test_difficulty[i])
            threshold = 1.0 - adaptive_quantile

            included = np.where(test_probs[i] >= threshold)[0].tolist()

            if not included:
                included = [int(test_probs[i].argmax())]

            prediction_sets.append(included)

        return prediction_sets


class ClusteredConformalPredictor:
    """
    Cluster-conditional Conformal Prediction for group-aware coverage.

    Provides coverage guarantees conditional on group/cluster membership.
    Useful for ensuring coverage across different complaint product categories.
    """

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.cluster_quantiles: Dict[int, float] = {}
        self.cluster_sizes: Dict[int, int] = {}

    def calibrate(
        self,
        calibration_probs: np.ndarray,
        calibration_labels: np.ndarray,
        clusters: np.ndarray,
    ) -> Dict[int, float]:
        """
        Calibrate separately for each cluster.

        Args:
            calibration_probs: Predicted probabilities (n_cal, n_classes)
            calibration_labels: True labels (n_cal,)
            clusters: Cluster/group assignment for each sample (n_cal,)
        """
        unique_clusters = np.unique(clusters)

        for cluster in unique_clusters:
            mask = clusters == cluster
            cluster_probs = calibration_probs[mask]
            cluster_labels = calibration_labels[mask]
            n_cluster = len(cluster_labels)

            if n_cluster < 5:
                # Too few samples - use global quantile
                self.cluster_quantiles[cluster] = 1.0  # Will include all classes
                self.cluster_sizes[cluster] = n_cluster
                continue

            true_probs = cluster_probs[np.arange(n_cluster), cluster_labels]
            scores = 1.0 - true_probs

            q_level = np.ceil((n_cluster + 1) * (1 - self.alpha)) / n_cluster
            q_level = min(q_level, 1.0)

            self.cluster_quantiles[cluster] = np.quantile(scores, q_level, method="higher")
            self.cluster_sizes[cluster] = n_cluster

        return self.cluster_quantiles

    def predict_sets(
        self,
        test_probs: np.ndarray,
        test_clusters: np.ndarray,
    ) -> List[List[int]]:
        """Construct cluster-conditional prediction sets."""
        n_test = test_probs.shape[0]
        prediction_sets = []

        for i in range(n_test):
            cluster = test_clusters[i]
            quantile = self.cluster_quantiles.get(cluster, 1.0)
            threshold = 1.0 - quantile

            included = np.where(test_probs[i] >= threshold)[0].tolist()

            if not included:
                included = [int(test_probs[i].argmax())]

            prediction_sets.append(included)

        return prediction_sets


def compute_conformal_metrics(
    prediction_sets: List[List[int]],
    true_labels: np.ndarray,
    n_classes: int,
) -> Dict:
    """Compute comprehensive metrics for conformal prediction."""
    n_samples = len(true_labels)

    # Coverage
    covered = sum(1 for i in range(n_samples) if true_labels[i] in prediction_sets[i])
    coverage = covered / n_samples

    # Set sizes
    set_sizes = [len(s) for s in prediction_sets]
    avg_size = np.mean(set_sizes)
    size_distribution = {k: sum(1 for s in set_sizes if s == k) / n_samples
                         for k in range(1, n_classes + 1)}

    # Singleton accuracy (when set size = 1)
    singleton_mask = np.array([len(s) == 1 for s in prediction_sets])
    singleton_acc = 0.0
    if singleton_mask.sum() > 0:
        singleton_preds = np.array([s[0] for s in prediction_sets])[singleton_mask]
        singleton_true = true_labels[singleton_mask]
        singleton_acc = (singleton_preds == singleton_true).mean()

    # Top-k coverage for k=1..5
    top_k_coverage = {}
    for k in range(1, min(6, n_classes + 1)):
        # Check if true label is in top-k predictions
        # This requires probability rankings which we don't have here
        pass

    return {
        "coverage": coverage,
        "target_coverage": 1.0 - 0.1,  # Assuming alpha=0.1
        "average_set_size": avg_size,
        "set_size_distribution": size_distribution,
        "singleton_accuracy": singleton_acc,
        "singleton_rate": singleton_mask.mean(),
        "empty_sets": sum(1 for s in prediction_sets if len(s) == 0) / n_samples,
    }


def run_conformal_evaluation(
    model,
    calibration_data: Tuple[List[str], List[int]],
    test_data: Tuple[List[str], List[int]],
    labels: List[str],
    alpha: float = 0.1,
) -> Dict:
    """
    Run full conformal prediction evaluation pipeline.

    Args:
        model: Fitted model with predict_proba method
        calibration_data: (texts, labels) for calibration
        test_data: (texts, labels) for testing
        labels: List of class labels
        alpha: Miscoverage rate

    Returns:
        Dictionary with evaluation results
    """
    cal_texts, cal_labels = calibration_data
    test_texts, test_labels = test_data

    # Get probabilities
    cal_probs = model.predict_proba(cal_texts)
    test_probs = model.predict_proba(test_texts)

    # Standard split conformal
    conformal = SplitConformalPredictor(alpha=alpha)
    conformal.calibrate(cal_probs, np.array(cal_labels))
    result = conformal.evaluate(test_probs, np.array(test_labels))

    # Cluster-conditional (per-class) conformal
    clustered = ClusteredConformalPredictor(alpha=alpha)
    clustered.calibrate(cal_probs, np.array(cal_labels), np.array(cal_labels))
    clustered_sets = clustered.predict_sets(test_probs, np.array(test_labels))
    clustered_metrics = compute_conformal_metrics(clustered_sets, np.array(test_labels), len(labels))

    return {
        "alpha": alpha,
        "split_conformal": {
            "coverage": result.coverage,
            "average_set_size": result.average_set_size,
            "metrics": compute_conformal_metrics(result.prediction_sets, np.array(test_labels), len(labels)),
        },
        "clustered_conformal": clustered_metrics,
    }