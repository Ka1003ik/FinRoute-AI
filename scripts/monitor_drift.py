"""Data and model drift detection for FinRoute AI production monitoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.bert_tokenizer import load_distilbert_tokenizer, MAX_TOKEN_LENGTH
from src.preprocessing.text_vectorizer import make_base_vectorizer


warnings.filterwarnings("ignore")


class DriftDetector:
    """Drift detection for text classification pipeline."""

    def __init__(
        self,
        reference_data_path: Path,
        classical_model_path: Path,
        distilbert_model_path: Path,
        output_dir: Path,
    ):
        self.reference_data_path = reference_data_path
        self.classical_model_path = classical_model_path
        self.distilbert_model_path = distilbert_model_path
        self.output_dir = output_dir

        # Load reference data (training data statistics)
        self.reference_stats = self._compute_reference_stats()

    def _compute_reference_stats(self) -> Dict:
        """Compute reference statistics from training data."""
        # This would typically load the training split and compute statistics
        # For now, we'll load from a cached reference file if it exists
        reference_file = self.output_dir / "reference_stats.json"
        if reference_file.exists():
            with open(reference_file, "r") as f:
                return json.load(f)

        # Compute from training data
        train_path = self.reference_data_path / "train.csv"
        if train_path.exists():
            df = pd.read_csv(train_path, usecols=["Consumer complaint narrative", "Product"])
            stats = {
                "n_samples": len(df),
                "product_distribution": df["Product"].value_counts().to_dict(),
                "text_length_mean": df["Consumer complaint narrative"].str.len().mean(),
                "text_length_std": df["Consumer complaint narrative"].str.len().std(),
                "text_length_quantiles": df["Consumer complaint narrative"].str.len().quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).to_dict(),
                "vocabulary_stats": self._compute_vocabulary_stats(df["Consumer complaint narrative"].tolist()),
                "computed_at": datetime.now().isoformat(),
            }
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with open(reference_file, "w") as f:
                json.dump(stats, f, indent=2)
            return stats
        else:
            # Return empty stats - will be populated on first run
            return {
                "n_samples": 0,
                "product_distribution": {},
                "text_length_mean": 0,
                "text_length_std": 0,
                "text_length_quantiles": {},
                "vocabulary_stats": {},
                "computed_at": datetime.now().isoformat(),
            }

    def _compute_vocabulary_stats(self, texts: List[str]) -> Dict:
        """Compute vocabulary statistics from texts."""
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)

        from collections import Counter
        word_counts = Counter(all_words)

        return {
            "total_tokens": len(all_words),
            "unique_tokens": len(word_counts),
            "top_100_words": dict(word_counts.most_common(100)),
            "type_token_ratio": len(word_counts) / max(len(all_words), 1),
        }

    def detect_data_drift(
        self,
        new_data_path: Path,
        significance_level: float = 0.05,
    ) -> Dict:
        """Detect data drift between reference and new data."""
        # Load new data
        df_new = pd.read_csv(
            new_data_path,
            usecols=["Consumer complaint narrative", "Product"],
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )

        results = {
            "timestamp": datetime.now().isoformat(),
            "new_data_path": str(new_data_path),
            "new_n_samples": len(df_new),
            "reference_n_samples": self.reference_stats.get("n_samples", 0),
            "drift_detected": False,
            "drift_details": {},
        }

        # 1. Product distribution drift (Chi-square test)
        ref_dist = self.reference_stats.get("product_distribution", {})
        new_dist = df_new["Product"].value_counts().to_dict()

        all_products = set(ref_dist.keys()) | set(new_dist.keys())
        ref_counts = [ref_dist.get(p, 0) for p in all_products]
        new_counts = [new_dist.get(p, 0) for p in all_products]

        if sum(ref_counts) > 0 and sum(new_counts) > 0:
            # Normalize to expected frequencies
            ref_total = sum(ref_counts)
            new_total = sum(new_counts)
            expected = [c / ref_total * new_total for c in ref_counts]

            chi2, p_value = stats.chisquare(new_counts, expected)
            results["drift_details"]["product_distribution"] = {
                "chi2_statistic": float(chi2),
                "p_value": float(p_value),
                "drift_detected": p_value < significance_level,
                "reference_distribution": ref_dist,
                "new_distribution": new_dist,
            }
            if p_value < significance_level:
                results["drift_detected"] = True

        # 2. Text length distribution drift (KS test)
        ref_lengths = self._get_reference_lengths()
        new_lengths = df_new["Consumer complaint narrative"].str.len().values

        if len(ref_lengths) > 0 and len(new_lengths) > 0:
            ks_stat, p_value = stats.ks_2samp(ref_lengths, new_lengths)
            results["drift_details"]["text_length"] = {
                "ks_statistic": float(ks_stat),
                "p_value": float(p_value),
                "drift_detected": p_value < significance_level,
                "reference_mean": float(np.mean(ref_lengths)) if len(ref_lengths) > 0 else 0,
                "new_mean": float(np.mean(new_lengths)),
                "reference_std": float(np.std(ref_lengths)) if len(ref_lengths) > 0 else 0,
                "new_std": float(np.std(new_lengths)),
            }
            if p_value < significance_level:
                results["drift_detected"] = True

        # 3. Vocabulary drift (Jensen-Shannon divergence on top words)
        ref_vocab = self.reference_stats.get("vocabulary_stats", {}).get("top_100_words", {})
        new_vocab = self._compute_vocabulary_stats(df_new["Consumer complaint narrative"].tolist()).get("top_100_words", {})

        all_words = set(ref_vocab.keys()) | set(new_vocab.keys())
        ref_probs = np.array([ref_vocab.get(w, 0) for w in all_words], dtype=float)
        new_probs = np.array([new_vocab.get(w, 0) for w in all_words], dtype=float)

        if ref_probs.sum() > 0 and new_probs.sum() > 0:
            ref_probs = ref_probs / ref_probs.sum()
            new_probs = new_probs / new_probs.sum()
            js_div = jensenshannon(ref_probs, new_probs)
            results["drift_details"]["vocabulary"] = {
                "jensen_shannon_divergence": float(js_div),
                "drift_detected": js_div > 0.1,  # Threshold for JS divergence
            }
            if js_div > 0.1:
                results["drift_detected"] = True

        return results

    def _get_reference_lengths(self) -> np.ndarray:
        """Get reference text lengths (approximate from quantiles)."""
        quantiles = self.reference_stats.get("text_length_quantiles", {})
        if not quantiles:
            return np.array([])

        # Reconstruct approximate distribution from quantiles
        # This is a simplification - in practice you'd store the actual lengths
        mean = self.reference_stats.get("text_length_mean", 1000)
        std = self.reference_stats.get("text_length_std", 500)
        n_samples = self.reference_stats.get("n_samples", 10000)

        return np.random.normal(mean, std, min(n_samples, 10000))

    def detect_prediction_drift(
        self,
        new_data_path: Path,
        batch_size: int = 32,
    ) -> Dict:
        """Detect prediction drift by comparing model predictions on new vs reference data."""
        # This requires loading models and running inference
        # For now, return a placeholder structure
        return {
            "timestamp": datetime.now().isoformat(),
            "prediction_drift": {
                "classical_model": {"drift_detected": False, "details": "Not implemented yet"},
                "distilbert_model": {"drift_detected": False, "details": "Not implemented yet"},
                "ensemble": {"drift_detected": False, "details": "Not implemented yet"},
            },
        }

    def detect_concept_drift(
        self,
        new_data_path: Path,
        labels_path: Optional[Path] = None,
    ) -> Dict:
        """Detect concept drift (change in P(y|x)) using labeled data if available."""
        # Requires labeled data to compare true labels vs predictions
        # For now, return a placeholder
        return {
            "timestamp": datetime.now().isoformat(),
            "concept_drift": {
                "drift_detected": False,
                "details": "Requires labeled data for concept drift detection",
            },
        }

    def run_full_drift_check(
        self,
        new_data_path: Path,
        significance_level: float = 0.05,
    ) -> Dict:
        """Run complete drift detection suite."""
        print(f"Running drift detection on {new_data_path}...")

        data_drift = self.detect_data_drift(new_data_path, significance_level)
        prediction_drift = self.detect_prediction_drift(new_data_path)
        concept_drift = self.detect_concept_drift(new_data_path)

        full_report = {
            "timestamp": datetime.now().isoformat(),
            "new_data_path": str(new_data_path),
            "reference_stats_computed_at": self.reference_stats.get("computed_at"),
            "data_drift": data_drift,
            "prediction_drift": prediction_drift,
            "concept_drift": concept_drift,
            "overall_drift_detected": data_drift["drift_detected"],
            "recommendations": self._generate_recommendations(data_drift, prediction_drift, concept_drift),
        }

        # Save report
        self.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.output_dir / f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, "w") as f:
            json.dump(full_report, f, indent=2)

        print(f"Drift report saved to {report_path}")
        print(f"Overall drift detected: {full_report['overall_drift_detected']}")

        return full_report

    def _generate_recommendations(
        self,
        data_drift: Dict,
        prediction_drift: Dict,
        concept_drift: Dict,
    ) -> List[str]:
        """Generate actionable recommendations based on drift detection results."""
        recommendations = []

        if data_drift["drift_detected"]:
            recommendations.append(
                "DATA DRIFT DETECTED: Input data distribution has shifted significantly. "
                "Consider retraining models with recent data."
            )

            for check_name, check_result in data_drift.get("drift_details", {}).items():
                if check_result.get("drift_detected", False):
                    if check_name == "product_distribution":
                        recommendations.append(
                            f"  - Product category distribution changed. "
                            f"Review if new complaint types are emerging."
                        )
                    elif check_name == "text_length":
                        recommendations.append(
                            f"  - Text length distribution shifted. "
                            f"Check for changes in complaint submission format."
                        )
                    elif check_name == "vocabulary":
                        recommendations.append(
                            f"  - Vocabulary drift detected. "
                            f"New terminology or language patterns in complaints."
                        )

        if not data_drift["drift_detected"]:
            recommendations.append("No significant data drift detected. Models are likely still valid.")

        return recommendations


def create_reference_stats(
    train_csv_path: Path,
    output_dir: Path,
) -> Dict:
    """Create reference statistics from training data."""
    df = pd.read_csv(
        train_csv_path,
        usecols=["Consumer complaint narrative", "Product"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    stats = {
        "n_samples": len(df),
        "product_distribution": df["Product"].value_counts().to_dict(),
        "text_length_mean": float(df["Consumer complaint narrative"].str.len().mean()),
        "text_length_std": float(df["Consumer complaint narrative"].str.len().std()),
        "text_length_quantiles": df["Consumer complaint narrative"].str.len().quantile(
            [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        ).to_dict(),
        "vocabulary_stats": _compute_vocabulary_stats(df["Consumer complaint narrative"].tolist()),
        "computed_at": datetime.now().isoformat(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "reference_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Reference statistics saved to {output_dir / 'reference_stats.json'}")
    return stats


def _compute_vocabulary_stats(texts: List[str]) -> Dict:
    """Compute vocabulary statistics from texts."""
    all_words = []
    for text in texts:
        words = text.lower().split()
        all_words.extend(words)

    from collections import Counter
    word_counts = Counter(all_words)

    return {
        "total_tokens": len(all_words),
        "unique_tokens": len(word_counts),
        "top_100_words": dict(word_counts.most_common(100)),
        "type_token_ratio": len(word_counts) / max(len(all_words), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Drift detection for FinRoute AI")
    parser.add_argument(
        "--mode",
        choices=["create_reference", "detect_drift", "full_check"],
        default="full_check",
        help="Operation mode",
    )
    parser.add_argument(
        "--reference-data",
        type=Path,
        default=ROOT / "data" / "processed" / "splits_v3",
        help="Path to reference data directory (train.csv)",
    )
    parser.add_argument(
        "--new-data",
        type=Path,
        required=False,
        help="Path to new data CSV for drift detection",
    )
    parser.add_argument(
        "--classical-model",
        type=Path,
        default=ROOT / "outputs" / "experiments" / "v3" / "classical" / "model" / "classical_best.joblib",
        help="Path to classical model",
    )
    parser.add_argument(
        "--distilbert-model",
        type=Path,
        default=ROOT / "models" / "transformer" / "distilbert_product_classifier_v3",
        help="Path to DistilBERT model",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "drift_monitoring",
        help="Output directory for drift reports",
    )
    parser.add_argument(
        "--significance-level",
        type=float,
        default=0.05,
        help="Significance level for statistical tests",
    )

    args = parser.parse_args()

    if args.mode == "create_reference":
        train_path = args.reference_data / "train.csv"
        if not train_path.exists():
            print(f"Error: Training data not found at {train_path}", file=sys.stderr)
            sys.exit(1)
        create_reference_stats(train_path, args.output_dir)

    elif args.mode in ("detect_drift", "full_check"):
        if not args.new_data:
            print("Error: --new-data is required for drift detection", file=sys.stderr)
            sys.exit(1)

        detector = DriftDetector(
            reference_data_path=args.reference_data,
            classical_model_path=args.classical_model,
            distilbert_model_path=args.distilbert_model,
            output_dir=args.output_dir,
        )

        if args.mode == "detect_drift":
            detector.detect_data_drift(args.new_data, args.significance_level)
        else:
            detector.run_full_drift_check(args.new_data, args.significance_level)


if __name__ == "__main__":
    main()