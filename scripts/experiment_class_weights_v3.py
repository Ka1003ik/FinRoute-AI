"""Compare fixed LinearSVC class-weight strengths on the audited v3 split."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "splits_v3"
AUDIT_PATH = ROOT / "outputs" / "leakage_audit" / "independent_saved_split_audit_v3_hashed.json"
OUTPUT_DIR = ROOT / "outputs" / "experiments" / "v3" / "class_weight_sensitivity"

TEXT_COLUMN = "Consumer complaint narrative"
LABEL_COLUMN = "Product"
EXPECTED_ROWS = {"train": 96_890, "validation": 12_112}
RANDOM_STATE = 42
CLASS_WEIGHT_POWERS = (0.0, 0.5, 1.0)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import metrics_from_predictions
from src.preprocessing.text_vectorizer import (
    BASE_VECTORIZER_DESCRIPTION,
    make_base_vectorizer,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs() -> tuple[dict, str, dict[str, str], pd.DataFrame, pd.DataFrame, np.ndarray]:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment directory: {OUTPUT_DIR}")
    if not AUDIT_PATH.is_file():
        raise FileNotFoundError(f"Required independent v3 audit not found: {AUDIT_PATH}")

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    audit_hash = sha256_file(AUDIT_PATH)
    if audit.get("project") != "FinRoute AI" or audit.get("dataset_version") != "v3":
        raise ValueError("Audit report does not describe the expected FinRoute AI v3 split.")
    if audit.get("component_threshold") != "Jaccard = 1.00":
        raise ValueError("Audit report does not describe the expected v3 grouping.")

    checks = audit.get("final_checks", {})
    required_checks = (
        "all_three_saved_files_audited",
        "complete_rows_match_expected_source_rows",
        "all_product_distributions_match",
        "all_components_remain_intact",
        "all_unique_narratives_remain_intact",
        "no_identical_complete_rows_cross_partitions",
        "all_original_records_preserved",
    )
    failed = [name for name in required_checks if checks.get(name) is not True]
    if failed:
        raise RuntimeError("Independent split audit failed: " + ", ".join(failed))
    if checks.get("source_dataset_modified") is not False or checks.get("split_files_modified") is not False:
        raise RuntimeError("Audit does not confirm unchanged source and split files.")

    overlap = audit.get("cross_partition_checks", {})
    overlap_fields = (
        "cross_partition_component_overlap_count",
        "cross_partition_unique_narrative_overlap_count",
        "cross_partition_exact_row_overlap_count",
    )
    if any(overlap.get(field) != 0 for field in overlap_fields):
        raise RuntimeError("Independent audit reports cross-partition leakage.")

    source_path = ROOT / "data" / "processed" / audit["source_dataset"]
    if not source_path.is_file() or sha256_file(source_path) != audit.get("source_dataset_sha256"):
        raise RuntimeError("Source dataset does not match the SHA-256 recorded by the audit.")

    split_hashes = {}
    frames = {}
    read_options = {
        "usecols": [TEXT_COLUMN, LABEL_COLUMN],
        "dtype": str,
        "keep_default_na": False,
        "encoding": "utf-8-sig",
    }
    for name in ("train", "validation"):
        path = SPLIT_DIR / f"{name}.csv"
        expected_hash = audit.get("saved_split_sha256", {}).get(name)
        if not path.is_file() or not isinstance(expected_hash, str):
            raise FileNotFoundError(f"Required audited {name} split or hash is missing.")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"{name}.csv does not match the independent audit SHA-256.")
        split_hashes[name] = actual_hash
        frame = pd.read_csv(path, **read_options)
        if len(frame) != EXPECTED_ROWS[name]:
            raise ValueError(f"Unexpected {name} row count: {len(frame):,}.")
        if frame[[TEXT_COLUMN, LABEL_COLUMN]].eq("").any().any():
            raise ValueError(f"Empty narrative or Product value found in {name}.")
        partition = audit["partitions"][name]
        actual_distribution = {
            str(label): int(count) for label, count in frame[LABEL_COLUMN].value_counts().items()
        }
        if actual_distribution != partition["product_distribution"]:
            raise ValueError(f"{name} Product distribution differs from the audit report.")
        frames[name] = frame

    classes = np.sort(frames["train"][LABEL_COLUMN].unique())
    if len(classes) != 11 or set(classes) != set(frames["validation"][LABEL_COLUMN].unique()):
        raise ValueError("Train and validation must contain the same 11 Product categories.")
    return audit, audit_hash, split_hashes, frames["train"], frames["validation"], classes


def make_class_weights(labels: np.ndarray, classes: np.ndarray, power: float) -> dict[str, float]:
    counts = pd.Series(labels).value_counts()
    ratios = np.asarray(
        [len(labels) / (len(classes) * counts[label]) for label in classes],
        dtype=np.float64,
    )
    weights = ratios**power
    weights /= np.average(weights, weights=[counts[label] for label in classes])
    return {str(label): float(weight) for label, weight in zip(classes, weights, strict=True)}


def run_experiment(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    classes: np.ndarray,
    stage: Path,
) -> tuple[dict, dict[str, dict]]:
    vectorizer = make_base_vectorizer()
    x_train = vectorizer.fit_transform(train[TEXT_COLUMN])
    x_validation = vectorizer.transform(validation[TEXT_COLUMN])
    y_train = train[LABEL_COLUMN].to_numpy()
    y_validation = validation[LABEL_COLUMN].to_numpy()

    results = {}
    confusion_dir = stage / "confusion_matrices"
    confusion_dir.mkdir(parents=True)
    for power in CLASS_WEIGHT_POWERS:
        name = f"weight_power_{power:g}"
        weights = make_class_weights(y_train, classes, power)
        model = LinearSVC(
            C=1.0,
            class_weight=weights,
            max_iter=5_000,
            random_state=RANDOM_STATE,
        )
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started

        if set(map(str, model.classes_)) != set(map(str, classes)):
            raise RuntimeError(f"{name} did not learn all expected Product labels.")
        metrics, matrix = metrics_from_predictions(
            y_validation,
            model.predict(x_validation),
            classes,
            rankings=model.decision_function(x_validation),
        )
        metrics["class_weight_power"] = power
        metrics["class_weights"] = weights
        metrics["fit_seconds"] = round(fit_seconds, 2)
        metrics["warnings"] = [str(item.message) for item in caught]
        results[name] = metrics
        pd.DataFrame(matrix, index=classes, columns=classes).rename_axis(
            index="actual_product", columns="predicted_product"
        ).to_csv(confusion_dir / f"{name}_validation_confusion.csv", encoding="utf-8")
        print(
            f"{name}: macro-F1={metrics['macro_f1']:.4f}, "
            f"macro-recall={metrics['macro_recall']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}, fit={fit_seconds:.1f}s",
            flush=True,
        )

    return {
        "vectorizer": BASE_VECTORIZER_DESCRIPTION,
        "tfidf_train_shape": list(x_train.shape),
        "tfidf_validation_shape": list(x_validation.shape),
        "training_rows_without_tfidf_features": int((x_train.getnnz(axis=1) == 0).sum()),
        "validation_rows_without_tfidf_features": int((x_validation.getnnz(axis=1) == 0).sum()),
    }, results


def main() -> None:
    started = time.perf_counter()
    audit, audit_hash, split_hashes, train, validation, classes = load_inputs()
    source_path = ROOT / "data" / "processed" / audit["source_dataset"]
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".class_weight_sensitivity_", dir=OUTPUT_DIR.parent))
    try:
        vectorization, results = run_experiment(train, validation, classes, stage)
        if sha256_file(AUDIT_PATH) != audit_hash:
            raise RuntimeError("Independent audit report changed during training.")
        if sha256_file(source_path) != audit["source_dataset_sha256"]:
            raise RuntimeError("Source dataset changed during training.")
        if any(sha256_file(SPLIT_DIR / f"{name}.csv") != digest for name, digest in split_hashes.items()):
            raise RuntimeError("An audited train or validation split changed during training.")
        report = {
            "project": "FinRoute AI",
            "dataset_version": "v3",
            "experiment": "LinearSVC class-weight sensitivity",
            "purpose": "Validation-only analysis; exploratory results are not a frozen candidate.",
            "grouping": audit["component_threshold"],
            "train_rows": len(train),
            "validation_rows": len(validation),
            "train_class_distribution": {
                str(label): int(count) for label, count in train[LABEL_COLUMN].value_counts().items()
            },
            "validation_class_distribution": {
                str(label): int(count) for label, count in validation[LABEL_COLUMN].value_counts().items()
            },
            "model_parameters": {
                "estimator": "sklearn.svm.LinearSVC",
                "C": 1.0,
                "max_iter": 5_000,
                "random_state": RANDOM_STATE,
                "class_weight_powers": list(CLASS_WEIGHT_POWERS),
                "weight_definition": (
                    "(train_rows / (class_count * class_frequency)) ** power, "
                    "normalized to unit mean over training rows"
                ),
                "selection_metric": "validation_macro_f1",
            },
            "vectorization": vectorization,
            "results": results,
            "timing_seconds": round(time.perf_counter() - started, 2),
            "input_sha256": {
                "audit_report": audit_hash,
                "source_dataset": audit["source_dataset_sha256"],
                "train_csv": split_hashes["train"],
                "validation_csv": split_hashes["validation"],
            },
            "test_rows_loaded": 0,
            "test_rows_evaluated": 0,
            "test_policy": "The held-out test CSV was not opened, loaded, predicted on, or evaluated.",
            "candidate_status": (
                "No candidate was frozen or promoted. Any later test evaluation requires a newly "
                "frozen candidate and one legitimate single test evaluation."
            ),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
        }
        (stage / "validation_experiment.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if OUTPUT_DIR.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment directory: {OUTPUT_DIR}")
        stage.rename(OUTPUT_DIR)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

    print(f"Experiment artifacts: {OUTPUT_DIR}", flush=True)
    print("Test data was not loaded or evaluated.", flush=True)


if __name__ == "__main__":
    main()
