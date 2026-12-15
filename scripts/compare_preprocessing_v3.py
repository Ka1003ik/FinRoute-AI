"""Compare classic text preprocessing variants on the saved v3 train/validation split."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import sys
import tempfile
import time
import warnings
from functools import lru_cache
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import sklearn
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import SGDClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import metrics_from_predictions
from src.preprocessing.clean_text import clean_narrative
from src.preprocessing.text_vectorizer import make_base_vectorizer


SPLIT_DIR = ROOT / "data" / "processed" / "splits_v3"
AUDIT_PATH = ROOT / "outputs" / "leakage_audit" / "independent_saved_split_audit_v3_hashed.json"
OUTPUT_DIR = ROOT / "outputs" / "experiments" / "v3" / "preprocessing_comparison"
TEXT_COLUMN = "Consumer complaint narrative"
LABEL_COLUMN = "Product"
EXPECTED_ROWS = {"train": 96_890, "validation": 12_112}
EXPECTED_CLASSES = 11
RANDOM_STATE = 42
TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")

SGD_CLASSIFIER_CONFIG = {
    "loss": "log_loss",
    "penalty": "l2",
    "alpha": 1e-5,
    "class_weight": "balanced",
    "max_iter": 1_000,
    "tol": 1e-3,
    "random_state": RANDOM_STATE,
}

_STEMMER = PorterStemmer()
_LEMMATIZER = WordNetLemmatizer()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=250_000)
def _stem(token: str) -> str:
    return _STEMMER.stem(token)


@lru_cache(maxsize=250_000)
def _lemmatize(token: str) -> str:
    return _LEMMATIZER.lemmatize(token)


def _transformed_tokens(text: str, transform) -> list[str]:
    return [transform(token) for token in TOKEN_PATTERN.findall(text)]


def _stem_tokens(text: str) -> list[str]:
    return _transformed_tokens(text, _stem)


def _lemmatize_tokens(text: str) -> list[str]:
    return _transformed_tokens(text, _lemmatize)


def make_vectorizer(method: str):
    if method == "baseline":
        return make_base_vectorizer()

    vectorizer = make_base_vectorizer()
    if method == "stopword_removal":
        vectorizer.set_params(stop_words=sorted(ENGLISH_STOP_WORDS))
    elif method == "stemming":
        vectorizer.set_params(tokenizer=_stem_tokens, token_pattern=None)
    elif method == "lemmatization":
        vectorizer.set_params(tokenizer=_lemmatize_tokens, token_pattern=None)
    else:
        raise ValueError(f"Unknown preprocessing method: {method}")
    return vectorizer


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, str], str]:
    if not AUDIT_PATH.is_file():
        raise FileNotFoundError(f"Required independent split audit is missing: {AUDIT_PATH}")

    audit_hash = sha256_file(AUDIT_PATH)
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if audit.get("dataset_version") != "v3":
        raise ValueError("The independent split audit is not for dataset v3.")

    expected_hashes = audit.get("saved_split_sha256", {})
    split_hashes = {}
    for name in ("train", "validation"):
        path = SPLIT_DIR / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required {name} split is missing: {path}")
        split_hashes[name] = sha256_file(path)
        if split_hashes[name] != expected_hashes.get(name):
            raise RuntimeError(f"The saved {name} split does not match the independent audit hash.")

    read_options = {
        "usecols": [TEXT_COLUMN, LABEL_COLUMN],
        "dtype": str,
        "keep_default_na": False,
        "encoding": "utf-8-sig",
    }
    train = pd.read_csv(SPLIT_DIR / "train.csv", **read_options)
    validation = pd.read_csv(SPLIT_DIR / "validation.csv", **read_options)
    for name, frame in (("train", train), ("validation", validation)):
        if len(frame) != EXPECTED_ROWS[name]:
            raise ValueError(f"Unexpected {name} row count: {len(frame):,}.")
        if frame[[TEXT_COLUMN, LABEL_COLUMN]].eq("").any().any():
            raise ValueError(f"Empty narrative or Product value found in {name}.")
        audited_distribution = audit["partitions"][name]["product_distribution"]
        actual_distribution = {
            str(label): int(count)
            for label, count in frame[LABEL_COLUMN].value_counts().items()
        }
        if actual_distribution != audited_distribution:
            raise ValueError(f"{name} Product distribution differs from the independent audit.")

    classes = np.sort(train[LABEL_COLUMN].unique())
    if len(classes) != EXPECTED_CLASSES or set(classes) != set(validation[LABEL_COLUMN].unique()):
        raise ValueError("Train and validation must contain the same 11 Product categories.")
    if sha256_file(AUDIT_PATH) != audit_hash:
        raise RuntimeError("The independent split audit changed while inputs were being loaded.")
    return train, validation, classes, split_hashes, audit_hash


def run_comparison(train: pd.DataFrame, validation: pd.DataFrame, classes: np.ndarray) -> list[dict]:
    methods = ("baseline", "stopword_removal", "stemming", "lemmatization")
    results = []
    y_train = train[LABEL_COLUMN].to_numpy()
    y_validation = validation[LABEL_COLUMN].to_numpy()

    for method in methods:
        print(f"\n[{method}] fitting TF-IDF on train rows...", flush=True)
        vectorizer = make_vectorizer(method)
        started = time.perf_counter()
        x_train = vectorizer.fit_transform(train[TEXT_COLUMN])
        vectorizer_seconds = time.perf_counter() - started
        x_validation = vectorizer.transform(validation[TEXT_COLUMN])

        model = SGDClassifier(**SGD_CLASSIFIER_CONFIG)
        print(f"[{method}] training classifier...", flush=True)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started

        predictions = model.predict(x_validation)
        metrics, confusion = metrics_from_predictions(
            y_validation,
            predictions,
            classes,
        )
        results.append({
            "method": method,
            "tfidf_features": int(x_train.shape[1]),
            "train_empty_feature_rows": int((x_train.getnnz(axis=1) == 0).sum()),
            "validation_empty_feature_rows": int((x_validation.getnnz(axis=1) == 0).sum()),
            "vectorizer_fit_seconds": round(vectorizer_seconds, 2),
            "classifier_fit_seconds": round(fit_seconds, 2),
            "warnings": [str(item.message) for item in caught],
            "metrics": metrics,
            "confusion_matrix": confusion.tolist(),
        })
        print(
            f"[{method}] macro-F1={metrics['macro_f1']:.4f} | "
            f"accuracy={metrics['accuracy']:.4f} | "
            f"macro-recall={metrics['macro_recall']:.4f} | "
            f"features={x_train.shape[1]:,} | "
            f"vectorizer={vectorizer_seconds:.1f}s | classifier={fit_seconds:.1f}s",
            flush=True,
        )
        del vectorizer, x_train, x_validation, model, predictions, confusion

    baseline = results[0]["metrics"]
    for result in results:
        result["delta_vs_baseline"] = {
            key: round(result["metrics"][key] - baseline[key], 8)
            for key in ("macro_f1", "accuracy", "macro_recall")
        }
    return results


def write_results(
    stage: Path,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    results: list[dict],
    split_hashes: dict[str, str],
    audit_hash: str,
    elapsed_seconds: float,
) -> None:
    labels = sorted(train[LABEL_COLUMN].unique())
    for result in results:
        pd.DataFrame(
            result.pop("confusion_matrix"),
            index=labels,
            columns=labels,
        ).to_csv(stage / f"{result['method']}_validation_confusion.csv", encoding="utf-8")

    comparison = []
    for result in results:
        row = {
            "method": result["method"],
            "tfidf_features": result["tfidf_features"],
            "macro_f1": result["metrics"]["macro_f1"],
            "delta_macro_f1": result["delta_vs_baseline"]["macro_f1"],
            "accuracy": result["metrics"]["accuracy"],
            "delta_accuracy": result["delta_vs_baseline"]["accuracy"],
            "macro_recall": result["metrics"]["macro_recall"],
            "delta_macro_recall": result["delta_vs_baseline"]["macro_recall"],
            "vectorizer_fit_seconds": result["vectorizer_fit_seconds"],
            "classifier_fit_seconds": result["classifier_fit_seconds"],
        }
        comparison.append(row)
    pd.DataFrame(comparison).to_csv(stage / "comparison.csv", index=False, encoding="utf-8")

    report = {
        "project": "FinRoute AI",
        "dataset_version": "v3",
        "experiment": "classical_text_preprocessing_comparison",
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows_loaded": 0,
        "test_rows_evaluated": 0,
        "class_labels": labels,
        "classifier": {
            "type": "SGDClassifier",
            "parameters": SGD_CLASSIFIER_CONFIG,
            "selection": (
                "Fixed to the existing classical v3 SGD candidate for a tractable four-variant "
                "comparison; no tuning on validation."
            ),
        },
        "preprocessing": {
            "baseline": "Existing clean_narrative and shared TF-IDF configuration.",
            "stopword_removal": "Scikit-learn English stopword set; removed before n-gram construction.",
            "stemming": "NLTK PorterStemmer applied to baseline tokens.",
            "lemmatization": "NLTK WordNetLemmatizer with its default noun POS; WordNet corpus required.",
            "shared_tfidf": {
                "max_features": 300_000,
                "min_df": 3,
                "ngram_range": [1, 2],
                "token_pattern": r"(?u)\b\w\w+\b",
            },
        },
        "input_sha256": {
            "independent_audit": audit_hash,
            "train_csv": split_hashes["train"],
            "validation_csv": split_hashes["validation"],
        },
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "nltk": nltk.__version__,
        },
        "results": results,
        "timing_seconds": {"whole_run": round(elapsed_seconds, 2)},
        "test_policy": "test.csv was not opened, hashed, loaded, predicted on, or evaluated.",
        "reproduction_command": f'"{sys.executable}" scripts/compare_preprocessing_v3.py',
    }
    (stage / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    started = time.perf_counter()
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {OUTPUT_DIR}")

    try:
        _LEMMATIZER.lemmatize("accounts")
    except LookupError as error:
        raise RuntimeError(
            "NLTK WordNet data is required for lemmatization. Install it with "
            "'python -m nltk.downloader wordnet' and rerun."
        ) from error

    print("=" * 68)
    print("FINROUTE AI | V3 PREPROCESSING COMPARISON")
    print("Train/validation only; test.csv is not opened or evaluated.")
    print("=" * 68, flush=True)
    train, validation, classes, split_hashes, audit_hash = load_inputs()
    print(
        f"Verified saved splits: train={len(train):,}, validation={len(validation):,}, "
        f"classes={len(classes)}",
        flush=True,
    )
    results = run_comparison(train, validation, classes)

    if sha256_file(AUDIT_PATH) != audit_hash:
        raise RuntimeError("The independent split audit changed during the experiment.")
    for name, digest in split_hashes.items():
        if sha256_file(SPLIT_DIR / f"{name}.csv") != digest:
            raise RuntimeError(f"The saved {name} split changed during the experiment.")

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".preprocessing_comparison_", dir=OUTPUT_DIR.parent))
    try:
        write_results(
            stage,
            train,
            validation,
            results,
            split_hashes,
            audit_hash,
            time.perf_counter() - started,
        )
        if OUTPUT_DIR.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment output: {OUTPUT_DIR}")
        stage.rename(OUTPUT_DIR)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

    print("\nPREPROCESSING COMPARISON COMPLETED")
    print(f"Results: {OUTPUT_DIR}")
    print("Test data was not opened or evaluated.", flush=True)


if __name__ == "__main__":
    main()
