"""Fine-tune a pinned DeBERTa-v3-base candidate on FinRoute AI v3 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRANSFORMER_DIR = ROOT / "models" / "transformer"
HF_HOME = TRANSFORMER_DIR / "hf_home"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_XET_CACHE", str(HF_HOME / "xet"))

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import metrics_from_predictions
from src.evaluation.threshold_optimizer import (
    select_best_threshold_strategy,
    apply_per_class_thresholds,
)
from src.features.bert_tokenizer import MAX_TOKEN_LENGTH, TextBatchCollator
from src.models.focal_loss import ClassBalancedFocalLoss, compute_class_weights


SPLIT_DIR = ROOT / "data" / "processed" / "splits_v3"
AUDIT_PATH = ROOT / "outputs" / "leakage_audit" / "independent_saved_split_audit_v3_hashed.json"
CACHE_DIR = TRANSFORMER_DIR / "cache"
CHECKPOINT_DIR = TRANSFORMER_DIR / "deberta_v3_checkpoints"
MODEL_DIR = TRANSFORMER_DIR / "deberta_product_classifier_v3"
OUTPUT_DIR = ROOT / "outputs" / "experiments" / "v3" / "deberta"
REPORT_PATH = OUTPUT_DIR / "validation.json"
CONFUSION_PATH = OUTPUT_DIR / "validation_confusion.csv"

MODEL_ID = "microsoft/deberta-v3-base"
MODEL_REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
TEXT_COLUMN = "Consumer complaint narrative"
LABEL_COLUMN = "Product"
EXPECTED_ROWS = {"train": 96_890, "validation": 12_112}
EXPECTED_CLASSES = 11
RANDOM_STATE = 42
NUM_TRAIN_EPOCHS = 4
TRAIN_BATCH_SIZE = 2
EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.2  # Increased warmup for stability
EARLY_STOPPING_PATIENCE = 2
FOCAL_LOSS_GAMMA = 2.0
FOCAL_LOSS_BETA = 0.9999
MAX_GRAD_NORM = 1.0  # Gradient clipping for stability


class ComplaintDataset(Dataset):
    """Keep narratives on CPU and tokenize them in the batch collator."""

    def __init__(self, texts: pd.Series, labels: np.ndarray) -> None:
        self.texts = texts.tolist()
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {"text": self.texts[index], "labels": int(self.labels[index])}


class ClassWeightedTrainer(Trainer):
    """Use Class-Balanced Focal Loss for handling class imbalance."""

    def __init__(
        self,
        samples_per_class: list[int],
        gamma: float = 2.0,
        beta: float = 0.9999,
        *args,
        **kwargs,
    ) -> None:
        self.samples_per_class = samples_per_class
        self.gamma = gamma
        self.beta = beta
        self.focal_loss_fn = ClassBalancedFocalLoss(
            samples_per_class=samples_per_class,
            gamma=gamma,
            beta=beta,
        )
        super().__init__(*args, **kwargs)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = self.focal_loss_fn(
            outputs.logits.float(),
            labels,
        )
        return (loss, outputs) if return_outputs else loss


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(
        SPLIT_DIR / f"{name}.csv",
        usecols=[TEXT_COLUMN, LABEL_COLUMN],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )


def verify_inputs() -> tuple[dict, dict[str, str], pd.DataFrame, pd.DataFrame, list[str]]:
    if not AUDIT_PATH.is_file():
        raise FileNotFoundError(f"Hashed v3 split audit not found: {AUDIT_PATH}")

    audit_hash = sha256_file(AUDIT_PATH)
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if (
        audit.get("project") != "FinRoute AI"
        or audit.get("dataset_version") != "v3"
        or audit.get("component_threshold") != "Jaccard = 1.00"
    ):
        raise ValueError("Audit report does not describe the expected FinRoute AI v3 split.")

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
    failed = [check for check in required_checks if checks.get(check) is not True]
    if failed:
        raise ValueError(f"Independent split audit checks failed: {failed}")
    if checks.get("test_set_evaluated") is not False:
        raise ValueError("Audit does not confirm that the final test set remains unevaluated.")

    input_hashes = {}
    for name in EXPECTED_ROWS:
        path = SPLIT_DIR / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required {name} split not found: {path}")
        actual_hash = sha256_file(path)
        if actual_hash != audit.get("saved_split_sha256", {}).get(name):
            raise RuntimeError(f"{name}.csv does not match the independent audit SHA-256.")
        input_hashes[name] = actual_hash

    train = read_split("train")
    validation = read_split("validation")
    for name, frame in (("train", train), ("validation", validation)):
        if len(frame) != EXPECTED_ROWS[name]:
            raise ValueError(f"Unexpected {name} row count: {len(frame):,}.")
        if frame[[TEXT_COLUMN, LABEL_COLUMN]].eq("").any().any():
            raise ValueError(f"Empty narrative or Product value found in {name}.")
        expected_distribution = audit["partitions"][name]["product_distribution"]
        actual_distribution = {
            str(label): int(count)
            for label, count in frame[LABEL_COLUMN].value_counts().items()
        }
        if actual_distribution != expected_distribution:
            raise ValueError(f"{name} Product distribution differs from the audit report.")

    labels = sorted(train[LABEL_COLUMN].unique())
    if len(labels) != EXPECTED_CLASSES or set(labels) != set(validation[LABEL_COLUMN].unique()):
        raise ValueError("Train and validation must contain the same 11 Product categories.")
    if sha256_file(AUDIT_PATH) != audit_hash:
        raise RuntimeError("The audit report changed while inputs were being verified.")
    print("Hashed train/validation split audit: PASS", flush=True)
    return audit, input_hashes, train, validation, labels


def run_metadata(input_hashes: dict[str, str], labels: list[str], args) -> dict:
    return {
        "dataset_version": "v3",
        "audit_report_sha256": sha256_file(AUDIT_PATH),
        "split_sha256": input_hashes,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "labels": labels,
        "random_state": RANDOM_STATE,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "max_token_length": args.max_token_length,
        "class_weighting": "Class-Balanced Focal Loss (Cui et al., CVPR 2019)",
        "focal_loss_gamma": FOCAL_LOSS_GAMMA,
        "focal_loss_beta": FOCAL_LOSS_BETA,
        "max_grad_norm": MAX_GRAD_NORM,
        "lr_scheduler_type": "cosine",
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "gradient_checkpointing": args.gradient_checkpointing,
        "mixed_precision": "fp16",
        "master_weight_dtype": "float32",
        "optimizer": "adamw_torch",
    }


def prepare_checkpoint_directory(metadata: dict, create: bool) -> None:
    if create:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT_DIR.exists():
        return

    metadata_path = CHECKPOINT_DIR / "run_metadata.json"
    items = list(CHECKPOINT_DIR.iterdir())
    if metadata_path.is_file():
        if json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
            if get_last_checkpoint(str(CHECKPOINT_DIR)):
                raise RuntimeError("Checkpoint metadata differs from this run; refusing to resume.")
            if create:
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                print("No epoch checkpoint exists; updated metadata for the new configuration.", flush=True)
            else:
                print("No epoch checkpoint exists; metadata will update when training starts.", flush=True)
    elif items:
        raise RuntimeError("Checkpoint files exist without run metadata; refusing to resume.")
    elif create:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or preflight DeBERTa-v3-base on v3.")
    parser.add_argument("--epochs", type=int, default=NUM_TRAIN_EPOCHS)
    parser.add_argument("--train-batch-size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=EVAL_BATCH_SIZE)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=GRADIENT_ACCUMULATION_STEPS,
    )
    parser.add_argument("--max-token-length", type=int, default=MAX_TOKEN_LENGTH)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        default=True,
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Verify inputs, CUDA, and output paths without downloading or training.",
    )
    args = parser.parse_args()

    if min(
        args.epochs,
        args.train_batch_size,
        args.eval_batch_size,
        args.gradient_accumulation_steps,
        args.max_token_length,
    ) < 1:
        raise ValueError("Epoch, batch, accumulation, and token-length values must be positive.")
    if args.dataloader_num_workers < 0:
        raise ValueError("dataloader-num-workers cannot be negative.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this configured DeBERTa v3 run.")
    for path in (MODEL_DIR, REPORT_PATH, CONFUSION_PATH):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment artifact: {path}")

    set_seed(RANDOM_STATE)
    audit, input_hashes, train, validation, labels = verify_inputs()
    metadata = run_metadata(input_hashes, labels, args)
    prepare_checkpoint_directory(metadata, create=not args.preflight_only)
    if args.preflight_only:
        print(f"Train rows: {len(train):,} | Validation rows: {len(validation):,}")
        print(f"Classes: {len(labels)} | CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"Pinned model: {MODEL_ID}@{MODEL_REVISION}")
        updates_per_epoch = math.ceil(
            len(train) / (args.train_batch_size * args.gradient_accumulation_steps)
        )
        print(
            f"Configuration: train batch={args.train_batch_size}, "
            f"eval batch={args.eval_batch_size}, accumulation="
            f"{args.gradient_accumulation_steps}, max length={args.max_token_length}, "
            f"epochs={args.epochs}, gradient checkpointing={args.gradient_checkpointing}"
        )
        print(
            f"Expected optimizer updates: approximately {updates_per_epoch * args.epochs:,}"
        )
        print("Preflight completed; no model was downloaded or trained.", flush=True)
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(CACHE_DIR),
        use_fast=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(CACHE_DIR),
        use_safetensors=False,
        num_labels=len(labels),
        id2label={index: label for index, label in enumerate(labels)},
        label2id={label: index for index, label in enumerate(labels)},
        problem_type="single_label_classification",
    )
    # The pinned checkpoint stores FP16 weights; AMP needs FP32 master parameters.
    model.float()

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train[LABEL_COLUMN].to_numpy())
    y_validation = label_encoder.transform(validation[LABEL_COLUMN].to_numpy())
    labels = [str(label) for label in label_encoder.classes_]
    train_dataset = ComplaintDataset(train[TEXT_COLUMN], y_train)
    validation_dataset = ComplaintDataset(validation[TEXT_COLUMN], y_validation)
    collator = TextBatchCollator(tokenizer, max_length=args.max_token_length)
    class_indices = np.arange(len(labels))

    # Compute samples per class for Class-Balanced Focal Loss
    samples_per_class = [
        int(train[LABEL_COLUMN].value_counts().get(label, 0)) for label in labels
    ]

    updates_per_epoch = math.ceil(
        len(train_dataset) / (args.train_batch_size * args.gradient_accumulation_steps)
    )
    warmup_steps = math.ceil(updates_per_epoch * args.epochs * WARMUP_RATIO)

    def compute_metrics(eval_prediction):
        logits = eval_prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        logits = np.asarray(logits)
        values, _ = metrics_from_predictions(
            eval_prediction.label_ids,
            logits.argmax(axis=1),
            class_indices,
            rankings=logits,
        )
        return {
            key: float(values[key])
            for key in (
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
                "top_2_accuracy",
            )
        }

    training_arguments = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=args.epochs,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        fp16=True,
        fp16_full_eval=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=200,
        logging_first_step=True,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        optim="adamw_torch",
        lr_scheduler_type="cosine",  # Cosine learning rate scheduler
        max_grad_norm=MAX_GRAD_NORM,  # Gradient clipping for stability
        seed=RANDOM_STATE,
        data_seed=RANDOM_STATE,
        report_to="none",
        restore_callback_states_from_checkpoint=False,
    )
    trainer = ClassWeightedTrainer(
        samples_per_class=samples_per_class,
        gamma=FOCAL_LOSS_GAMMA,
        beta=FOCAL_LOSS_BETA,
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    resume_checkpoint = get_last_checkpoint(str(CHECKPOINT_DIR))
    print(
        f"Model: {MODEL_ID}@{MODEL_REVISION}\n"
        f"Train rows: {len(train_dataset):,} | Validation rows: {len(validation_dataset):,}\n"
        f"GPU: {torch.cuda.get_device_name(0)} | Batch: {args.train_batch_size} | "
        f"Accumulation: {args.gradient_accumulation_steps} | "
        f"Max length: {args.max_token_length} | Epochs: {args.epochs}",
        flush=True,
    )
    started = time.perf_counter()
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    training_seconds = time.perf_counter() - started

    for name, expected_hash in input_hashes.items():
        if sha256_file(SPLIT_DIR / f"{name}.csv") != expected_hash:
            raise RuntimeError(f"{name}.csv changed during DeBERTa training.")
    if sha256_file(AUDIT_PATH) != metadata["audit_report_sha256"]:
        raise RuntimeError("The independent split audit changed during DeBERTa training.")

    predictions_output = trainer.predict(validation_dataset)
    logits = np.asarray(predictions_output.predictions)
    metrics, confusion = metrics_from_predictions(
        y_validation,
        logits.argmax(axis=1),
        np.arange(len(labels)),
        rankings=logits,
    )
    metrics.update({
        "training_seconds": round(training_seconds, 2),
        "epochs_completed": float(trainer.state.epoch or 0),
        "best_validation_macro_f1": float(trainer.state.best_metric or 0),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "training_history": trainer.state.log_history,
    })

    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    (MODEL_DIR / "label_mapping.json").write_text(
        json.dumps(
            {
                "labels": labels,
                "label_to_id": {label: index for index, label in enumerate(labels)},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(confusion, index=labels, columns=labels).to_csv(
        CONFUSION_PATH,
        encoding="utf-8",
    )

    # Compute focal loss class weights for reporting
    focal_weights = compute_class_weights(samples_per_class, method='effective_num')

    # Fit per-class thresholds on validation set
    val_probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
    thresholds, threshold_strategy = select_best_threshold_strategy(
        y_validation, val_probs, labels
    )

    report = {
        "project": "FinRoute AI",
        "dataset_version": "v3",
        "experiment": "deberta_v3_base_finetuning",
        "grouping": audit["component_threshold"],
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows_loaded": 0,
        "test_rows_evaluated": 0,
        "product_categories": labels,
        "train_class_distribution": {
            str(label): int(count)
            for label, count in train[LABEL_COLUMN].value_counts().items()
        },
        "validation_class_distribution": {
            str(label): int(count)
            for label, count in validation[LABEL_COLUMN].value_counts().items()
        },
        "parameters": {
            "max_token_length": args.max_token_length,
            "epochs_requested": args.epochs,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "warmup_steps": warmup_steps,
            "updates_per_epoch": updates_per_epoch,
            "per_device_train_batch_size": args.train_batch_size,
            "per_device_eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "gradient_checkpointing": args.gradient_checkpointing,
            "dataloader_num_workers": args.dataloader_num_workers,
            "mixed_precision": "fp16",
            "class_weighting": "Class-Balanced Focal Loss (Cui et al., CVPR 2019)",
            "focal_loss_gamma": FOCAL_LOSS_GAMMA,
            "focal_loss_beta": FOCAL_LOSS_BETA,
            "max_grad_norm": MAX_GRAD_NORM,
            "lr_scheduler_type": "cosine",
            "class_weight_values_effective_num": {
                label: float(weight)
                for label, weight in zip(labels, focal_weights, strict=True)
            },
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "selection_metric": "validation_macro_f1",
            "random_state": RANDOM_STATE,
            "threshold_optimization": {
                "strategy": threshold_strategy,
                "per_class_thresholds": {
                    label: float(thresholds.thresholds[label])
                    for label in labels
                },
            },
        },
        "results": metrics,
        "input_sha256": {
            "audit_report": metadata["audit_report_sha256"],
            "train_csv": input_hashes["train"],
            "validation_csv": input_hashes["validation"],
        },
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentencepiece": __import__("sentencepiece").__version__,
            "cuda": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(0),
        },
        "artifacts": {
            "model": str(MODEL_DIR),
            "checkpoints": str(CHECKPOINT_DIR),
            "validation_confusion_matrix": str(CONFUSION_PATH),
        },
        "test_policy": "test.csv was not opened, hashed, loaded, predicted on, or evaluated.",
    }
    with REPORT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("\nDEBERTA V3 TRAINING COMPLETED", flush=True)
    print(
        f"Validation macro-F1={metrics['macro_f1']:.4f} | "
        f"macro-recall={metrics['macro_recall']:.4f} | "
        f"accuracy={metrics['accuracy']:.4f}",
        flush=True,
    )
    print(f"Model: {MODEL_DIR}", flush=True)
    print(f"Validation report: {REPORT_PATH}", flush=True)
    print("The final test set was not opened or evaluated.", flush=True)


if __name__ == "__main__":
    main()
