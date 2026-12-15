"""Train a transformer classifier and save its calibrated inference bundle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.evaluation.calibration import calibrate_with_oof_guardrail, select_margin_threshold
from src.features.bert_tokenizer import MAX_TOKEN_LENGTH, TextBatchCollator
from src.preprocessing.clean_text import clean_narrative


TEXT_COLUMNS = ("Consumer complaint narrative", "text")
LABEL_COLUMNS = ("Product", "label")
RANDOM_STATE = 42


class ComplaintDataset(Dataset):
    """Keep raw text on CPU and tokenize dynamically in the batch collator."""

    def __init__(self, texts: list[str], labels: np.ndarray) -> None:
        self.texts = texts
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"text": self.texts[index], "labels": int(self.labels[index])}


class ClassWeightedTrainer(Trainer):
    """Use balanced cross-entropy weights derived only from the training partition."""

    def __init__(self, class_weights: torch.Tensor, *args: Any, **kwargs: Any) -> None:
        self.class_weights = class_weights
        super().__init__(*args, **kwargs)

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = nn.functional.cross_entropy(
            outputs.logits.float(),
            labels,
            weight=self.class_weights.to(outputs.logits.device),
        )
        return (loss, outputs) if return_outputs else loss


def _column_name(columns: list[str], candidates: tuple[str, ...], kind: str) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(
        f"Input CSV must contain a {kind} column named one of: {', '.join(candidates)}."
    )


def _load_data(data_path: Path) -> tuple[list[str], list[str]]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {data_path}")
    frame = pd.read_csv(
        data_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    text_column = _column_name(list(frame.columns), TEXT_COLUMNS, "text")
    label_column = _column_name(list(frame.columns), LABEL_COLUMNS, "label")
    frame = frame[[text_column, label_column]]
    frame[text_column] = frame[text_column].map(clean_narrative)
    frame = frame[(frame[text_column] != "") & (frame[label_column] != "")]
    if frame.empty:
        raise ValueError("Training CSV contains no non-empty text and label rows.")

    labels = frame[label_column].tolist()
    counts = pd.Series(labels).value_counts()
    if len(counts) < 2 or int(counts.min()) < 2:
        raise ValueError("Each label must have at least two rows for stratified train/validation splitting.")
    return frame[text_column].tolist(), labels


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a transformer model and save a calibrated inference bundle."
    )
    parser.add_argument("--data_path", "--data-path", required=True, type=Path)
    parser.add_argument("--output_dir", "--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch_size", "--batch-size", type=int, default=4)
    parser.add_argument(
        "--model_name",
        "--model-name",
        default="distilbert/distilbert-base-uncased",
        help="Hugging Face model ID or local pretrained model directory.",
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.epochs <= 0 or not math.isfinite(args.epochs):
        raise ValueError("--epochs must be a positive finite number.")
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("--batch_size and --gradient_accumulation_steps must be positive.")

    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty; refusing to overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    texts, label_text = _load_data(args.data_path.expanduser())
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(label_text)
    labels = [str(label) for label in encoder.classes_]
    indices = np.arange(len(texts))
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=encoded_labels,
    )
    y_train = encoded_labels[train_indices]
    y_validation = encoded_labels[validation_indices]
    validation_counts = np.bincount(y_validation, minlength=len(labels))
    n_splits = min(5, int(validation_counts.min()))
    if n_splits < 2:
        raise ValueError(
            "The stratified validation partition needs at least two examples per label "
            "for cross-validated calibration."
        )

    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    id2label = {index: label for index, label in enumerate(labels)}
    label2id = {label: index for index, label in id2label.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        problem_type="single_label_classification",
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    train_dataset = ComplaintDataset(
        [texts[index] for index in train_indices],
        y_train,
    )
    validation_dataset = ComplaintDataset(
        [texts[index] for index in validation_indices],
        y_validation,
    )
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(labels)),
        y=y_train,
    )

    with tempfile.TemporaryDirectory(prefix="finroute-training-") as training_dir:
        training_args = TrainingArguments(
            output_dir=training_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            fp16=use_fp16,
            gradient_checkpointing=True,
            eval_strategy="no",
            save_strategy="no",
            logging_strategy="steps",
            logging_steps=100,
            dataloader_num_workers=0,
            dataloader_pin_memory=device.type == "cuda",
            remove_unused_columns=False,
            report_to="none",
            seed=RANDOM_STATE,
            data_seed=RANDOM_STATE,
        )
        trainer = ClassWeightedTrainer(
            class_weights=torch.tensor(class_weights, dtype=torch.float32),
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=TextBatchCollator(tokenizer, max_length=MAX_TOKEN_LENGTH),
            processing_class=tokenizer,
        )
        print(
            f"Training {args.model_name} on {device}; fp16={use_fp16}; "
            f"train_batch={args.batch_size}; "
            f"gradient_accumulation={args.gradient_accumulation_steps}.",
            flush=True,
        )
        trainer.train()
        prediction_output = trainer.predict(validation_dataset)
        validation_logits = np.asarray(prediction_output.predictions, dtype=np.float64)

    calibration = calibrate_with_oof_guardrail(
        validation_logits,
        y_validation,
        n_splits=n_splits,
    )
    routing_selection = select_margin_threshold(
        calibration["routing_val_logits"],
        y_validation,
    )
    offsets_by_label = {
        label: float(offset)
        for label, offset in zip(labels, calibration["offsets"], strict=True)
    }

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "label_mapping.json").write_text(
        json.dumps(
            {"labels": labels, "label_to_id": label2id},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    calibration_report = {
        "project": "FinRoute AI",
        "dataset_version": "training_cli",
        "method": "cross_validated_logit_offset_calibration_and_top2_routing",
        "model_name": args.model_name,
        "offsets_applied": bool(calibration["offsets_applied"]),
        "logit_offsets": offsets_by_label,
        "raw_validation_macro_f1": float(calibration["raw_val_macro_f1"]),
        "oof_validation_macro_f1": float(calibration["oof_val_macro_f1"]),
        "validation_routing_selection": routing_selection,
        "validation_rows": len(validation_indices),
        "calibration_folds": n_splits,
    }
    (output_dir / "calibrated_report.json").write_text(
        json.dumps(calibration_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved model, tokenizer, label mapping, and calibration to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
