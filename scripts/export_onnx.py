"""Export DistilBERT model to ONNX format for production deployment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def export_to_onnx(
    model_dir: Path,
    output_path: Path,
    max_seq_length: int = 256,
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> None:
    """Export DistilBERT model to ONNX format."""
    print(f"Loading model from {model_dir}...")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True
    )
    model.eval()

    # Create dummy inputs
    dummy_input = tokenizer(
        ["This is a sample complaint text for ONNX export."],
        return_tensors="pt",
        padding="max_length",
        max_length=max_seq_length,
        truncation=True,
    )

    # Dynamic axes for batch size
    dynamic_axes = {}
    if dynamic_batch:
        dynamic_axes = {
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        }

    print(f"Exporting to ONNX: {output_path}")
    print(f"Max sequence length: {max_seq_length}")
    print(f"Opset version: {opset_version}")
    print(f"Dynamic batch: {dynamic_batch}")

    torch.onnx.export(
        model,
        (dummy_input["input_ids"], dummy_input["attention_mask"]),
        str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        export_params=True,
        verbose=False,
    )

    # Verify the exported model
    import onnx
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model verified successfully!")

    # Print model info
    print(f"\nModel inputs:")
    for inp in onnx_model.graph.input:
        shape = [dim.dim_value if dim.dim_value > 0 else "dynamic" for dim in inp.type.tensor_type.shape.dim]
        print(f"  {inp.name}: {shape} ({inp.type.tensor_type.elem_type})")

    print(f"\nModel outputs:")
    for out in onnx_model.graph.output:
        shape = [dim.dim_value if dim.dim_value > 0 else "dynamic" for dim in out.type.tensor_type.shape.dim]
        print(f"  {out.name}: {shape} ({out.type.tensor_type.elem_type})")


def export_classical_to_onnx(
    model_path: Path,
    output_path: Path,
    max_features: int = 300000,
) -> None:
    """Export classical TF-IDF + classifier pipeline to ONNX."""
    import joblib
    import numpy as np
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    print(f"Loading classical model from {model_path}...")
    bundle = joblib.load(model_path)
    vectorizer = bundle["vectorizer"]
    classifier = bundle["classifier"]

    # Create a pipeline-like object for skl2onnx
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier),
    ])

    # Define input type (sparse matrix from TF-IDF)
    initial_type = [("float_input", FloatTensorType([None, max_features]))]

    print(f"Converting to ONNX...")
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_type,
        target_opset=17,
    )

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    print(f"✓ Classical model exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export FinRoute AI models to ONNX")
    parser.add_argument(
        "--model-type",
        choices=["distilbert", "classical", "both"],
        default="both",
        help="Which model to export",
    )
    parser.add_argument(
        "--distilbert-path",
        type=Path,
        default=ROOT / "models" / "transformer" / "distilbert_product_classifier_v3",
        help="Path to DistilBERT model directory",
    )
    parser.add_argument(
        "--classical-path",
        type=Path,
        default=ROOT / "outputs" / "experiments" / "v3" / "classical" / "model" / "classical_best.joblib",
        help="Path to classical model joblib",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "models" / "onnx",
        help="Output directory for ONNX models",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=256,
        help="Maximum sequence length for DistilBERT",
    )
    parser.add_argument(
        "--opset-version",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--no-dynamic-batch",
        action="store_true",
        help="Disable dynamic batch size",
    )

    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.model_type in ("distilbert", "both"):
        if not args.distilbert_path.exists():
            print(f"Error: DistilBERT model not found at {args.distilbert_path}", file=sys.stderr)
            sys.exit(1)
        export_to_onnx(
            model_dir=args.distilbert_path,
            output_path=args.output_dir / "distilbert_product_classifier_v3.onnx",
            max_seq_length=args.max_seq_length,
            opset_version=args.opset_version,
            dynamic_batch=not args.no_dynamic_batch,
        )

    if args.model_type in ("classical", "both"):
        if not args.classical_path.exists():
            print(f"Error: Classical model not found at {args.classical_path}", file=sys.stderr)
            sys.exit(1)
        try:
            export_classical_to_onnx(
                model_path=args.classical_path,
                output_path=args.output_dir / "classical_tfidf_classifier_v3.onnx",
            )
        except ImportError:
            print("Warning: skl2onnx not installed. Skipping classical model export.")
            print("Install with: pip install skl2onnx onnxruntime")


if __name__ == "__main__":
    main()