"""Tests for the reusable DistilBERT inference pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import src.inference as inference
from src.inference import predict as exported_predict
from src.inference.predictor import Predictor, get_predictor, predict


RESULT_FIELDS = {
    "label",
    "confidence",
    "top_k",
    "margin",
    "auto_route",
    "requires_review",
    "margin_threshold",
    "device",
    "elapsed_ms",
}


class _Tokenizer:
    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    def __call__(self, texts, **kwargs):
        self.seen_texts.extend(texts)
        return {
            "input_ids": torch.ones((len(texts), 2), dtype=torch.long),
            "attention_mask": torch.ones((len(texts), 2), dtype=torch.long),
        }


class _Model:
    def __call__(self, **inputs):
        logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float32)
        return SimpleNamespace(logits=logits.expand(inputs["input_ids"].shape[0], -1))


class _ArtifactModel(_Model):
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            num_labels=3,
            id2label={0: "First", 1: "Second", 2: "Third"},
        )

    def to(self, device):
        return self

    def eval(self):
        return self


class PredictorTests(unittest.TestCase):
    def _loaded_predictor(self, **kwargs) -> tuple[Predictor, _Tokenizer]:
        tokenizer = _Tokenizer()
        predictor = Predictor(
            model_dir="models/transformer/distilbert_product_classifier_v3",
            calibration_report_path="outputs/experiments/v3/distilbert_calibrated/calibrated_report.json",
            device="cpu",
            **kwargs,
        )
        predictor._tokenizer = tokenizer
        predictor._model = _Model()
        predictor._labels = ["First", "Second", "Third"]
        predictor._offsets = torch.tensor([0.0, 1.5, 0.0])
        predictor.margin_threshold = 0.2
        return predictor, tokenizer

    def test_module_level_predict_uses_shared_predictor(self) -> None:
        expected = {"label": "Checking"}
        with patch("src.inference.predictor.get_predictor") as get_shared:
            get_shared.return_value.predict.return_value = expected

            result = predict("A complaint narrative.", top_k=2)

        self.assertIs(exported_predict, predict)
        self.assertIs(result, expected)
        get_shared.assert_called_once_with()
        get_shared.return_value.predict.assert_called_once_with(
            "A complaint narrative.", top_k=2
        )

    def test_cleaning_calibration_top_k_and_routing(self) -> None:
        predictor, tokenizer = self._loaded_predictor()

        result = predictor.predict("  I owe XX MONEY &amp; fees!  ", top_k=1)

        self.assertEqual(tokenizer.seen_texts, ["i owe money & fees!"])
        self.assertEqual(result["label"], "Second")
        self.assertEqual(len(result["top_k"]), 1)
        self.assertTrue(result["auto_route"])
        self.assertGreaterEqual(result["confidence"], result["top_k"][0]["score"])
        self.assertGreaterEqual(result["elapsed_ms"], 0)
        self.assertEqual(result["device"], "cpu")

    def test_batch_validation_happens_before_inference(self) -> None:
        predictor, tokenizer = self._loaded_predictor()

        with self.assertRaises(ValueError):
            predictor.predict_batch(["valid", "  "])
        with self.assertRaises(TypeError):
            predictor.predict_batch(["valid", 3])
        with self.assertRaises(ValueError):
            predictor.predict_batch(["valid"], top_k=4)
        self.assertEqual(tokenizer.seen_texts, [])

    def test_public_predict_wrapper_and_batch_preserve_result_contract(self) -> None:
        predictor, _ = self._loaded_predictor()

        with patch(
            "src.inference.predictor.get_predictor", return_value=predictor
        ) as get_shared_predictor:
            result = inference.predict("A payment was not credited.", top_k=2)

        get_shared_predictor.assert_called_once_with()
        self.assertEqual(set(result), RESULT_FIELDS)
        self.assertIsInstance(result["label"], str)
        self.assertIsInstance(result["confidence"], float)
        self.assertIsInstance(result["margin"], float)
        self.assertIsInstance(result["auto_route"], bool)
        self.assertIsInstance(result["requires_review"], bool)
        self.assertIsInstance(result["margin_threshold"], float)
        self.assertIsInstance(result["device"], str)
        self.assertIsInstance(result["elapsed_ms"], float)
        self.assertEqual(
            set(result["top_k"][0]),
            {"label", "score"},
        )

        batch = predictor.predict_batch(
            ["First complaint.", "Second complaint."], top_k=2
        )
        self.assertEqual(len(batch), 2)
        self.assertTrue(all(set(item) == RESULT_FIELDS for item in batch))
        self.assertEqual(batch[0]["elapsed_ms"], batch[1]["elapsed_ms"])

    def test_singleton_cache_is_safe_for_concurrent_callers(self) -> None:
        with patch.object(Predictor, "_instances", {}):
            with ThreadPoolExecutor(max_workers=8) as pool:
                instances = list(
                    pool.map(
                        lambda _: get_predictor(
                            model_dir="models/transformer/distilbert_product_classifier_v3",
                            calibration_report_path=None,
                        ),
                        range(16),
                    )
                )
        self.assertTrue(all(item is instances[0] for item in instances))

    def test_get_predictor_uses_environment_paths_and_cache_key(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_dir = root / "configured-model"
            report_path = root / "configured-report.json"
            alternate_model_dir = root / "alternate-model"
            alternate_report_path = root / "alternate-report.json"
            with patch.object(Predictor, "_instances", {}), patch.dict(
                os.environ,
                {
                    "FINROUTE_MODEL_DIR": str(model_dir),
                    "FINROUTE_CALIBRATION_REPORT": str(report_path),
                },
            ):
                configured = get_predictor()

                self.assertEqual(configured.model_dir, model_dir.resolve())
                self.assertEqual(configured.calibration_report_path, report_path.resolve())
                self.assertIs(get_predictor(), configured)
                self.assertIs(
                    get_predictor(
                        model_dir=model_dir,
                        calibration_report_path=report_path,
                    ),
                    configured,
                )

                model_override = get_predictor(
                    model_dir=alternate_model_dir,
                    calibration_report_path=report_path,
                )
                report_override = get_predictor(
                    model_dir=model_dir,
                    calibration_report_path=alternate_report_path,
                )
                self.assertIsNot(model_override, configured)
                self.assertIsNot(report_override, configured)
                self.assertEqual(model_override.model_dir, alternate_model_dir.resolve())
                self.assertEqual(
                    report_override.calibration_report_path,
                    alternate_report_path.resolve(),
                )

    def test_model_dir_environment_variable_takes_precedence(self) -> None:
        with TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "bundle"
            legacy_model_dir = Path(temp_dir) / "legacy"
            with patch.object(Predictor, "_instances", {}), patch.dict(
                os.environ,
                {
                    "MODEL_DIR": str(model_dir),
                    "FINROUTE_MODEL_DIR": str(legacy_model_dir),
                    "FINROUTE_CALIBRATION_REPORT": "",
                },
            ):
                predictor = get_predictor()

        self.assertEqual(predictor.model_dir, model_dir.resolve())
        self.assertIsNone(predictor.calibration_report_path)

    def test_get_predictor_explicit_paths_override_environment(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            configured_model_dir = root / "configured-model"
            configured_report_path = root / "configured-report.json"
            explicit_model_dir = root / "explicit-model"
            explicit_report_path = root / "explicit-report.json"
            with patch.object(Predictor, "_instances", {}), patch.dict(
                os.environ,
                {
                    "FINROUTE_MODEL_DIR": str(configured_model_dir),
                    "FINROUTE_CALIBRATION_REPORT": str(configured_report_path),
                },
            ):
                predictor = get_predictor(
                    model_dir=explicit_model_dir,
                    calibration_report_path=explicit_report_path,
                )

        self.assertEqual(predictor.model_dir, explicit_model_dir.resolve())
        self.assertEqual(
            predictor.calibration_report_path,
            explicit_report_path.resolve(),
        )

    def test_predictor_loads_artifacts_with_mocked_transformer_model(self) -> None:
        with TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_bytes(b"mock artifact")
            (model_dir / "label_mapping.json").write_text(
                json.dumps(
                    {
                        "labels": ["First", "Second", "Third"],
                        "label_to_id": {"First": 0, "Second": 1, "Third": 2},
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "calibrated_report.json").write_text(
                json.dumps(
                    {
                        "project": "FinRoute AI",
                        "dataset_version": "v3",
                        "offsets_applied": True,
                        "logit_offsets": {"First": 0.0, "Second": 1.5, "Third": 0.0},
                        "validation_routing_selection": {"selected_threshold": 0.2},
                    }
                ),
                encoding="utf-8",
            )
            tokenizer = _Tokenizer()
            model = _ArtifactModel()
            with patch(
                "src.inference.predictor.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ) as load_tokenizer, patch(
                "src.inference.predictor.AutoModelForSequenceClassification.from_pretrained",
                return_value=model,
            ) as load_model:
                predictor = Predictor(
                    model_dir=model_dir,
                    device="cpu",
                )

                result = predictor.predict("A payment was not credited.")

        load_tokenizer.assert_called_once()
        load_model.assert_called_once()
        self.assertEqual(tokenizer.seen_texts, ["a payment was not credited."])
        self.assertEqual(result["label"], "Second")
        self.assertTrue(result["auto_route"])


if __name__ == "__main__":
    unittest.main()
