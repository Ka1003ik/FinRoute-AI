"""Focused tests for API readiness, validation, and shared-predictor responses."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from fastapi.testclient import TestClient

from api.main import READINESS_TEXT, create_app, get_api_predictor

TEST_API_KEY = "test-api-key"


def _client(predictor=None) -> TestClient:
    return TestClient(
        create_app(predictor, api_key=TEST_API_KEY),
        headers={"X-API-Key": TEST_API_KEY},
    )


class FakePredictor:
    def __init__(self, *, requires_review: bool = False) -> None:
        self.labels = [f"Label {index}" for index in range(11)]
        self.labels[0] = "Checking"
        self.labels[1] = "Card"
        self.labels[2] = "Debt"
        self.calls: list[tuple[str, int]] = []
        self.batch_calls: list[tuple[list[str], int]] = []
        self.requires_review = requires_review
        self.fail_on_text: str | None = None

    def predict(self, text: str, top_k: int = 3) -> dict:
        self.calls.append((text, top_k))
        if text == self.fail_on_text:
            raise ValueError("The test prediction was rejected.")
        if top_k > len(self.labels):
            raise ValueError(f"top_k cannot exceed the number of labels ({len(self.labels)}).")
        ranked = [
            {"label": "Checking", "score": 0.7},
            {"label": "Card", "score": 0.2},
            {"label": "Debt", "score": 0.1},
            *[
                {"label": label, "score": 0.0}
                for label in self.labels[3:]
            ],
        ][:top_k]
        return {
            "label": ranked[0]["label"],
            "confidence": ranked[0]["score"],
            "top_k": ranked,
            "margin": 0.5,
            "margin_threshold": 0.3,
            "auto_route": not self.requires_review,
            "requires_review": self.requires_review,
            "device": "cpu",
            "elapsed_ms": 1.0,
        }

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[dict]:
        self.batch_calls.append((texts, top_k))
        return [self.predict(text, top_k=top_k) for text in texts]


class FailingStartupPredictor(FakePredictor):
    def predict(self, text: str, top_k: int = 3) -> dict:
        raise RuntimeError("The saved model could not be loaded.")


class ContractOnlyPredictor:
    def __init__(self) -> None:
        self.delegate = FakePredictor()

    @property
    def labels(self) -> list[str]:
        return self.delegate.labels

    @property
    def calls(self) -> list[tuple[str, int]]:
        return self.delegate.calls

    def predict(self, text: str, top_k: int = 3) -> dict:
        return self.delegate.predict(text, top_k=top_k)


class PredictionApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.predictor = FakePredictor()
        self.client = _client(self.predictor)

    def test_health_and_single_prediction_use_shared_contract(self) -> None:
        with self.client:
            health = self.client.get("/health")
            response = self.client.post(
                "/predict",
                json={"text": "My account has an unauthorized withdrawal.", "top_k": 2},
            )

        self.assertEqual(health.status_code, 200)
        self.assertEqual(
            health.json(),
            {"status": "ok", "model": "distilbert-v3", "labels": 11},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.predictor.calls,
            [
                (READINESS_TEXT, 1),
                ("My account has an unauthorized withdrawal.", 2),
            ],
        )
        prediction = response.json()["predictions"][0]
        self.assertEqual(prediction["label"], "Checking")
        self.assertEqual(len(prediction["top_k_predictions"]), 2)
        self.assertFalse(prediction["escalated"])
        self.assertEqual(prediction["routing_decision"], "auto_route")

    def test_batch_uses_shared_batch_method_and_maps_escalation(self) -> None:
        predictor = FakePredictor(requires_review=True)
        with _client(predictor) as client:
            predictor.calls.clear()
            response = client.post(
                "/predict",
                json={"texts": ["Narrative one.", "Narrative two."]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            predictor.batch_calls,
            [(["Narrative one.", "Narrative two."], 3)],
        )
        self.assertEqual(
            predictor.calls,
            [("Narrative one.", 3), ("Narrative two.", 3)],
        )
        results = response.json()["predictions"]
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result["escalated"] for result in results))
        self.assertTrue(all(result["ambiguous"] for result in results))
        self.assertTrue(
            all(result["routing_decision"] == "human_review" for result in results)
        )

    def test_single_text_contract_supports_batches_without_batch_method(self) -> None:
        predictor = ContractOnlyPredictor()
        with _client(predictor) as client:
            predictor.calls.clear()
            response = client.post(
                "/predict",
                json={"texts": ["Narrative one.", "Narrative two."]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            predictor.calls,
            [("Narrative one.", 3), ("Narrative two.", 3)],
        )

    def test_rejects_invalid_payloads_and_model_specific_top_k(self) -> None:
        with self.client:
            self.predictor.calls.clear()
            missing = self.client.post("/predict", json={})
            both = self.client.post(
                "/predict",
                json={"text": "one narrative", "texts": ["another narrative"]},
            )
            blank = self.client.post("/predict", json={"text": "  "})
            oversized = self.client.post("/predict", json={"texts": ["valid"] * 33})
            excessive_top_k = self.client.post(
                "/predict", json={"text": "valid narrative", "top_k": 12}
            )
            extra_field = self.client.post(
                "/predict", json={"text": "valid narrative", "unknown": True}
            )

        for response in (
            missing,
            both,
            blank,
            oversized,
            excessive_top_k,
            extra_field,
        ):
            self.assertEqual(response.status_code, 422)
        self.assertIn("11", excessive_top_k.json()["detail"])
        self.assertEqual(self.predictor.calls, [])

    def test_predictor_validation_error_becomes_unprocessable_entity(self) -> None:
        self.predictor.fail_on_text = "invalid for predictor"
        with self.client:
            response = self.client.post(
                "/predict", json={"text": "invalid for predictor"}
            )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "The test prediction was rejected.")

    def test_api_rejects_missing_or_incorrect_credentials(self) -> None:
        client = TestClient(create_app(self.predictor, api_key=TEST_API_KEY))
        with client:
            missing = client.post("/predict", json={"text": "valid narrative"})
            incorrect = client.post(
                "/v1/complaints/classify",
                headers={"X-API-Key": "wrong-key"},
                json={
                    "complaints": [
                        {"complaint_id": "case-1", "text": "valid narrative"}
                    ]
                },
            )

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(incorrect.status_code, 401)

    def test_bank_endpoint_returns_id_linked_review_suggestions(self) -> None:
        with patch(
            "api.main.get_suggested_actions",
            return_value=("Review the complaint under approved bank policy.",),
        ):
            with self.client:
                response = self.client.post(
                    "/v1/complaints/classify",
                    json={
                        "complaints": [
                            {"complaint_id": " case-1 ", "text": "A complaint narrative."},
                            {"complaint_id": "case-2", "text": "Another complaint."},
                        ],
                        "top_k": 2,
                    },
                )

        self.assertEqual(response.status_code, 200, response.text)
        predictions = response.json()["predictions"]
        self.assertEqual(
            [item["complaint_id"] for item in predictions],
            ["case-1", "case-2"],
        )
        self.assertEqual(predictions[0]["recommended_queue"], "Checking")
        self.assertFalse(predictions[0]["requires_human_review"])
        self.assertEqual(
            predictions[0]["suggested_actions"],
            ["Review the complaint under approved bank policy."],
        )
        self.assertNotIn("text", predictions[0])

    def test_bank_endpoint_rejects_duplicate_ids_and_oversized_batches(self) -> None:
        with self.client:
            duplicate_ids = self.client.post(
                "/v1/complaints/classify",
                json={
                    "complaints": [
                        {"complaint_id": "same", "text": "First complaint."},
                        {"complaint_id": "same", "text": "Second complaint."},
                    ]
                },
            )
            oversized = self.client.post(
                "/v1/complaints/classify",
                json={
                    "complaints": [
                        {"complaint_id": f"case-{index}", "text": "Valid complaint."}
                        for index in range(33)
                    ]
                },
            )

        self.assertEqual(duplicate_ids.status_code, 422)
        self.assertIn("unique", duplicate_ids.json()["detail"][0]["msg"])
        self.assertEqual(oversized.status_code, 422)

    def test_default_app_uses_exported_module_level_predict(self) -> None:
        predictor = FakePredictor()
        with patch("api.main.get_api_predictor", return_value=predictor), patch(
            "src.inference.predict",
            side_effect=lambda text, top_k=3: predictor.predict(text, top_k=top_k),
        ) as shared_predict:
            with _client() as client:
                shared_predict.reset_mock()
                response = client.post(
                    "/predict", json={"text": "A complaint narrative."}
                )

        self.assertEqual(response.status_code, 200)
        shared_predict.assert_called_once_with("A complaint narrative.", top_k=3)

    def test_environment_config_uses_one_shared_predictor_for_health_and_prediction(
        self,
    ) -> None:
        from src.inference import get_predictor
        from src.inference.predictor import Predictor

        with TemporaryDirectory() as temporary_directory:
            model_dir = Path(temporary_directory) / "custom-distilbert"
            model_dir.mkdir()
            labels = [f"Label {index}" for index in range(11)]
            (model_dir / "label_mapping.json").write_text(
                json.dumps({"labels": labels}),
                encoding="utf-8",
            )
            calibration_report = Path(temporary_directory) / "custom-calibration.json"

            with patch.dict(
                os.environ,
                {
                    "FINROUTE_MODEL_DIR": str(model_dir),
                    "FINROUTE_CALIBRATION_REPORT": str(calibration_report),
                },
            ), patch.object(Predictor, "_instances", {}):
                predictor = get_api_predictor()
                self.assertEqual(predictor.model_dir, model_dir.resolve())
                self.assertEqual(
                    predictor.calibration_report_path,
                    calibration_report.resolve(),
                )
                self.assertIs(predictor, get_predictor())

                def predict_without_loading(text: str, top_k: int = 3) -> dict:
                    ranked = [
                        {"label": label, "score": 1.0 / top_k}
                        for label in labels[:top_k]
                    ]
                    return {
                        "label": ranked[0]["label"],
                        "confidence": ranked[0]["score"],
                        "top_k": ranked,
                        "margin": 0.5,
                        "auto_route": True,
                        "requires_review": False,
                        "margin_threshold": 0.3,
                        "device": "cpu",
                        "elapsed_ms": 1.0,
                    }

                with patch.object(
                    predictor, "predict", side_effect=predict_without_loading
                ) as shared_prediction:
                    with _client() as client:
                        health = client.get("/health")
                        response = client.post(
                            "/predict", json={"text": "A complaint narrative."}
                        )

                self.assertEqual(
                    health.json(),
                    {"status": "ok", "model": "custom-distilbert", "labels": 11},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    shared_prediction.call_args_list,
                    [
                        call(READINESS_TEXT, top_k=1),
                        call("A complaint narrative.", top_k=3),
                    ],
                )

    def test_health_and_predict_are_unavailable_before_lifespan_readiness(self) -> None:
        client = _client(self.predictor)

        self.assertEqual(client.get("/health").status_code, 503)
        response = client.post("/predict", json={"text": "valid narrative"})
        self.assertEqual(response.status_code, 503)

    def test_startup_fails_if_readiness_inference_fails(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "saved model"):
            with _client(FailingStartupPredictor()):
                pass

    @unittest.skipUnless(
        os.environ.get("FINROUTE_RUN_MODEL_INTEGRATION_TESTS") == "1",
        "set FINROUTE_RUN_MODEL_INTEGRATION_TESTS=1 to load the local saved model",
    )
    def test_saved_model_api_integration(self) -> None:
        with _client() as client:
            health = client.get("/health")
            response = client.post(
                "/predict",
                json={
                    "text": "I noticed an unauthorized withdrawal from my checking account.",
                    "top_k": 3,
                },
            )

        self.assertEqual(health.status_code, 200, health.text)
        self.assertGreater(health.json()["labels"], 0)
        self.assertEqual(response.status_code, 200, response.text)
        prediction = response.json()["predictions"][0]
        self.assertEqual(len(prediction["top_k_predictions"]), 3)
        self.assertIn(prediction["routing_decision"], {"auto_route", "human_review"})


if __name__ == "__main__":
    unittest.main()
