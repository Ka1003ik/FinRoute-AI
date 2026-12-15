from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app.py"


def _prediction(*, requires_review: bool) -> dict:
    return {
        "label": "Checking or savings account",
        "confidence": 0.72,
        "top_k": [
            {"label": "Checking or savings account", "score": 0.72},
            {"label": "Credit card", "score": 0.18},
            {"label": "Debt collection", "score": 0.10},
        ],
        "margin": 0.54,
        "margin_threshold": 0.5,
        "auto_route": not requires_review,
        "requires_review": requires_review,
        "device": "cpu",
        "elapsed_ms": 1.0,
    }


class StreamlitAppTests(unittest.TestCase):
    def _submit(self, text: str) -> AppTest:
        app = AppTest.from_file(str(APP_PATH)).run()
        app.text_area(key="complaint_text").set_value(text)
        return app.form_submit_button[0].click().run()

    def test_shared_predictor_result_displays_with_human_review_escalation(self) -> None:
        expected = _prediction(requires_review=True)
        predictor = Mock()
        predictor.predict.return_value = expected
        with patch("src.inference.predictor.get_predictor", return_value=predictor):
            app = self._submit("There is an unauthorized withdrawal.")

        self.assertFalse(app.exception)
        predictor.predict.assert_called_once_with(
            "There is an unauthorized withdrawal.", top_k=3
        )
        self.assertTrue(
            any(
                "Checking or savings account" in element.value
                for element in app.markdown
            )
        )
        self.assertEqual(app.metric[0].value, "72.0%")
        self.assertEqual(len(app.progress), 3)
        self.assertTrue(
            any(
                "Top-two score gap: 54.0%" in caption.value
                for caption in app.caption
            )
        )
        self.assertTrue(app.warning)
        self.assertTrue(
            any("decision support" in caption.value.lower() for caption in app.caption)
        )
        self.assertTrue(app.info)

    def test_displays_no_escalation_when_review_is_not_required(self) -> None:
        predictor = Mock()
        predictor.predict.return_value = _prediction(requires_review=False)
        with patch("src.inference.predictor.get_predictor", return_value=predictor):
            app = self._submit("My debit card was charged twice.")

        self.assertFalse(app.exception)
        self.assertTrue(app.success)
        self.assertFalse(app.warning)

    def test_blank_input_does_not_call_predictor(self) -> None:
        with patch("src.inference.predictor.get_predictor") as get_predictor:
            app = self._submit("   ")

        self.assertFalse(app.exception)
        get_predictor.assert_not_called()
        self.assertTrue(app.error)


if __name__ == "__main__":
    unittest.main()
