"""Unit tests for post-hoc logit calibration and top-2 ambiguity routing."""

from __future__ import annotations

import unittest
import numpy as np

from src.evaluation.calibration import (
    calibrate_with_oof_guardrail,
    cross_validated_offset_predictions,
    fit_logit_offsets,
    probabilities_to_logits,
    select_margin_threshold,
    softmax,
    summarize_ambiguity_routing,
)


class CalibrationTests(unittest.TestCase):
    def test_softmax_and_probability_roundtrip(self) -> None:
        logits = np.array([[2.0, 0.5, -1.0], [0.0, 0.0, 0.0]])
        probs = softmax(logits)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        reconstructed = probabilities_to_logits(probs)
        self.assertTrue(np.allclose(softmax(reconstructed), probs, atol=1e-6))

    def test_fit_logit_offsets_recovers_rare_class_bias(self) -> None:
        rng = np.random.default_rng(42)
        # Majority class 0 (300 rows) systematically has +1.5 logit bias over class 1 (30 rows).
        y_true = np.array([0] * 300 + [1] * 30 + [2] * 100)
        logits = np.zeros((len(y_true), 3), dtype=np.float64)
        logits[y_true == 0] = [2.5, 0.0, 0.0]
        logits[y_true == 1] = [1.6, 0.6, 0.0]  # True class 1 loses to class 0 without offset!
        logits[y_true == 2] = [0.0, 0.0, 2.0]
        logits += rng.normal(0.0, 0.15, size=logits.shape)

        raw_preds = logits.argmax(axis=1)
        raw_class1_recall = float((raw_preds[y_true == 1] == 1).mean())
        self.assertLess(raw_class1_recall, 0.1)

        offsets = fit_logit_offsets(logits, y_true)
        self.assertAlmostEqual(float(np.mean(offsets)), 0.0, places=6)

        cal_preds = (logits + offsets[None, :]).argmax(axis=1)
        cal_class1_recall = float((cal_preds[y_true == 1] == 1).mean())
        self.assertGreater(cal_class1_recall, 0.9)

    def test_cross_validated_offsets_and_ambiguity_routing(self) -> None:
        rng = np.random.default_rng(7)
        y_true = np.array([0] * 120 + [1] * 40 + [2] * 40)
        logits = np.zeros((len(y_true), 3), dtype=np.float64)
        logits[y_true == 0] = [3.0, 0.0, 0.0]
        logits[y_true == 1] = [1.4, 0.4, 0.0]
        logits[y_true == 2] = [0.0, 0.0, 2.5]
        # Add an ambiguous cluster sitting near the post-calibration boundary.
        logits[:16] = [1.55, 0.55, -2.0]
        logits += rng.normal(0.0, 0.1, size=logits.shape)

        oof_logits, fold_offsets = cross_validated_offset_predictions(logits, y_true, n_splits=4)
        self.assertEqual(len(fold_offsets), 4)
        self.assertEqual(oof_logits.shape, logits.shape)

        routing = summarize_ambiguity_routing(oof_logits, y_true, margin_threshold=0.45)
        self.assertGreater(routing["escalated_count"], 0)
        self.assertGreater(routing["auto_routed_accuracy"], 0.9)
        self.assertGreaterEqual(routing["overall_top2_coverage"], routing["auto_routed_accuracy"])

        selection = select_margin_threshold(oof_logits, y_true, target_auto_accuracy=0.90)
        self.assertIn(selection["selected_threshold"], [item["margin_threshold"] for item in selection["sweep"]])

    def test_oof_guardrail_skips_offsets_when_already_optimal(self) -> None:
        rng = np.random.default_rng(11)
        y_true = np.array([0] * 100 + [1] * 50 + [2] * 50)
        logits = np.zeros((len(y_true), 3), dtype=np.float64)
        logits[y_true == 0] = [4.0, 0.0, 0.0]
        logits[y_true == 1] = [0.0, 4.0, 0.0]
        logits[y_true == 2] = [0.0, 0.0, 4.0]
        logits += rng.normal(0.0, 0.1, size=logits.shape)

        result = calibrate_with_oof_guardrail(logits, y_true, n_splits=5)
        self.assertFalse(result["offsets_applied"])
        self.assertTrue(np.allclose(result["offsets"], 0.0))

    def test_routing_threshold_boundaries_control_review_escalation(self) -> None:
        logits = np.array([[2.0, 1.0, 0.0], [1.0, 0.9, -1.0]])
        targets = np.array([0, 0])

        no_escalation = summarize_ambiguity_routing(
            logits, targets, margin_threshold=0.0
        )
        all_escalated = summarize_ambiguity_routing(
            logits, targets, margin_threshold=1.0
        )

        self.assertEqual(no_escalation["auto_routed_count"], 2)
        self.assertEqual(no_escalation["escalated_count"], 0)
        self.assertEqual(all_escalated["auto_routed_count"], 0)
        self.assertEqual(all_escalated["escalated_count"], 2)


if __name__ == "__main__":
    unittest.main()
