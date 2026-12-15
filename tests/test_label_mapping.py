"""Tests for model class ID and product label alignment."""

import unittest

from src.models.label_mapping import build_label_mappings


class LabelMappingTests(unittest.TestCase):
    def test_preserves_input_order_in_both_mappings(self):
        labels = ["Mortgage", "Credit card", "Debt collection"]
        id2label, label2id = build_label_mappings(labels)

        self.assertEqual(id2label, {0: "Mortgage", 1: "Credit card", 2: "Debt collection"})
        self.assertEqual(label2id, {"Mortgage": 0, "Credit card": 1, "Debt collection": 2})

    def test_rejects_empty_or_duplicate_labels(self):
        with self.assertRaises(ValueError):
            build_label_mappings([])
        with self.assertRaises(ValueError):
            build_label_mappings(["Mortgage", "Mortgage"])


if __name__ == "__main__":
    unittest.main()
