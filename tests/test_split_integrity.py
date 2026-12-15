"""Focused tests for split row fingerprints and partition integrity checks."""

import hashlib
import io
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.audit_saved_group_splits_v3_hashed import (
    audit_cross_partition,
    fingerprint_fields,
    fingerprints_from_dataframe_as_csv,
    read_saved_csv_records,
    sha256_file,
    verify_conservation,
)


class SplitIntegrityTests(unittest.TestCase):
    def test_row_fingerprints_are_stable_and_cover_every_field(self):
        frame = pd.DataFrame(
            [{"Product": "Mortgage", "narrative": "missed payment"}]
        )
        fingerprints = fingerprints_from_dataframe_as_csv(frame)

        self.assertEqual(len(fingerprints), 1)
        self.assertEqual(
            fingerprints[0],
            fingerprint_fields(("Mortgage", "missed payment")),
        )
        self.assertNotEqual(
            fingerprints[0],
            fingerprint_fields(("Mortgage", "different narrative")),
        )

    def test_saved_csv_reader_checks_header_rows_and_product_counts(self):
        csv_text = "Product,narrative\nMortgage,missed payment\nCredit card,late fee\n"
        with patch.object(Path, "open", return_value=io.StringIO(csv_text)):
            with patch.object(Path, "is_file", return_value=True):
                hashes, products = read_saved_csv_records(
                    Path("split.csv"), ["Product", "narrative"]
                )

        self.assertEqual(len(hashes), 2)
        self.assertEqual(products, Counter({"Mortgage": 1, "Credit card": 1}))

        with patch.object(Path, "is_file", return_value=True):
            with patch.object(
                Path, "open", return_value=io.StringIO("narrative,Product\nmissed payment,Mortgage\n")
            ):
                with self.assertRaisesRegex(ValueError, "missing, extra, or reordered"):
                    read_saved_csv_records(Path("split.csv"), ["Product", "narrative"])

    def test_saved_csv_reader_rejects_malformed_rows(self):
        with patch.object(Path, "is_file", return_value=True):
            with patch.object(
                Path, "open", return_value=io.StringIO("Product,narrative\nMortgage\n")
            ):
                with self.assertRaisesRegex(ValueError, "Malformed CSV row"):
                    read_saved_csv_records(Path("split.csv"), ["Product", "narrative"])

    def test_file_sha256_matches_standard_digest(self):
        payload = b"split integrity"
        with patch.object(Path, "open", return_value=io.BytesIO(payload)):
            self.assertEqual(
                sha256_file(Path("split.csv")),
                hashlib.sha256(payload).hexdigest(),
            )

    def test_conservation_and_partition_overlap_checks(self):
        source_hashes = ["a", "b", "c"]
        partitions = {
            "train": Counter(["a", "b"]),
            "validation": Counter(["c"]),
            "test": Counter(),
        }
        conservation = verify_conservation(source_hashes, partitions)
        self.assertTrue(conservation["exact_source_row_conservation"])

        row_map = pd.DataFrame(
            {
                "_expected_partition": ["train", "train", "validation"],
                "_component_key": ["g1", "g2", "g3"],
                "_document_key": ["d1", "d2", "d3"],
            }
        )
        overlap = audit_cross_partition(row_map, partitions)
        self.assertEqual(overlap["cross_partition_component_overlap_count"], 0)
        self.assertEqual(overlap["cross_partition_unique_narrative_overlap_count"], 0)
        self.assertEqual(overlap["cross_partition_exact_row_overlap_count"], 0)

        partitions["test"] = Counter(["a"])
        with self.assertRaisesRegex(RuntimeError, "overlap detected"):
            audit_cross_partition(row_map, partitions)

    def test_cross_partition_check_rejects_shared_components_and_narratives(self):
        partitions = {
            "train": Counter(["train-row"]),
            "validation": Counter(["validation-row"]),
            "test": Counter(),
        }
        cases = [
            (
                pd.DataFrame(
                    {
                        "_expected_partition": ["train", "validation"],
                        "_component_key": ["shared-component", "shared-component"],
                        "_document_key": ["doc-a", "doc-b"],
                    }
                ),
                "components=1, narratives=0",
            ),
            (
                pd.DataFrame(
                    {
                        "_expected_partition": ["train", "validation"],
                        "_component_key": ["component-a", "component-b"],
                        "_document_key": ["shared-document", "shared-document"],
                    }
                ),
                "components=0, narratives=1",
            ),
        ]
        for row_map, expected_overlap in cases:
            with self.subTest(expected_overlap=expected_overlap):
                with self.assertRaisesRegex(RuntimeError, expected_overlap):
                    audit_cross_partition(row_map, partitions)

    def test_conservation_rejects_missing_or_unexpected_rows(self):
        with self.assertRaisesRegex(RuntimeError, "conservation failed"):
            verify_conservation(["expected"], {"train": Counter(["unexpected"])})


if __name__ == "__main__":
    unittest.main()
