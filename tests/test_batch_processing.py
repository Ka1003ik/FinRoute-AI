from __future__ import annotations

from io import BytesIO
import unittest

from app.batch_processing import (
    MAX_CSV_BYTES,
    MAX_COMPLAINTS_PER_UPLOAD,
    get_csv_headers,
    iter_complaint_csv,
    parse_complaint_csv,
)


class SizedCsv(BytesIO):
    def __init__(self, value: bytes, size: int) -> None:
        super().__init__(value)
        self.size = size


class ComplaintCsvTests(unittest.TestCase):
    def test_parses_utf8_bom_and_optional_ids(self) -> None:
        raw = (
            "\ufeffcase_ref,details\n"
            "case-1,My card was charged twice.\n"
            "case-2,My payment is missing.\n"
        ).encode("utf-8")

        self.assertEqual(get_csv_headers(raw), ["case_ref", "details"])
        self.assertEqual(
            parse_complaint_csv(
                raw,
                text_column="details",
                id_column="case_ref",
            ),
            [
                {"complaint_id": "case-1", "text": "My card was charged twice."},
                {"complaint_id": "case-2", "text": "My payment is missing."},
            ],
        )

    def test_generates_row_ids_and_rejects_duplicate_ids_or_blank_text(self) -> None:
        self.assertEqual(
            parse_complaint_csv(
                b"narrative\nFirst complaint.\nSecond complaint.\n",
                text_column="narrative",
            ),
            [
                {"complaint_id": "1", "text": "First complaint."},
                {"complaint_id": "2", "text": "Second complaint."},
            ],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate complaint ID"):
            parse_complaint_csv(
                b"id,text\ncase-1,First.\ncase-1,Second.\n",
                text_column="text",
                id_column="id",
            )
        with self.assertRaisesRegex(ValueError, "Complaint text is blank"):
            parse_complaint_csv(
                b"text\n  \n",
                text_column="text",
            )

    def test_rejects_oversized_csv_and_invalid_columns(self) -> None:
        with self.assertRaisesRegex(ValueError, "100 MB or smaller"):
            get_csv_headers(SizedCsv(b"text\n", MAX_CSV_BYTES + 1))
        self.assertEqual(
            get_csv_headers(SizedCsv(b"text\n", MAX_CSV_BYTES)),
            ["text"],
        )
        with self.assertRaisesRegex(ValueError, "was not found"):
            parse_complaint_csv(
                b"text\nNarrative.\n",
                text_column="missing",
            )

    def test_file_like_inputs_are_parsed_incrementally_and_reset(self) -> None:
        source = BytesIO(b"id,text\ncase-1,First complaint.\ncase-2,Second complaint.\n")

        self.assertEqual(get_csv_headers(source), ["id", "text"])
        self.assertEqual(
            list(
                iter_complaint_csv(
                    source,
                    text_column="text",
                    id_column="id",
                )
            ),
            [
                {"complaint_id": "case-1", "text": "First complaint."},
                {"complaint_id": "case-2", "text": "Second complaint."},
            ],
        )
        self.assertEqual(source.tell(), 0)

    def test_enforces_the_complaint_count_limit(self) -> None:
        rows = b"text\n" + b"Complaint.\n" * MAX_COMPLAINTS_PER_UPLOAD
        self.assertEqual(
            sum(1 for _ in iter_complaint_csv(BytesIO(rows), text_column="text")),
            MAX_COMPLAINTS_PER_UPLOAD,
        )

        oversized = rows + b"Complaint.\n"
        with self.assertRaisesRegex(ValueError, "10,000 complaints per run"):
            sum(1 for _ in iter_complaint_csv(BytesIO(oversized), text_column="text"))


if __name__ == "__main__":
    unittest.main()
