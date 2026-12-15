"""Streaming validation helpers for complaint CSV triage."""

from __future__ import annotations

import csv
from contextlib import contextmanager
from io import BytesIO, TextIOWrapper
from typing import BinaryIO, Iterator, TextIO


MAX_CSV_BYTES = 100 * 1024 * 1024
MAX_COMPLAINTS_PER_UPLOAD = 10_000


def _validate_size(source: bytes | BinaryIO) -> None:
    if isinstance(source, bytes):
        size = len(source)
    else:
        size = getattr(source, "size", None)
        if size is None:
            try:
                position = source.tell()
                source.seek(0, 2)
                size = source.tell()
                source.seek(position)
            except (AttributeError, OSError) as exc:
                raise ValueError("CSV input must be a seekable file.") from exc
    if size == 0:
        raise ValueError("The uploaded CSV is empty.")
    if size > MAX_CSV_BYTES:
        raise ValueError("CSV uploads must be 100 MB or smaller.")


@contextmanager
def _open_csv_text(source: bytes | BinaryIO) -> Iterator[TextIO]:
    _validate_size(source)
    if isinstance(source, bytes):
        binary_stream: BinaryIO = BytesIO(source)
    else:
        binary_stream = source
        binary_stream.seek(0)
    text_stream = TextIOWrapper(binary_stream, encoding="utf-8-sig", newline="")
    try:
        yield text_stream
    finally:
        text_stream.detach()
        if not isinstance(source, bytes):
            binary_stream.seek(0)


def _normalize_headers(raw_headers: list[str] | None) -> list[str]:
    if not raw_headers:
        raise ValueError("The CSV must contain a header row.")
    headers = [header.strip() for header in raw_headers]
    if any(not header for header in headers):
        raise ValueError("CSV column names cannot be blank.")
    if len(set(headers)) != len(headers):
        raise ValueError("CSV column names must be unique.")
    return headers


def get_csv_headers(source: bytes | BinaryIO) -> list[str]:
    """Read and validate the CSV header without loading complaint rows."""
    try:
        with _open_csv_text(source) as text_stream:
            reader = csv.reader(text_stream)
            return _normalize_headers(next(reader, None))
    except UnicodeDecodeError as exc:
        raise ValueError("The CSV must use UTF-8 encoding.") from exc
    except csv.Error as exc:
        raise ValueError(f"Unable to parse the CSV: {exc}") from exc


def iter_complaint_csv(
    source: bytes | BinaryIO,
    *,
    text_column: str,
    id_column: str | None = None,
) -> Iterator[dict[str, str]]:
    """Yield validated complaints one row at a time from a seekable CSV source."""
    seen_ids: set[str] = set()
    count = 0
    try:
        with _open_csv_text(source) as text_stream:
            reader = csv.DictReader(text_stream)
            raw_headers = reader.fieldnames
            headers = _normalize_headers(raw_headers)
            if text_column not in headers:
                raise ValueError(f"Complaint text column '{text_column}' was not found.")
            if id_column is not None and id_column not in headers:
                raise ValueError(f"Complaint ID column '{id_column}' was not found.")
            if id_column == text_column:
                raise ValueError("Complaint ID and complaint text must use different columns.")

            header_names = dict(zip(raw_headers or [], headers, strict=True))
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(
                        f"CSV row {row_number} contains more values than the header."
                    )
                if any(value is None for value in row.values()):
                    raise ValueError(f"CSV row {row_number} has missing values.")
                record = {
                    header_names[raw_header]: value or ""
                    for raw_header, value in row.items()
                }
                count += 1
                if count > MAX_COMPLAINTS_PER_UPLOAD:
                    raise ValueError(
                        "CSV uploads are limited to "
                        f"{MAX_COMPLAINTS_PER_UPLOAD:,} complaints per run."
                    )

                text = record[text_column].strip()
                if not text:
                    raise ValueError(
                        f"Complaint text is blank at data row {count}."
                    )
                complaint_id = (
                    record[id_column].strip() if id_column is not None else str(count)
                )
                if not complaint_id:
                    raise ValueError(f"Complaint ID is blank at data row {count}.")
                if complaint_id in seen_ids:
                    raise ValueError(f"Duplicate complaint ID '{complaint_id}' in the CSV.")
                seen_ids.add(complaint_id)
                yield {"complaint_id": complaint_id, "text": text}
            if count == 0:
                raise ValueError("The CSV contains no complaint records.")
    except UnicodeDecodeError as exc:
        raise ValueError("The CSV must use UTF-8 encoding.") from exc
    except csv.Error as exc:
        raise ValueError(f"Unable to parse the CSV: {exc}") from exc


def parse_complaint_csv(
    raw: bytes,
    *,
    text_column: str,
    id_column: str | None = None,
) -> list[dict[str, str]]:
    """Compatibility helper returning all validated rows for small callers."""
    return list(
        iter_complaint_csv(
            raw,
            text_column=text_column,
            id_column=id_column,
        )
    )
