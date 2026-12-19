"""Read only the two selected MP reports. Keep provenance alongside every row."""

import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path

PRIMARY_FILES = {
    "soybean_MP_2025-11-07_to_2026-11-06.csv": "Soybean",
    "wheat_MP_2025-11-07_to_2026-11-06.csv": "Wheat",
}
SOURCE_COLUMNS = (
    "State/UT", "District", "Market", "Commodity Group", "Commodity", "Variety",
    "Grade", "Min Price", "Max Price", "Modal Price", "Price Unit",
    "Arrival Quantity", "Arrival Unit", "Arrival Date",
)


@dataclass
class Report:
    filename: str
    sha256: str
    title: str
    rows: list[dict]


def read_report(path: Path, content: bytes, digest: str) -> Report:
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    title = " ".join(value.strip() for value in next(reader, []) if value.strip())
    headers = [value.strip() for value in next(reader, [])]
    if not title or len(headers) != len(SOURCE_COLUMNS) or set(headers) != set(SOURCE_COLUMNS):
        raise ValueError(f"{path.name}: expected report title and columns {SOURCE_COLUMNS}, got {headers}")

    rows = []
    # reader.line_num counts physical lines, including blank lines and quoted newlines.
    while True:
        line = reader.line_num + 1
        values = next(reader, None)
        if values is None:
            break
        if not values:  # empty physical line, unlike a record with 14 empty fields
            continue
        if len(values) != len(headers):
            raise ValueError(f"{path.name}:{line}: expected {len(headers)} fields, got {len(values)}")
        rows.append(dict(zip(headers, values), source_reference=path.name, source_row=line))
    return Report(path.name, digest, title, rows)


def load_primary(directory: Path) -> list[Report]:
    """Hash and parse the same bytes. Reject a duplicate file before combining data."""
    seen = {}
    reports = []
    for filename in PRIMARY_FILES:
        path = directory / filename
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate input files: {seen[digest]} and {filename} (SHA-256 {digest})")
        seen[digest] = filename
        reports.append(read_report(path, content, digest))
    return reports
