"""Normalize report fields without mutating source rows or imputing values."""

from datetime import datetime
from decimal import Decimal
import re

from src.data_loader import SOURCE_COLUMNS

PRICE_FIELDS = ("min_price", "max_price", "modal_price")
NUMERIC_FIELDS = (*PRICE_FIELDS, "arrival_quantity")
CLEAN_COLUMNS = (
    "state", "district", "market", "commodity_group", "commodity", "variety",
    "grade", "record_date", *PRICE_FIELDS, "price_unit", "arrival_quantity",
    "arrival_unit", "source_reference", "source_row", "quality_flag",
)
FIELD_NAMES = {name: name.lower().replace(" ", "_") for name in SOURCE_COLUMNS}
FIELD_NAMES.update({"State/UT": "state", "Arrival Date": "record_date"})

# Validate grouping before removing separators, so a typo like "2,50" cannot become 250.
NUMBER = re.compile(
    r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3})"
    r"(?:\.[0-9]+)?"
)


def parse_number(value: str) -> Decimal | None:
    if NUMBER.fullmatch(value):
        return Decimal(value.replace(",", ""))
    return None


def parse_date(value: str) -> str | None:
    if not re.fullmatch(r"[0-9]{2}-[0-9]{2}-[0-9]{4}", value):
        return None
    try:
        return datetime.strptime(value, "%d-%m-%Y").date().isoformat()
    except ValueError:
        return None


def normalize(raw: dict) -> dict:
    row = {field: " ".join(raw[name].split()) for name, field in FIELD_NAMES.items()}
    if row["commodity"] == "Soyabean":
        row["commodity"] = "Soybean"
    row["record_date"] = parse_date(row["record_date"])
    for field in NUMERIC_FIELDS:
        row[field] = parse_number(row[field])
    row["source_reference"] = raw["source_reference"]
    row["source_row"] = raw["source_row"]
    return row
