"""Read-only SQLite access. Pass the returned DataFrames to downstream analytics."""

from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
import sqlite3
from typing import TypedDict, Unpack

import pandas as pd

from src.preprocessing import CLEAN_COLUMNS, NUMERIC_FIELDS

DEFAULT_DB = Path(__file__).resolve().parents[1] / "database/mandi.db"
_SERIES = ("state", "district", "market", "commodity", "variety", "grade")
_DTYPES = dict.fromkeys(CLEAN_COLUMNS, "string")
_DTYPES.update(dict.fromkeys(NUMERIC_FIELDS, "float64"))
_DTYPES.update(source_row="int64", record_date="datetime64[us]")


class Filters(TypedDict, total=False):
    """Exact labels, inclusive ISO dates, and optional exclusion of warnings."""

    state: str | None
    district: str | None
    markets: str | Sequence[str] | None
    commodity: str | None
    variety: str | None
    grade: str | None
    start_date: str | None
    end_date: str | None
    include_flagged: bool


@contextmanager
def open_database(path: str | Path = DEFAULT_DB) -> Iterator[sqlite3.Connection]:
    """Open an existing version-1 database in read-only mode and always close it."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing mandi database at {path}. Run scripts/build_database.py.")
    try:
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise sqlite3.DatabaseError(f"Cannot open mandi database at {path}: {exc}") from exc

    with closing(conn):
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA query_only = ON")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            columns = conn.execute("SELECT * FROM v_mandi_prices LIMIT 0").description
            if version != 1 or tuple(col[0] for col in columns) != CLEAN_COLUMNS:
                raise sqlite3.DatabaseError("unsupported schema version or observation columns")
        except sqlite3.Error as exc:
            raise sqlite3.DatabaseError(f"Invalid mandi database at {path}: {exc}") from exc
        yield conn


def validate_iso_date(value: str) -> None:
    """Require a real calendar date in the exact sortable form YYYY-MM-DD."""
    try:
        if date.fromisoformat(value).isoformat() == value:
            return
    except (TypeError, ValueError):
        pass
    raise ValueError(f"Expected a valid YYYY-MM-DD date, got {value!r}")


def _label(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _where(*, state=None, district=None, markets=None, commodity=None, variety=None,
           grade=None, start_date=None, end_date=None, include_flagged=True) -> tuple[str, list]:
    """Build predicates only from fixed column names. All labels and dates are bound."""
    predicates = []
    params = []
    for field, value in (("state", state), ("district", district), ("commodity", commodity),
                         ("variety", variety), ("grade", grade)):
        if value is not None:
            predicates.append(f"{field} = ?")
            params.append(_label(value, field))

    if markets is not None:
        if isinstance(markets, str):
            markets = [markets]
        if not isinstance(markets, Sequence) or isinstance(markets, (bytes, bytearray)):
            raise ValueError("markets must be a market name or a sequence of names")
        if not markets:
            predicates.append("0")
        else:
            placeholders = ", ".join("?" for _ in markets)
            predicates.append(f"market IN ({placeholders})")
            params.extend(_label(name, "market") for name in markets)

    for operator, value in ((">=", start_date), ("<=", end_date)):
        if value is not None:
            validate_iso_date(value)
            predicates.append(f"record_date {operator} ?")
            params.append(value)
    if start_date and end_date and start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    if not isinstance(include_flagged, bool):
        raise ValueError("include_flagged must be a boolean")
    if not include_flagged:
        predicates.append("quality_flag = 'ok'")
    return (" WHERE " + " AND ".join(predicates) if predicates else ""), params


def get_prices(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> pd.DataFrame:
    """Return the 17 cleaned columns in date and series order, including warnings by default."""
    where, params = _where(**filters)
    sql = "SELECT * FROM v_mandi_prices" + where + " ORDER BY record_date, " + ", ".join(_SERIES)
    return pd.read_sql_query(sql, conn, params=params, dtype=_DTYPES)


def get_filter_combinations(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> pd.DataFrame:
    """Return the observed state/district/market/commodity/variety/grade combinations."""
    where, params = _where(**filters)
    fields = ", ".join(_SERIES)
    sql = f"SELECT DISTINCT {fields} FROM v_mandi_prices{where} ORDER BY {fields}"
    return pd.read_sql_query(sql, conn, params=params, dtype="string")


def _options(conn: sqlite3.Connection, field: str, filters: Filters) -> list[str]:
    # Only the six public functions below supply identifiers.
    if field not in _SERIES:
        raise ValueError("Unsupported option column")
    where, params = _where(**filters)
    sql = f"SELECT DISTINCT {field} FROM v_mandi_prices{where} ORDER BY {field}"
    return [row[0] for row in conn.execute(sql, params)]


def get_states(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> list[str]:
    """List states with matching observations."""
    return _options(conn, "state", filters)


def get_districts(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> list[str]:
    """List districts with matching observations."""
    return _options(conn, "district", filters)


def get_markets(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> list[str]:
    """List market names. Supply state and district to disambiguate shared names."""
    return _options(conn, "market", filters)


def get_commodities(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> list[str]:
    """List commodities with matching observations."""
    return _options(conn, "commodity", filters)


def get_varieties(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> list[str]:
    """List variety labels exactly as stored."""
    return _options(conn, "variety", filters)


def get_grades(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> list[str]:
    """List grade labels exactly as stored."""
    return _options(conn, "grade", filters)


def get_date_range(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> tuple[str | None, str | None]:
    """Return ISO first and last dates, or (None, None) for an empty selection."""
    where, params = _where(**filters)
    sql = "SELECT min(record_date), max(record_date) FROM v_mandi_prices" + where
    return conn.execute(sql, params).fetchone()


def get_observation_count(conn: sqlite3.Connection, **filters: Unpack[Filters]) -> int:
    """Count filtered observations without materializing their records."""
    where, params = _where(**filters)
    return conn.execute("SELECT count(*) FROM v_mandi_prices" + where, params).fetchone()[0]


def get_metadata(conn: sqlite3.Connection) -> dict:
    """Return database-wide counts, warning coverage and date bounds."""
    cursor = conn.execute("""
        SELECT count(*) AS observations,
               count(*) FILTER (WHERE quality_flag <> 'ok') AS flagged,
               count(*) FILTER (WHERE quality_flag = 'ok') AS unflagged,
               count(DISTINCT market_id) AS markets,
               count(DISTINCT commodity_id) AS commodities,
               (SELECT count(*) FROM (SELECT DISTINCT state, district FROM markets)) AS districts,
               min(record_date) AS first_date, max(record_date) AS last_date
        FROM price_records
    """)
    return dict(zip((col[0] for col in cursor.description), cursor.fetchone()))
