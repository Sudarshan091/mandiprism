"""Read-only dashboard queries and cached orchestration of the two existing engines."""

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import analytics as eda
from src import anomaly_detection as detector
from src import database as db

PRIMARY = tuple(("Madhya Pradesh", city, f"{city} APMC") for city in ("Bhopal", "Indore", "Ujjain"))
VARIETIES = {"Soybean": "Soyabeen", "Wheat": "Wheat"}
AUDIT_PATH = Path(__file__).resolve().parents[1] / "data/metadata/data_audit.json"


@dataclass(frozen=True)
class Snapshot:
    path: Path
    identity: tuple[int, ...]

    def check(self):
        if snapshot(self.path) != self:
            raise OSError("The database changed during this query. Refresh the page.")


def snapshot(path: Path | None = None) -> Snapshot:
    """The builder publishes by atomic replacement. Also catch in-place updates."""
    path = (path or db.DEFAULT_DB).resolve()
    stat = path.stat()
    return Snapshot(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@dataclass(frozen=True)
class Selection:
    commodity: str
    variety: str
    grade: str
    markets: tuple[eda.Market, ...]


@dataclass(frozen=True)
class Period:
    start: str
    end: str

    def __post_init__(self):
        db.validate_iso_date(self.start)
        db.validate_iso_date(self.end)
        if self.start > self.end:
            raise ValueError("Choose an end date on or after the start date.")


@st.cache_data(show_spinner=False, max_entries=4)
def catalog(source: Snapshot) -> tuple[dict, pd.DataFrame]:
    with db.open_database(source.path) as conn:
        meta = db.get_metadata(conn)
        combinations = db.get_filter_combinations(conn)
    source.check()
    return meta, combinations


def available_markets(options, commodity, variety, grade, district=None) -> tuple[eda.Market, ...]:
    matching = options.loc[
        options.commodity.eq(commodity) & options.variety.eq(variety) & options.grade.eq(grade)
    ]
    if district:
        matching = matching.loc[matching.district.eq(district)]
    return tuple(matching[eda.MARKET].drop_duplicates().itertuples(index=False, name=None))


@st.cache_data(show_spinner=False, max_entries=32)
def observations(source: Snapshot, selection: Selection | None = None) -> pd.DataFrame:
    """Retain all dates and warnings. A name alone never identifies a market."""
    filters: db.Filters = {}
    if selection:
        markets = selection.markets
        filters.update(commodity=selection.commodity, variety=selection.variety,
                       grade=selection.grade, markets=[m[2] for m in markets])
        if len(markets) == 1:
            filters.update(state=markets[0][0], district=markets[0][1])
    with db.open_database(source.path) as conn:
        rows = db.get_prices(conn, **filters)
    source.check()
    if selection and len(selection.markets) > 1:
        identities = pd.MultiIndex.from_frame(rows[eda.MARKET])
        rows = rows.loc[identities.isin(selection.markets)].reset_index(drop=True)
    return rows


def subset(source: Snapshot, selection: Selection, period: Period, include_flagged: bool):
    rows = observations(source, selection)
    keep = rows.record_date.between(period.start, period.end)
    if not include_flagged:
        keep &= rows.quality_flag.eq("ok")
    return rows.loc[keep].copy()


@st.cache_data(show_spinner=False, max_entries=32)
def analysis(source: Snapshot, selection: Selection, period: Period, include_flagged: bool):
    if len(selection.markets) != 1:
        raise ValueError("Select one market to analyse a time series.")
    rows = subset(source, selection, period, include_flagged)
    if rows.empty:
        return None
    daily = eda.daily_prices(rows).merge(rows[["record_date", "min_price", "max_price"]],
                                        on="record_date", validate="one_to_one")
    return dict(rows=rows, summary=eda.series_summary(rows).iloc[0], daily=daily,
                weekly=eda.period_prices(rows, "weekly"), monthly=eda.period_prices(rows),
                arrivals=eda.monthly_arrivals(rows), pairs=eda.arrival_price_pairs(rows),
                correlation=eda.arrival_correlations(rows).iloc[0])


@st.cache_data(show_spinner=False, max_entries=32)
def comparison(source: Snapshot, selection: Selection, period: Period, include_flagged: bool):
    if not 2 <= len(selection.markets) <= 5:
        raise ValueError("Select two to five distinct markets.")
    rows = subset(source, selection, period, include_flagged)
    return eda.compare_markets(rows, selection.markets)


@st.cache_data(show_spinner=False, max_entries=32)
def history(source: Snapshot, selection: Selection, config: detector.DetectionConfig):
    if len(selection.markets) != 1:
        raise ValueError("Select one market to screen a time series.")
    return detector.detect_anomalies(observations(source, selection), config)


def screen(source: Snapshot, selection: Selection, config: detector.DetectionConfig,
           period: Period, direction: str = "All"):
    full = history(source, selection, config)
    shown = detector.filter_display_dates(full, period.start, period.end)
    ranked = detector.rank_candidates(shown)
    if direction != "All":
        ranked = ranked.loc[ranked.anomaly_direction.eq(direction.lower())]
    return shown, detector.summarize_detections(shown).iloc[0], ranked.reset_index(drop=True)


def candidate_keys(ranked: pd.DataFrame) -> list[tuple]:
    return list(ranked[detector.KEY].itertuples(index=False, name=None))


def candidate(ranked: pd.DataFrame, identity: tuple) -> pd.Series:
    """Resolve a full key even if the displayed ranking has changed."""
    indexed = ranked.set_index(detector.KEY, drop=False)
    if not indexed.index.is_unique:
        raise ValueError("Duplicate candidate identities")
    return indexed.loc[identity, :]


@st.cache_data(show_spinner=False, max_entries=2)
def overview(source: Snapshot):
    rows = observations(source)
    coverage = eda.dataset_coverage(rows)
    detected = detector.detect_anomalies(rows)
    return dict(coverage=coverage, summary=detector.summarize_detections(detected).iloc[0],
                crops=detector.summarize_detections(detected, "commodity"),
                districts=rows.district.value_counts())


@st.cache_data(show_spinner=False, max_entries=2)
def audit(source: Snapshot):
    rows = observations(source)
    coverage = eda.dataset_coverage(rows)
    by_market = rows.groupby([*eda.MARKET, "commodity"], as_index=False).agg(
        observations=("record_date", "size"), reporting_dates=("record_date", "nunique"),
        first_date=("record_date", "min"), last_date=("record_date", "max"))
    files = rows.groupby("source_reference", as_index=False).agg(accepted=("record_date", "size"))
    warnings = rows.loc[rows.quality_flag.ne("ok")]
    counts = warnings.quality_flag.str.split("|", regex=False).explode().value_counts()
    return coverage, by_market, files, warnings, counts


def preparation_counts(files: pd.DataFrame, path: Path = AUDIT_PATH) -> tuple[int, int, int]:
    """Reconcile optional offline audit totals. No observations come from metadata."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        totals = tuple(report[k] for k in ("raw", "accepted", "rejected"))
        supplied = {item["filename"]: item["accepted"] for item in report["inputs"]}
        units = report["price_unit"], report["arrival_unit"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid preparation metadata.") from exc
    if any(type(n) is not int or n < 0 for n in totals):
        raise ValueError("Invalid preparation counts.")
    raw, accepted, rejected = totals
    if (units != ("Rs./Quintal", "Metric Tonnes") or raw != accepted + rejected
            or accepted != files.accepted.sum()
            or supplied != files.set_index("source_reference").accepted.to_dict()):
        raise ValueError("Preparation metadata and SQLite source totals or units disagree.")
    return raw, accepted, rejected


@st.cache_data(show_spinner=False, max_entries=2)
def sensitivity(source: Snapshot):
    return detector.sensitivity_analysis(observations(source))
