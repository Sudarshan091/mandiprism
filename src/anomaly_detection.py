"""Historical modified Z-scores for individual market price series."""

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd
from pandas.api import types

from src.analytics import MARKET, SERIES

KEY = [*SERIES, "record_date"]
SCALE = 0.6745
STATUSES = ("high", "low", "within_threshold", "insufficient_history", "zero_mad")
_REQUIRED = [*KEY, "modal_price", "quality_flag"]
_DTYPES = {**dict.fromkeys([*SERIES, "quality_flag"], "string"),
           "record_date": "datetime64[us]", "modal_price": "float64"}
_OUTPUT = [
    "history_count", "baseline_start_date", "baseline_end_date", "baseline_span_days",
    "gap_days", "baseline_median", "baseline_mad", "lower_threshold_price",
    "upper_threshold_price", "price_deviation", "percentage_deviation", "modified_z_score",
    "detection_status", "is_scored", "is_anomaly", "anomaly_direction", "explanation",
]


@dataclass(frozen=True)
class DetectionConfig:
    """Screen modal prices against prior reporting observations, including warnings by default."""

    window: int = 30
    min_history: int = 20
    threshold: float = 3.5
    include_flagged: bool = True

    def __post_init__(self):
        for field in ("window", "min_history"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.min_history > self.window:
            raise ValueError("min_history cannot exceed window")
        if (isinstance(self.threshold, bool) or not isinstance(self.threshold, Real)
                or not isfinite(self.threshold) or self.threshold <= 0):
            raise ValueError("threshold must be finite and positive")
        if not isinstance(self.include_flagged, bool):
            raise ValueError("include_flagged must be a boolean")


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Check the complete input before applying the history policy."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    if frame.shape == (0, 0):
        frame = pd.DataFrame(columns=_REQUIRED)
    if not frame.columns.is_unique or set(_OUTPUT).intersection(frame.columns):
        raise ValueError("Duplicate columns or existing detection fields")
    missing = set(_REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing observation columns: {sorted(missing)}")
    if frame.empty:
        return frame.astype(_DTYPES).reset_index(drop=True)

    for field in [*SERIES, "quality_flag"]:
        labels = frame[field]
        if labels.isna().any() or not types.is_string_dtype(labels) or labels.str.strip().eq("").any():
            raise ValueError(f"Expected non-empty text in {field}")
    for field, unit in (("price_unit", "Rs./Quintal"), ("arrival_unit", "Metric Tonnes")):
        if field in frame and (frame[field].isna().any() or not frame[field].eq(unit).all()):
            raise ValueError(f"Incompatible {field}, expected {unit}")
    dates = frame.record_date
    if (not types.is_datetime64_any_dtype(dates) or dates.dt.tz is not None
            or dates.isna().any() or not dates.eq(dates.dt.normalize()).all()):
        raise ValueError("record_date must contain timezone-free calendar dates at midnight")
    price = frame.modal_price
    if (not (types.is_integer_dtype(price) or types.is_float_dtype(price))
            or price.isna().any() or not np.isfinite(price).all() or price.le(0).any()):
        raise ValueError("modal_price must be numeric, finite and positive")
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate observation key")
    return frame.astype(_DTYPES).sort_values(KEY, ignore_index=True)


def _history(data: pd.DataFrame, config: DetectionConfig) -> None:
    """Populate baseline fields on a private frame sorted by series and date."""
    groups = data.groupby(SERIES, sort=False, observed=True)
    counts = groups.cumcount().clip(upper=config.window)
    data["history_count"] = counts
    dates = data.record_date.astype("datetime64[us]")
    first = dates.take(np.arange(len(data)) - counts.to_numpy()).reset_index(drop=True)
    data["baseline_start_date"] = first.where(counts.gt(0))
    data["baseline_end_date"] = groups.record_date.shift().astype("datetime64[us]")
    data["baseline_span_days"] = (data.baseline_end_date - data.baseline_start_date).dt.days.astype("Int64")
    data["gap_days"] = (dates - data.baseline_end_date).dt.days.astype("Int64")

    prices = data.modal_price.to_numpy(dtype="float64")
    centers = np.full(len(data), np.nan)
    spreads = np.full(len(data), np.nan)
    # Rows with equal amounts of history can use one rectangular NumPy calculation.
    # Each row starts no earlier than its own series and ends one position before itself.
    for count, positions in counts.groupby(counts).indices.items():
        if count < config.min_history:
            continue
        windows = prices[positions[:, None] - np.arange(count, 0, -1)]
        medians = np.median(windows, axis=1)
        centers[positions] = medians
        spreads[positions] = np.median(np.abs(windows - medians[:, None]), axis=1)
    data["baseline_median"] = centers
    data["baseline_mad"] = spreads


def _classify(data: pd.DataFrame, threshold: float) -> None:
    """Apply strict bounds without rounding or assigning a class to an unscored row."""
    mad = data.baseline_mad.where(data.baseline_mad.gt(0))
    radius = threshold * mad / SCALE
    data["lower_threshold_price"] = data.baseline_median - radius
    data["upper_threshold_price"] = data.baseline_median + radius
    data["price_deviation"] = data.modal_price.astype("float64") - data.baseline_median
    data["percentage_deviation"] = 100 * data.price_deviation / data.baseline_median
    data["modified_z_score"] = SCALE * data.price_deviation / mad
    z = data.modified_z_score
    status = pd.Series("within_threshold", index=data.index, dtype="string")
    status.loc[data.baseline_mad.isna()] = "insufficient_history"
    status.loc[data.baseline_mad.eq(0)] = "zero_mad"
    status.loc[z.gt(threshold)] = "high"
    status.loc[z.lt(-threshold)] = "low"
    data["detection_status"] = status
    data["is_scored"] = mad.notna()
    candidate = status.isin(["high", "low"])
    data["is_anomaly"] = candidate.astype("boolean").where(data.is_scored)
    data["anomaly_direction"] = status.where(candidate)


def _explain(row, config: DetectionConfig) -> str:
    label = (f"{row.commodity} ({row.variety}, {row.grade}) at {row.market}, {row.district}, "
             f"{row.state} on {row.record_date.date()} had a modal price of "
             f"{row.modal_price:,.2f} {row.price_unit}.")
    if row.detection_status == "insufficient_history":
        reason = (f"Unscored because {row.history_count} prior reports were available "
                  f"and {config.min_history} were required.")
    else:
        reason = (f"The median of {row.history_count} prior reports was {row.baseline_median:,.2f} "
                  f"{row.price_unit}. The deviation was {row.price_deviation:+,.2f} "
                  f"({row.percentage_deviation:+.2f}%).")
        if row.detection_status == "zero_mad":
            reason += " Unscored because MAD was zero, so the modified Z-score is undefined."
        else:
            z = row.modified_z_score
            score = f"{z:+.4f}"
            # Avoid displaying a rounded score equal to a limit it actually crossed.
            if abs(z) > config.threshold and abs(float(score)) <= config.threshold:
                score = str(z)
            reason += f" With MAD {row.baseline_mad:,.4f}, the modified Z-score was {score}"
            if row.detection_status == "high":
                reason += f", above +{config.threshold:g}. This is an unusually high price candidate."
            elif row.detection_status == "low":
                reason += f", below -{config.threshold:g}. This is an unusually low price candidate."
            else:
                reason += f", within the inclusive limits of ±{config.threshold:g}."
    caution = ""
    if row.quality_flag != "ok":
        caution = f" Separate source warning ({row.quality_flag}). Verify the source record."
    return f"{label} {reason}{caution}"


def _detect(ordered: pd.DataFrame, config: DetectionConfig) -> pd.DataFrame:
    data = ordered if config.include_flagged else ordered.loc[ordered.quality_flag.eq("ok")]
    data = data.reset_index(drop=True).copy()
    _history(data, config)
    _classify(data, config.threshold)
    return data


def detect_anomalies(frame: pd.DataFrame, config: DetectionConfig = DetectionConfig()) -> pd.DataFrame:
    """Score full series before display filtering. Preserve input values and provenance."""
    data = _detect(_prepare(frame), config)
    data["explanation"] = pd.array(
        [_explain(row, config) for row in data.itertuples(index=False)], dtype="string"
    )
    return data.sort_values(["record_date", *SERIES], ignore_index=True)


def filter_display_dates(detections: pd.DataFrame, start_date: str | None = None,
                         end_date: str | None = None) -> pd.DataFrame:
    """Restrict already computed results to inclusive ISO date bounds."""
    if "detection_status" not in detections:
        raise ValueError("Run detection on the full history before display filtering")
    keep = pd.Series(True, index=detections.index)
    for bound, lower in ((start_date, True), (end_date, False)):
        if bound is None:
            continue
        if not isinstance(bound, str) or date.fromisoformat(bound).isoformat() != bound:
            raise ValueError("Expected a YYYY-MM-DD date")
        if lower:
            keep &= detections.record_date.ge(bound)
        else:
            keep &= detections.record_date.le(bound)
    if start_date and end_date and start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    return detections.loc[keep].copy()


def summarize_detections(detections: pd.DataFrame, by: str = "overall") -> pd.DataFrame:
    """Reconcile observation counts and percentages at the requested level."""
    levels = {"overall": [], "commodity": ["commodity"], "market": MARKET, "series": SERIES}
    if by not in levels:
        raise ValueError(f"by must be one of {list(levels)}")
    keys = levels[by]
    status = detections.detection_status
    warnings = detections.quality_flag.ne("ok")
    counts = detections[keys].copy()
    counts["included"] = 1
    for label in STATUSES:
        counts[label] = status.eq(label).astype("int64")
    counts["warnings"] = warnings.astype("int64")
    counts["warnings_scored"] = (warnings & detections.is_scored).astype("int64")
    counts["warnings_candidates"] = (warnings & detections.is_anomaly.fillna(False)).astype("int64")
    if keys:
        out = counts.groupby(keys, observed=True, as_index=False).sum()
    else:
        out = counts.sum().to_frame().T
    out["candidates"] = out.high + out.low
    out["scored"] = out.candidates + out.within_threshold
    out["unscored"] = out.insufficient_history + out.zero_mad
    out["coverage_pct"] = 100 * out.scored / out.included.where(out.included.gt(0))
    out["candidate_rate_pct"] = 100 * out.candidates / out.scored.where(out.scored.gt(0))
    return out


def rank_candidates(detections: pd.DataFrame) -> pd.DataFrame:
    """Rank candidates by descending absolute score, then date and full identity."""
    candidates = detections.loc[detections.is_anomaly.fillna(False)].copy()
    candidates["absolute_z_score"] = candidates.modified_z_score.abs()
    candidates = candidates.sort_values(
        ["absolute_z_score", "record_date", *SERIES],
        ascending=[False, True, *([True] * len(SERIES))], ignore_index=True,
    )
    candidates.insert(0, "candidate_rank", np.arange(1, len(candidates) + 1))
    return candidates


def _membership(default: pd.DataFrame, run: pd.DataFrame) -> dict:
    """Partition exclusions, eligibility changes and decisions on shared scored keys."""
    fields = [*KEY, "detection_status", "baseline_median", "baseline_mad", "is_scored"]
    pairs = default[fields].merge(run[fields], on=KEY, how="left", validate="one_to_one",
                                  suffixes=("_base", "_run"))
    excluded = pairs.detection_status_run.isna()
    old_scored = pairs.is_scored_base
    new_scored = pairs.is_scored_run.eq(True)
    lost = old_scored & ~new_scored & ~excluded
    gained = ~old_scored & new_scored
    shared = old_scored & new_scored
    was = pairs.detection_status_base.isin(["high", "low"])
    now = pairs.detection_status_run.isin(["high", "low"])
    changed = (pairs.baseline_median_base.ne(pairs.baseline_median_run)
               | pairs.baseline_mad_base.ne(pairs.baseline_mad_run))
    return {
        "excluded_rows": excluded.sum(),
        "excluded_scored": (excluded & old_scored).sum(),
        "excluded_candidates": (excluded & was).sum(),
        "lost_eligibility": lost.sum(),
        "gained_eligibility": gained.sum(),
        "candidates_lost_eligibility": (lost & was).sum(),
        "candidates_gained_eligibility": (gained & now).sum(),
        "shared_scored": shared.sum(),
        "changed_baselines": (shared & changed).sum(),
        "retained_candidates": (shared & was & now).sum(),
        "added_candidates": (shared & ~was & now).sum(),
        "removed_candidates": (shared & was & ~now).sum(),
        "direction_changes": (shared & was & now &
                              pairs.detection_status_base.ne(pairs.detection_status_run)).sum(),
    }


def sensitivity_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Six unique one-factor runs, with membership changes relative to the default."""
    ordered = _prepare(frame)
    base = DetectionConfig()
    default = _detect(ordered, base)
    runs = [
        ("default", base),
        ("threshold_3", replace(base, threshold=3.0)),
        ("threshold_4.5", replace(base, threshold=4.5)),
        ("window_20", replace(base, window=20)),
        ("window_60", replace(base, window=60)),
        ("ok_only", replace(base, include_flagged=False)),
    ]
    rows = []
    for name, config in runs:
        if config == base:
            result = default
        elif config.threshold != base.threshold:
            result = default.copy()
            _classify(result, config.threshold)
        else:
            result = _detect(ordered, config)
        rows.append({
            "scenario": name, "window": config.window, "min_history": config.min_history,
            "threshold": config.threshold, "include_flagged": config.include_flagged,
            **summarize_detections(result).to_dict("records")[0],
            **_membership(default, result),
        })
    return pd.DataFrame(rows)
