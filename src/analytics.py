"""Descriptive market analytics on in-memory observations. No storage or UI dependencies."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import correlation

import numpy as np
import pandas as pd
from pandas.api import types

Market = tuple[str, str, str]
MARKET = ["state", "district", "market"]
PRODUCT = ["commodity", "variety", "grade", "price_unit"]
SERIES = MARKET + PRODUCT
ARRIVAL_SERIES = SERIES + ["arrival_unit"]
COMPARISON = ["state", *PRODUCT]
DAY = [*COMPARISON, "record_date"]
_VALUES = ["modal_price", "arrival_quantity"]
_LABELS = [*ARRIVAL_SERIES, "quality_flag"]
_COLUMNS = [*_LABELS, "record_date", *_VALUES]
_DTYPES = {**dict.fromkeys(_LABELS, "string"), "record_date": "datetime64[us]",
           **dict.fromkeys(_VALUES, "float64")}


def _observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the analytical projection and return a private, ordered frame."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names")
    missing = set(_COLUMNS).difference(frame.columns)
    if missing and frame.shape != (0, 0):
        raise ValueError(f"Missing analytical columns: {sorted(missing)}")
    if frame.empty:
        return pd.DataFrame({k: pd.Series(dtype=v) for k, v in _DTYPES.items()})

    data = frame[_COLUMNS].copy()
    for field in _LABELS:
        values = data[field]
        if values.isna().any() or not types.is_string_dtype(values) or values.str.strip().eq("").any():
            raise ValueError(f"{field} requires nonempty text")
    for field, unit in (("price_unit", "Rs./Quintal"), ("arrival_unit", "Metric Tonnes")):
        if not data[field].eq(unit).all():
            raise ValueError(f"Incompatible {field}, expected {unit}")
    dates = data.record_date
    if (not types.is_datetime64_any_dtype(dates) or dates.dt.tz is not None
            or dates.isna().any() or not dates.eq(dates.dt.normalize()).all()):
        raise ValueError("record_date requires timezone-free calendar dates at midnight")
    for field in _VALUES:
        values = data[field]
        if not (types.is_integer_dtype(values) or types.is_float_dtype(values)):
            raise ValueError(f"{field} must be numeric")
        if np.isinf(values).any() or values.lt(0).any():
            raise ValueError(f"{field} must be finite and nonnegative when present")
    if data.duplicated([*SERIES, "record_date"]).any():
        raise ValueError("Duplicate observation key")
    return data.astype(_DTYPES).sort_values([*SERIES, "record_date"], ignore_index=True)


def dataset_coverage(frame: pd.DataFrame) -> dict:
    """Count observations and full market identities without pooling prices."""
    data = _observations(frame)
    warnings = int(data.quality_flag.ne("ok").sum())
    return {
        "observations": len(data),
        "markets": len(data[MARKET].drop_duplicates()),
        "districts": len(data[["state", "district"]].drop_duplicates()),
        "commodities": data.commodity.nunique(),
        "reporting_dates": data.record_date.nunique(),
        "first_date": data.record_date.min(),
        "last_date": data.record_date.max(),
        "warning_count": warnings,
        "warning_pct": 100 * warnings / len(data) if len(data) else np.nan,
    }


def _summary(data: pd.DataFrame) -> pd.DataFrame:
    groups = data.assign(
        warning=data.quality_flag.ne("ok"), zero=data.arrival_quantity.eq(0),
    ).groupby(ARRIVAL_SERIES, observed=True)
    stats = groups.agg(
        observations=("record_date", "size"), first_date=("record_date", "min"),
        last_date=("record_date", "max"), warning_count=("warning", "sum"),
        price_count=("modal_price", "count"), mean_modal_price=("modal_price", "mean"),
        median_modal_price=("modal_price", "median"), min_modal_price=("modal_price", "min"),
        max_modal_price=("modal_price", "max"), std_modal_price=("modal_price", "std"),
        arrival_count=("arrival_quantity", "count"), mean_arrival=("arrival_quantity", "mean"),
        median_arrival=("arrival_quantity", "median"), min_arrival=("arrival_quantity", "min"),
        max_arrival=("arrival_quantity", "max"), zero_arrivals=("zero", "sum"),
    )
    stats["warning_pct"] = 100 * stats.warning_count / stats.observations
    stats["q1_modal_price"] = groups.modal_price.quantile(.25, interpolation="linear")
    stats["q3_modal_price"] = groups.modal_price.quantile(.75, interpolation="linear")
    stats["iqr_modal_price"] = stats.q3_modal_price - stats.q1_modal_price
    return stats.reset_index()


def series_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per comparable series. Standard deviation uses n − 1."""
    return _summary(_observations(frame))


def daily_prices(frame: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Reported prices, backward changes and full trailing windows including today."""
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    data = _observations(frame)[[*SERIES, "record_date", "modal_price", "quality_flag"]]
    groups = data.groupby(SERIES, observed=True, sort=False)
    previous = groups.modal_price.shift()
    data["gap_days"] = groups.record_date.diff().dt.days.astype("Int64")
    data["price_change"] = data.modal_price - previous
    data["absolute_change"] = data.price_change.abs()
    data["percentage_change"] = 100 * data.price_change / previous.mask(previous.eq(0))
    if data.empty:
        return data.assign(rolling_mean=np.nan, rolling_median=np.nan)
    # Group rolling output carries the original row number as the last index level.
    rolling = groups.modal_price.rolling(window, min_periods=window)
    for name, values in (("rolling_mean", rolling.mean()), ("rolling_median", rolling.median())):
        data[name] = values.droplevel(SERIES)
    return data


def period_prices(frame: pd.DataFrame, frequency: str = "monthly") -> pd.DataFrame:
    """Aggregate observed rows by Monday–Sunday week or calendar month, labelled by start."""
    rules = {"weekly": "W-SUN", "monthly": "M"}
    if frequency not in rules:
        raise ValueError("frequency must be weekly or monthly")
    data = _observations(frame)
    data["period_start"] = data.record_date.dt.to_period(rules[frequency]).dt.start_time
    return data.groupby([*SERIES, "period_start"], observed=True, as_index=False).agg(
        observations=("record_date", "size"), price_count=("modal_price", "count"),
        mean_modal_price=("modal_price", "mean"), median_modal_price=("modal_price", "median"),
    )


def daily_arrivals(frame: pd.DataFrame) -> pd.DataFrame:
    """Observed quantities in date order within each series, including reported zeros."""
    return _observations(frame)[[*ARRIVAL_SERIES, "record_date", "arrival_quantity", "quality_flag"]]


def monthly_arrivals(frame: pd.DataFrame) -> pd.DataFrame:
    """Sum reported quantities independently, leaving all-missing totals undefined."""
    data = _observations(frame)
    data["period_start"] = data.record_date.dt.to_period("M").dt.start_time
    groups = data.groupby([*ARRIVAL_SERIES, "period_start"], observed=True)
    totals = groups.agg(observations=("record_date", "size"), arrival_count=("arrival_quantity", "count"))
    totals["total_arrival"] = groups.arrival_quantity.sum(min_count=1)
    return totals.reset_index()


def arrival_price_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Return complete, contemporaneous price and quantity pairs for each series."""
    data = _observations(frame).dropna(subset=_VALUES)
    return data[[*ARRIVAL_SERIES, "record_date", *_VALUES, "quality_flag"]].reset_index(drop=True)


def _correlations(data: pd.DataFrame, min_pairs: int) -> pd.DataFrame:
    if type(min_pairs) is not int or min_pairs < 2:
        raise ValueError("min_pairs must be an integer of at least two")
    rows = []
    for key, group in data.groupby(ARRIVAL_SERIES, observed=True):
        pairs = group[_VALUES].dropna()
        price, arrival = pairs.modal_price.tolist(), pairs.arrival_quantity.tolist()
        pearson = spearman = np.nan
        if len(pairs) < min_pairs:
            status = "insufficient_pairs"
        elif min(price) == max(price) or min(arrival) == max(arrival):
            status = "constant_input"
        else:
            status = "ok"
            pearson = correlation(price, arrival)
            spearman = correlation(price, arrival, method="ranked")
        rows.append((*key, len(pairs), pearson, spearman, status))
    columns = [*ARRIVAL_SERIES, "pair_count", "pearson", "spearman", "status"]
    return pd.DataFrame(rows, columns=columns).astype(
        {**dict.fromkeys(ARRIVAL_SERIES, "string"), "pair_count": "int64",
         "pearson": "float64", "spearman": "float64", "status": "string"}
    )


def arrival_correlations(frame: pd.DataFrame, min_pairs: int = 10) -> pd.DataFrame:
    """Pearson and average-rank Spearman coefficients with pair counts and screen status."""
    return _correlations(_observations(frame), min_pairs)


@dataclass
class MarketComparison:
    """Matched market rows, per-market coverage and per-product spread statistics."""

    prices: pd.DataFrame
    coverage: pd.DataFrame
    summary: pd.DataFrame


def _market_list(markets: Sequence[Market]) -> pd.DataFrame:
    if any(not isinstance(m, tuple) or len(m) != 3 or
           any(not isinstance(x, str) or not x.strip() for x in m) for m in markets):
        raise ValueError("Use (state, district, market) tuples")
    if len(markets) < 2 or len(set(markets)) != len(markets):
        raise ValueError("Select at least two distinct markets without repeats")
    if len({m[0] for m in markets}) != 1:
        raise ValueError("All markets must be in the same state")
    return pd.DataFrame(sorted(markets), columns=MARKET, dtype="string")


def _spread_stats(prices: pd.DataFrame) -> pd.DataFrame:
    # One spread per product and date, regardless of the number of tied markets.
    days = prices.drop_duplicates(DAY)
    return days.groupby(COMPARISON, observed=True).agg(
        matched_dates=("record_date", "size"),
        mean_spread=("absolute_spread", "mean"), median_spread=("absolute_spread", "median"),
        mean_percentage_spread=("percentage_spread", "mean"),
        median_percentage_spread=("percentage_spread", "median"),
    )


def _compare(data: pd.DataFrame, selected: pd.DataFrame) -> MarketComparison:
    # Build the grid before alignment so absent markets still count as requested.
    products = data.loc[data.state.eq(selected.state.iloc[0]), COMPARISON].drop_duplicates()
    grid = products.merge(selected, on="state")[SERIES].sort_values(SERIES, ignore_index=True)
    usable = data.dropna(subset=["modal_price"]).merge(selected, on=MARKET, validate="many_to_one")
    prices = usable.loc[
        usable.groupby(DAY, observed=True).modal_price.transform("size").eq(len(selected)),
        [*SERIES, "record_date", "modal_price", "quality_flag"],
    ].sort_values([*DAY, "district", "market"], ignore_index=True)

    groups = prices.groupby(DAY, observed=True)
    low = groups.modal_price.transform("min")
    high = groups.modal_price.transform("max")
    prices["lowest_modal_price"] = low
    prices["highest_modal_price"] = high
    prices["is_lowest"] = prices.modal_price.eq(low)
    prices["is_highest"] = prices.modal_price.eq(high)
    prices["absolute_spread"] = high - low
    prices["percentage_spread"] = 100 * prices.absolute_spread / low.mask(low.eq(0))
    prices["retained_without_warnings"] = prices.assign(
        unflagged=prices.quality_flag.eq("ok")
    ).groupby(DAY, observed=True).unflagged.transform("all")

    before = usable.groupby(SERIES, observed=True).size().rename("reported_dates")
    aligned = prices.groupby(SERIES, observed=True).agg(
        matched_dates=("record_date", "size"), matched_mean=("modal_price", "mean"),
        matched_median=("modal_price", "median"),
    )
    coverage = grid.join(before, on=SERIES).join(aligned, on=SERIES)
    for field in ("reported_dates", "matched_dates"):
        coverage[field] = coverage[field].fillna(0).astype("int64")
    coverage["lost_dates"] = coverage.reported_dates - coverage.matched_dates
    summary = products.sort_values(COMPARISON, ignore_index=True).join(_spread_stats(prices), on=COMPARISON)
    summary["matched_dates"] = summary.matched_dates.fillna(0).astype("int64")
    summary["comparable_observations"] = summary.matched_dates * len(selected)
    return MarketComparison(prices, coverage, summary)


def compare_markets(frame: pd.DataFrame, markets: Sequence[Market]) -> MarketComparison:
    """Align each product on complete dates for every requested (state, district, market)."""
    return _compare(_observations(frame), _market_list(markets))


def _changes(left: pd.DataFrame, right: pd.DataFrame, counts: list[str]) -> pd.DataFrame:
    """Match like-for-like metrics, preserving series that lose all observations."""
    right = right.reindex(left.index)
    right[counts] = right[counts].fillna(0)
    blocks = []
    for metric in left.columns:
        blocks.append(pd.DataFrame({
            "metric": metric, "all": left[metric], "ok_only": right[metric],
            "change": right[metric] - left[metric],
        }))
    return pd.concat(blocks).reset_index()


def _series_metrics(data: pd.DataFrame, min_pairs: int) -> pd.DataFrame:
    stats = _summary(data).set_index(ARRIVAL_SERIES)
    coefficients = _correlations(data, min_pairs).set_index(ARRIVAL_SERIES)
    return stats[["observations", "mean_modal_price", "median_modal_price"]].join(
        coefficients[["pair_count", "pearson", "spearman"]]
    )


def quality_sensitivity(frame: pd.DataFrame, markets: Sequence[Market],
                        min_pairs: int = 10) -> pd.DataFrame:
    """Compare selected series and their complete-date spreads with and without warnings."""
    selected = _market_list(markets)
    data = _observations(frame).merge(selected, on=MARKET, validate="many_to_one")
    clean = data.loc[data.quality_flag.eq("ok")]
    series = _changes(_series_metrics(data, min_pairs), _series_metrics(clean, min_pairs),
                      ["observations", "pair_count"])
    series["scope"] = "series"

    baseline = _compare(data, selected)
    filtered = _compare(clean, selected)
    # Re-align the two runs by actual dates, independently of their headline counts.
    shared = baseline.prices[DAY].drop_duplicates().merge(
        filtered.prices[DAY].drop_duplicates(), on=DAY, validate="one_to_one"
    )

    def spreads(result: MarketComparison) -> pd.DataFrame:
        common_rows = result.prices.merge(shared, on=DAY, validate="many_to_one")
        matched = _spread_stats(common_rows).add_prefix("shared_")
        out = result.summary.set_index(COMPARISON).join(matched)
        out["shared_matched_dates"] = out.shared_matched_dates.fillna(0)
        return out

    comparison = _changes(spreads(baseline), spreads(filtered),
                          ["matched_dates", "comparable_observations", "shared_matched_dates"])
    comparison["scope"] = "market_set"
    comparison["district"] = " | ".join(selected.district)
    comparison["market"] = " | ".join(selected.market)
    # Market spreads have no arrival unit. Keep the nullable series dtype on both sides.
    comparison["arrival_unit"] = pd.Series(index=comparison.index, dtype=series.arrival_unit.dtype)
    columns = ["scope", *ARRIVAL_SERIES, "metric", "all", "ok_only", "change"]
    return pd.concat([series[columns], comparison[columns]], ignore_index=True).sort_values(
        ["commodity", "variety", "grade", "scope", *MARKET, "metric"], ignore_index=True,
    )
