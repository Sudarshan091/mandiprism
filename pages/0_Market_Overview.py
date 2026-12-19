"""Complete historical snapshot plus a clearly scoped primary-market comparison."""

import streamlit as st

from src import app_services as service
from src import ui_components as ui
from src import visualization as charts

source, meta, options, prefix = ui.context("overview")
period = ui.full_period(meta)
ui.header("Market Overview", "Explore the complete historical snapshot. Prices and arrivals are not live.",
          prefix, meta["markets"], period)
with st.spinner("Summarising reports and screening historical prices…"):
    overview = service.overview(source)
coverage, summary = overview["coverage"], overview["summary"]
total = f"{coverage['observations']:,}"
ui.metrics("coverage", [
    ("Observations", total, f"{coverage['reporting_dates']:,} reporting dates", "green"),
    ("Markets", str(coverage["markets"]), f"{coverage['districts']} districts", "green"),
    ("Commodities", str(coverage["commodities"]), "All varieties and grades", "green"),
    ("Source warnings", f"{coverage['warning_count']:,}", f"Of {total} reports", "gold"),
])
if summary.scored:
    st.text(f"Screening flagged {summary.candidates:,.0f} of {summary.scored:,.0f} scored reports "
            f"({ui.percent(summary.candidate_rate_pct)}) for review. "
            f"{summary.unscored:,.0f} reports remained unscored.")
else:
    st.text("No reports could be scored. Check the history and MAD breakdown below.")

choices = []
for crop, variety in service.VARIETIES.items():
    available = service.available_markets(options, crop, variety, "FAQ")
    if set(service.PRIMARY).issubset(available):
        choices.append(crop)
if choices:
    with st.sidebar:
        st.subheader("Market highlight", icon=":material/compare_arrows:", anchor=False)
        crop = st.selectbox("Highlight commodity", choices, key=f"{prefix}-highlight")
        st.caption("Only the three-market chart changes. Snapshot totals cover all products.")
    product = service.Selection(crop, service.VARIETIES[crop], "FAQ", service.PRIMARY)
    comparison = service.comparison(source, product, period, True)
    if not comparison.prices.empty:
        stats = comparison.summary.iloc[0]
        ui.chart(f"{crop} / {product.variety} / FAQ", charts.matched(comparison.prices),
                 "Bhopal, Indore and Ujjain modal prices on dates reported at all three APMCs.",
                 "primary", "compare_arrows",
                 f"Across {stats.matched_dates:,} common dates, the average high–low spread was "
                 f"{ui.money(stats.mean_spread)}/quintal ({ui.percent(stats.mean_percentage_spread)} "
                 "relative to the daily low).")
    else:
        ui.empty("No common dates at the three primary markets", "Try a different highlight commodity.")
else:
    ui.empty("Primary series unavailable", "Choose other markets in Market Comparison.")

st.subheader("Statistical screening", icon=":material/troubleshoot:", anchor=False)
st.caption("All products · up to 30 prior reports per series · minimum 20 · modified Z beyond ±3.5")
ui.screening_metrics(summary)
left, right = st.columns(2)
with left:
    ui.chart("Screening outcomes", charts.outcomes(summary),
             "Counts by direction, within threshold and each unscored reason.", "outcomes", "rule")
with right:
    ui.chart("District coverage", charts.counts(overview["districts"]),
             "Reports by district across all markets.", "districts", "location_on")
crops = overview["crops"].sort_values("included", ascending=False)
leading = crops.iloc[0]
st.subheader("Commodity coverage", icon=":material/grass:", anchor=False)
st.caption(f"{leading.commodity} accounts for {leading.included:,} of {total} reports. "
           "Candidate rates use scored reports for each commodity. Candidates require review.")
ui.table(crops[["commodity", "included", "warnings", "scored", "unscored", "candidates",
                "coverage_pct", "candidate_rate_pct"]], "Observation and classification counts by crop.")
