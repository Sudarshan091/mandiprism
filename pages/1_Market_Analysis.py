"""Descriptive analysis of a single comparable product and market."""

import pandas as pd
import streamlit as st

from src import app_services as service
from src import ui_components as ui
from src import visualization as charts

source, selection, period, include, prefix = ui.series_context(
    "analysis", "Market Analysis", "Explore reported prices, arrivals and their relationship in one market.")
result = service.analysis(source, selection, period, include)
if result is None:
    ui.empty("No reports for this market and period")
    st.stop()

stats = result["summary"]
count = "1 modal price" if stats.price_count == 1 else f"{stats.price_count:,} modal prices"
reports = "Of 1 report" if stats.observations == 1 else f"Of {stats.observations:,} reports"
with st.container(gap=None):
    st.subheader(ui.market_label(selection.markets[0]), icon=":material/storefront:", anchor=False)
    st.caption(f"Reports from {ui.dates(stats.first_date, stats.last_date)} · "
               "Prices in ₹/quintal · Each report has equal weight. Missing dates remain unfilled.")
    ui.metrics("series", [
        ("Reports", f"{stats.observations:,}", "Market in view", "green"),
        ("Mean price", ui.money(stats.mean_modal_price), count, "green"),
        ("Median price", ui.money(stats.median_modal_price), count, "green"),
        ("Source warnings", f"{stats.warning_count:,}", reports, "gold"),
        ("Lowest modal", ui.money(stats.min_modal_price), count, "blue"),
        ("Highest modal", ui.money(stats.max_modal_price), count, "gold"),
        ("Sample SD", ui.money(stats.std_modal_price), f"n = {stats.price_count:,} · n − 1", "grey"),
        ("Arrival reports", f"{stats.arrival_count:,}", reports, "green"),
    ])
trend, aggregate, arrivals = st.tabs(["Price Trends", "Weekly & Monthly", "Arrivals & Correlation"],
                                     on_change="rerun", key=f"{prefix}-tabs")
if trend.open:
    with trend:
        show = st.toggle("Show reported minimum and maximum", key=f"{prefix}-range",
                         help="Extreme source values can stretch the price axis.")
        ui.chart("Modal price history", charts.prices(result["daily"], show),
                 "Reported modal prices with a trailing mean and source warning markers.", "daily",
                 note="The mean includes the current and six previous reports in view. Lines link reports only.")
        with st.expander("Inspect source observations", icon=":material/table_view:"):
            frame = result["rows"]
            ui.table(frame[["record_date", "modal_price", "min_price", "max_price", "arrival_quantity",
                            "quality_flag", "source_reference", "source_row"]], "Reports and source lines.")
            ui.download(frame, "market-reports")
if aggregate.open:
    with aggregate:
        st.caption("Weeks run Monday to Sunday. Edge periods can be partial. Hover for report counts.")
        for label, field in [("Week", "weekly"), ("Month", "monthly")]:
            frame = result[field]
            ui.chart(f"{field.capitalize()} mean prices", charts.periods(frame, label),
                     f"Arithmetic mean price per {label.lower()} with report count.", field, "calendar_month")
            with st.expander(f"{field.capitalize()} prices and counts"):
                ui.table(frame[["period_start", "observations", "mean_modal_price", "median_modal_price"]],
                         f"Reported {field} counts, means and medians.")
                ui.download(frame, field)
if arrivals.open:
    with arrivals:
        corr = result["correlation"]
        paired = f"{corr.pair_count:,} pairs"
        ui.metrics("correlations", [
            ("Paired reports", f"{corr.pair_count:,}", reports, "green"),
            *[(name, ui.NA if pd.isna(value) else f"{value:.3f}", paired, "green")
              for name, value in (("Pearson", corr.pearson), ("Spearman", corr.spearman))],
        ], 3)
        if corr.status != "ok":
            reason = "Fewer than ten pairs" if corr.status == "insufficient_pairs" else "A constant input"
            ui.empty(f"{reason} prevents correlation estimates", "Select more dates or try a different series.")
        st.caption("These associations cannot establish causation. Missing reports imply neither zero arrivals nor closure.")
        ui.chart("Monthly arrival totals", charts.arrivals(result["arrivals"]),
                 "Sum of reported metric tonnes for each calendar month.", "arrivals", "local_shipping")
        ui.chart("Price and arrivals", charts.relationship(result["pairs"]),
                 "Same-day modal price versus reported quantity for each paired report.", "pairs", "scatter_plot")
        ui.download(result["arrivals"], "monthly-arrivals")
