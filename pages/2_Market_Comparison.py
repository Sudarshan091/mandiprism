"""Matched-date comparison of a single product across distinct markets."""

import streamlit as st

from src import app_services as service
from src import ui_components as ui
from src import visualization as charts

source, selection, period, include, prefix = ui.series_context(
    "comparison", "Market Comparison",
    "Compare one product on dates when every selected market reported a modal price.", multiple=True)
result = service.comparison(source, selection, period, include)
if result.prices.empty:
    ui.empty("No common reporting dates",
             "Keep two well-covered markets, widen the dates or try FAQ grade. All selected markets are required.")
else:
    stats = result.summary.iloc[0]
    days = f"{stats.matched_dates:,} dates"
    ui.metrics("comparison", [
        ("Common dates", f"{stats.matched_dates:,}", f"All {len(selection.markets)} markets", "green"),
        ("Matched reports", f"{stats.comparable_observations:,}", f"{days} × {len(selection.markets)} markets", "green"),
        ("Mean spread", ui.money(stats.mean_spread), f"Per quintal · {days}", "gold"),
        ("Median spread", ui.money(stats.median_spread), f"Per quintal · {days}", "gold"),
        ("Mean spread (%)", ui.percent(stats.mean_percentage_spread), f"Daily low · {days}", "blue"),
        ("Median spread (%)", ui.percent(stats.median_percentage_spread), f"Daily low · {days}", "blue"),
    ], 3)
    st.caption("Spread equals the highest minus the lowest price. Percentages use that date’s lowest price. "
               "Spreads exclude transport, fees and trading conditions. They imply no profit or selling recommendation.")
    trend, spread, rows = st.tabs(["Matched Prices", "Daily Spreads", "Comparable Reports"],
                                  key=f"{prefix}-tabs", on_change="rerun")
    if trend.open:
        with trend:
            ui.chart("Modal prices on common dates", charts.matched(result.prices),
                     "Market price series aligned on common reporting dates.", "matched", "compare_arrows")
    if spread.open:
        with spread:
            ui.chart("Daily price spread", charts.spreads(result.prices),
                     "Difference between the highest and lowest prices per common date.", "spread")
    if rows.open:
        with rows:
            st.caption("All markets sharing an extreme are marked. A report can be both highest and lowest.")
            ui.table(result.prices[["record_date", "market", "district", "modal_price", "is_highest",
                                    "is_lowest", "absolute_spread", "percentage_spread", "quality_flag"]],
                     "All matched observations with tied extremes and daily spreads.")
            ui.download(result.prices, "matched-prices")

if not result.coverage.empty:
    st.subheader("Reporting coverage", icon=":material/calendar_month:", anchor=False)
    st.caption("Lost dates lack a price at another selected market. Mean and median use matched dates only (₹/quintal).")
    ui.table(result.coverage[["market", "district", "reported_dates", "matched_dates", "lost_dates",
                              "matched_mean", "matched_median"]], "Before and after alignment by market.")
    ui.download(result.coverage, "reporting-coverage")
