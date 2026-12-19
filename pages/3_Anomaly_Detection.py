"""Inspect historical candidates without truncating detector inputs."""

from hashlib import sha256

import streamlit as st

from src import app_services as service
from src import ui_components as ui
from src import visualization as charts
from src.anomaly_detection import DetectionConfig


def preset(prefix, window, threshold):
    st.session_state[f"{prefix}-window"] = window
    st.session_state[f"{prefix}-threshold"] = threshold


def controls(prefix, include):
    with st.popover("Detector settings", icon=":material/tune:"):
        st.caption("Presets · prior reports / modified Z threshold")
        for name, window, threshold in [("Default", 30, 3.5), ("Sensitive", 20, 3.0), ("Strict", 60, 4.0)]:
            st.button(f"{name}   {window} / {threshold:.1f}", key=f"{prefix}-{name}",
                      on_click=preset, args=(prefix, window, threshold), width="stretch")
        window = st.selectbox("Prior reports", [20, 30, 60], index=1, key=f"{prefix}-window")
        threshold = st.number_input("Modified Z threshold", min_value=.1, value=3.5,
                                    step=.1, key=f"{prefix}-threshold")
        st.caption("Minimum history stays at 20 reports for all settings.")
    return DetectionConfig(window=window, threshold=threshold, include_flagged=include)


def inspector(ranked, prefix, config):
    keys = service.candidate_keys(ranked)
    # A positional event belongs only to this ordered set of full observation keys.
    digest = sha256(repr(keys).encode()).hexdigest()[:16]
    previous = st.session_state.get(f"{prefix}-identity")
    index = keys.index(previous) if previous in keys else 0
    fields = ["candidate_rank", "record_date", "anomaly_direction", "modal_price", "baseline_median",
              "price_deviation", "percentage_deviation", "modified_z_score", "quality_flag",
              "lower_threshold_price", "upper_threshold_price", "commodity", "market"]
    st.caption("Ranked by absolute modified Z. Select a row for details or clear it to choose by date.")
    event = ui.table(ranked[fields], "Ranked candidates including signed deviations and quality warnings.",
                     key=f"{prefix}-ranked-{digest}", on_select="rerun", selection_mode="single-row",
                     selection_default={"selection": {"rows": [index]}}, height=310, threshold=config.threshold)
    rows = event.selection.rows
    if rows and 0 <= rows[0] < len(keys):
        identity = keys[rows[0]]
    else:
        identity = st.selectbox("Candidate by reporting date", keys, index=index,
                                format_func=lambda k: f"{k[-1]:%d %b %Y} · {k[2]}",
                                key=f"{prefix}-date-{digest}")
    st.session_state[f"{prefix}-identity"] = identity
    row = service.candidate(ranked, identity)
    tone = "gold" if row.anomaly_direction == "high" else "blue"
    with st.container(gap=None):
        st.subheader(f"{ui.DIRECTIONS[row.anomaly_direction]} · {row.record_date:%d %b %Y} · Rank {row.candidate_rank:,}",
                     icon=":material/manage_search:", anchor=False)
        ui.metrics("explanation", [
            ("Observed price", ui.money(row.modal_price), "Per quintal", "green"),
            ("Baseline median", ui.money(row.baseline_median), f"{row.history_count:,} prior reports", "green"),
            ("Deviation", ui.percent(row.percentage_deviation, signed=True),
             ui.money(row.price_deviation, signed=True) + "/quintal", tone),
            ("Modified Z", ui.score(row.modified_z_score, config.threshold), f"Threshold ±{config.threshold:g}", tone),
        ])
    if row.quality_flag != "ok":
        st.warning(f"{ui.quality(row.quality_flag)} ({row.quality_flag}). Verify the original row separately.",
                   title="Source quality warning")
    with st.expander("Explanation, baseline and source", icon=":material/description:"):
        st.write(row.explanation)
        st.caption(f"Baseline from {ui.dates(row.baseline_start_date, row.baseline_end_date)} · "
                   f"{row.baseline_span_days} calendar days between endpoints · "
                   f"{row.gap_days} {'day' if row.gap_days == 1 else 'days'} since previous report")
        st.caption(f"MAD {ui.money(row.baseline_mad)} · Lower limit {ui.money(row.lower_threshold_price)} · "
                   f"Upper limit {ui.money(row.upper_threshold_price)} per quintal")
        st.caption(f":material/description: {row.source_reference} · original line {row.source_row}")


source, selection, period, include, prefix = ui.series_context(
    "explorer", "Anomaly Explorer", "Review unusual modal prices against earlier reports for the same market and product.")
with st.container(gap=None):
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container():
            st.subheader(ui.market_label(selection.markets[0]), icon=":material/troubleshoot:", anchor=False)
        config = controls(prefix, include)
    st.caption(f"Up to {config.window} prior reports · minimum {config.min_history} · threshold ±{config.threshold:g} · "
               "Dates preserve history. Warning exclusions apply before scoring.")
    direction_key = f"{prefix}-direction"
    direction = st.session_state.get(direction_key, "All")
    shown, summary, ranked = service.screen(source, selection, config, period, direction)
    if shown.empty:
        ui.empty("No included reports in this period")
        st.stop()
    ui.screening_metrics(summary)

note = "Small positive MAD can produce a large score. A candidate does not establish a cause."
if shown.lower_threshold_price.lt(0).any():
    note += " The price axis stops at zero. Calculated limits can be negative and remain unchanged."
ui.chart("Observed prices and historical limits", charts.anomalies(shown, config),
         "Modal prices against earlier medians and valid limits, with high, low and unscored markers.",
         "anomalies", "monitoring", note)
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container():
        st.subheader(f"Ranked candidates ({len(ranked):,})", icon=":material/format_list_numbered:", anchor=False)
    st.selectbox("Candidate direction", ["All", "High", "Low"], key=direction_key, width=170,
                 help="Filters the table and CSV only. The chart and rates include both directions.")
    if not ranked.empty:
        ui.download(ranked, "anomaly-candidates")
if ranked.empty:
    if summary.scored == 0:
        ui.empty("No scores available", "Try a later interval or a series with at least 20 prior reports and nonzero MAD.")
    else:
        ui.empty("No candidates match", "Select both directions, widen the display dates or review the threshold.")
else:
    inspector(ranked, prefix, config)
