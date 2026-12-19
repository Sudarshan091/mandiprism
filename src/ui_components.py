"""Shared native Streamlit controls, cards and display formats."""

from datetime import date
from functools import partial
from hashlib import sha256

import pandas as pd
import streamlit as st
from pandas.io.formats.style import Styler

from src import app_services as service
from src import visualization as charts
from src.presentation import DIRECTIONS, NA, market_label, money, percent, quality, score

PRODUCT_NAME = "MandiPrism"
TAGLINE = "See beyond market prices."
DESCRIPTOR = "Explainable Agricultural Market Intelligence"
ACADEMIC_TITLE = f"{DESCRIPTOR} and Price Anomaly Detection System for Madhya Pradesh"
NO_RECORDS = "Try a wider date range, another market or include quality warnings."


def dates(first, last):
    return f"{pd.Timestamp(first):%d %b %Y} – {pd.Timestamp(last):%d %b %Y}"


def style():
    # Only app-assigned container keys. Native theme handles layout and typography.
    st.html("""<style>
    [class*="st-key-kpi-"] {
      border-left: 3px solid #36785b; padding-left: .65rem;
      font-variant-numeric: tabular-nums;
    }
    [class*="st-key-kpi-gold-"] {border-left-color: #bf831c}
    [class*="st-key-kpi-blue-"] {border-left-color: #205da3}
    [class*="st-key-kpi-grey-"] {border-left-color: #788783}
    [class*="st-key-panel-"] {background: #ffffff}
    .st-key-panel-series, .st-key-panel-screening, .st-key-panel-explanation {
      padding-block: .55rem;
    }
    </style>""")


def footer():
    with st.sidebar:
        st.divider()
        st.caption(":material/storage: Read-only SQLite snapshot")
        with st.expander("Project details", icon=":material/school:"):
            st.title(PRODUCT_NAME, anchor=False)
            st.caption(DESCRIPTOR)
            st.markdown(f"**Academic title**  \n{ACADEMIC_TITLE}")


def empty(reason, suggestion=NO_RECORDS):
    with st.container(border=True):
        st.subheader(reason, icon=":material/search_off:", anchor=False)
        st.caption(suggestion)


def _reset():
    st.session_state.generation += 1


def context(page):
    source = service.snapshot()
    meta, options = service.catalog(source)
    if options.empty:
        empty("This snapshot contains no reports", "Build a populated database with python scripts/build_database.py.")
        st.stop()
    st.session_state.setdefault("generation", 0)
    stamp = sha256(repr(source).encode()).hexdigest()[:12]
    prefix = f"{page}-{st.session_state.generation}-{stamp}"
    return source, meta, options, prefix


def header(title, purpose, prefix, markets, period, included=True, product="All products"):
    with st.container(gap="xxsmall"):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.caption(f"**{PRODUCT_NAME}** / Madhya Pradesh · {TAGLINE}")
                st.header(title, anchor=False)
            st.button("Reset to Defaults", icon=":material/restart_alt:", key=f"{prefix}-reset",
                      on_click=_reset, width="content")
        st.text(purpose)
        interval = dates(period.start, period.end) if period else "Choose both dates"
        flag = "Warnings included" if included else "Warnings excluded"
        unit = "market" if markets == 1 else "markets"
        st.caption(f":green-badge[{product}]  :gray-badge[{markets} {unit}]  "
                   f":gray-badge[{interval}]  :orange-badge[{flag}]")


def full_period(meta):
    return service.Period(meta["first_date"], meta["last_date"])


def _choice(label, values, preferred, key):
    options = sorted(values.unique())
    default = options.index(preferred) if preferred in options else 0
    return st.selectbox(label, options, index=default, key=key)


def filters(options, meta, prefix, *, multiple=False):
    """Scope each dependent widget to its parent choices, including valid shared labels."""
    with st.sidebar:
        st.subheader("Filters", icon=":material/tune:", anchor=False)
        crop = _choice("Commodity", options.commodity, "Soybean", f"{prefix}-commodity")
        varieties = options.loc[options.commodity.eq(crop)]
        variety = _choice("Variety", varieties.variety, service.VARIETIES.get(crop),
                          f"{prefix}-{crop}-variety")
        grades = varieties.loc[varieties.variety.eq(variety)]
        grade = _choice("Grade", grades.grade, "FAQ", f"{prefix}-{crop}-{variety}-grade")
        product = f"{prefix}-{crop}-{variety}-{grade}"
        districts = sorted(grades.loc[grades.grade.eq(grade), "district"].unique())
        district = st.selectbox("District", ["All districts", *districts], key=f"{product}-district")
        markets = service.available_markets(options, crop, variety, grade,
                                            None if district == "All districts" else district)
        label = partial(market_label, peers=markets)
        preferred = [m for m in service.PRIMARY if m in markets]
        key = f"{product}-{district}-market"
        if multiple:
            selected = st.multiselect("Markets (2–5)", markets, default=preferred if len(preferred) >= 2
                                      else list(markets[:min(3, len(markets))]),
                                      format_func=label, max_selections=5, key=key)
        else:
            index = markets.index(preferred[0]) if preferred else 0
            selected = [st.selectbox("Market", markets, index=index, format_func=label, key=key)]
        for market in selected:
            if len(label(market)) > 28:
                st.caption(label(market))
        bounds = (date.fromisoformat(meta["first_date"]), date.fromisoformat(meta["last_date"]))
        interval = st.date_input("Display dates", bounds, min_value=bounds[0], max_value=bounds[1],
                                 format="DD/MM/YYYY", key=f"{prefix}-period")
        include = st.toggle("Include quality warnings", value=True, key=f"{prefix}-warnings")
    period = service.Period(*(day.isoformat() for day in interval)) if interval and len(interval) == 2 else None
    return service.Selection(crop, variety, grade, tuple(selected)), period, include


def series_context(page, title, purpose, *, multiple=False):
    source, meta, options, prefix = context(page)
    selection, period, include = filters(options, meta, prefix, multiple=multiple)
    header(title, purpose, prefix, len(selection.markets), period, include,
           f"{selection.commodity} / {selection.variety} / {selection.grade}")
    if not period:
        empty("The date range is incomplete", "Select both a start and an end date in the sidebar.")
        st.stop()
    if multiple and len(selection.markets) < 2:
        empty("Choose at least two markets", "Try All districts or another variety and grade.")
        st.stop()
    return source, selection, period, include, prefix


def metrics(key, items, columns=4):
    # Let a longer value wrap the grid before Streamlit truncates the value.
    minimum = 160 if any(len(value) > 10 for _, value, _, _ in items) else 136
    with st.container(border=True, key=f"panel-{key}"):
        with st.grid(columns, min_column_width=minimum, gap=("xsmall", 5)):
            for i, (label, value, denominator, tone) in enumerate(items):
                with st.container(key=f"kpi-{tone}-{key}-{i}", gap=None):
                    st.metric(label, value)
                    st.caption(denominator)


def screening_metrics(result):
    included = f"{result.included:,.0f} included"
    scored = f"{result.scored:,.0f} scored"
    metrics("screening", [
        ("Included", f"{result.included:,.0f}", "Selected reports", "green"),
        ("Scored", f"{result.scored:,.0f}", f"Of {included}", "green"),
        ("Unscored", f"{result.unscored:,.0f}", f"Of {included}", "grey"),
        ("Scoring coverage", percent(result.coverage_pct), f"Scored / {included}", "green"),
        ("High candidates", f"{result.high:,.0f}", f"Of {scored}", "gold"),
        ("Low candidates", f"{result.low:,.0f}", f"Of {scored}", "blue"),
        ("All candidates", f"{result.candidates:,.0f}", f"Of {scored}", "gold"),
        ("Candidate rate", percent(result.candidate_rate_pct), f"Candidates / {scored}", "gold"),
    ])
    st.caption(f"Unscored reports include {result.insufficient_history:,.0f} with insufficient history "
               f"and {result.zero_mad:,.0f} with zero MAD. Neither group has a classification.")


def chart(title, figure, alt, key, icon="monitoring", note=None):
    with st.container(border=True, key=f"panel-{key}", gap=None):
        st.subheader(title, icon=f":material/{icon}:", anchor=False)
        if note:
            st.caption(note)
        if figure.data:
            st.plotly_chart(figure, theme=None, config=charts.CONFIG, key=key, alt=alt)
        else:
            empty("No measurements to plot")


_PRICES = {
    "modal_price", "baseline_median", "absolute_spread", "min_price", "max_price",
    "matched_median", "matched_mean", "mean_modal_price", "median_modal_price",
    "lower_threshold_price", "upper_threshold_price",
}
_LABELS = {
    "candidate_rank": "Rank", "record_date": "Date", "anomaly_direction": "Direction",
    "modal_price": "Modal price", "baseline_median": "Median", "price_deviation": "Change",
    "percentage_deviation": "Deviation", "modified_z_score": "Modified Z",
    "quality_flag": "Source quality", "lower_threshold_price": "Lower limit",
    "upper_threshold_price": "Upper limit",
}


def styled_table(frame, threshold):
    """Use display values only. Streamlit sorts the underlying Arrow numbers."""
    formats = {
        "price_deviation": partial(money, signed=True),
        "percentage_deviation": partial(percent, signed=True),
        "modified_z_score": partial(score, threshold=threshold),
        "anomaly_direction": DIRECTIONS.__getitem__,
        "quality_flag": quality,
        "warning": quality,
        "arrival_quantity": "{:,.2f}",
    }
    config = {}
    for field, dtype in frame.dtypes.items():
        name = _LABELS.get(field, field.replace("_", " ").capitalize())
        config[field] = name
        if field in _PRICES:
            formats[field] = money
        elif field.endswith("_date") or field == "period_start":
            config[field] = st.column_config.DateColumn(name, format="DD MMM YYYY")
            formats[field] = "{:%d %b %Y}"
        elif field.endswith("_pct") or field == "percentage_spread":
            config[field] = name.removesuffix(" pct")
            formats[field] = percent
        elif field == "threshold":
            formats[field] = "{:g}"
        elif pd.api.types.is_integer_dtype(dtype):
            formats.setdefault(field, "{:,}")
    return Styler(frame).format(formats, na_rep=NA), config


def table(frame, alt, *, threshold=None, **kwargs):
    styled, config = styled_table(frame, threshold)
    return st.dataframe(styled, hide_index=True, column_config=config,
                        alt=alt, placeholder=NA, **kwargs)


def download(frame, name):
    st.download_button("Download Filtered CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{name}.csv", mime="text/csv", icon=":material/download:",
                       key=f"download-{name}", on_click="ignore")
