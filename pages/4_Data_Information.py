"""Data provenance, quality flags and interpretation of the statistical screen."""

import pandas as pd
import streamlit as st

from src import app_services as service
from src import ui_components as ui


def coverage_tab(coverage, by_market, files, prefix):
    ui.metrics("metadata", [
        ("Accepted reports", f"{coverage['observations']:,}", "SQLite snapshot", "green"),
        ("Markets", str(coverage["markets"]), f"{coverage['districts']} districts", "green"),
        ("Commodities", str(coverage["commodities"]), "All reports", "green"),
        ("Quality warnings", f"{coverage['warning_count']:,}", "Accepted rows flagged", "gold"),
    ])
    st.subheader("Source reports", icon=":material/source:", anchor=False)
    st.write("Historical reports published with project owner approval. Downloads reflect the displayed scope.")
    ui.table(files, "Accepted reports per original source file in this database.")
    try:
        raw, accepted, rejected = service.preparation_counts(files)
    except (OSError, ValueError) as exc:
        st.warning(f"Raw counts unavailable. {exc} Check data/metadata/data_audit.json against the snapshot.")
    else:
        st.caption(f"Preparation audit · {raw:,} raw rows · {accepted:,} accepted · {rejected:,} rejected. "
                   "SQLite contains only accepted reports. Source names and accepted counts match the audit.")
    st.subheader("Market reporting", icon=":material/storefront:", anchor=False)
    crop = st.selectbox("Coverage commodity", ["All", *sorted(by_market.commodity.unique())],
                        key=f"{prefix}-coverage")
    if crop != "All":
        by_market = by_market.loc[by_market.commodity.eq(crop)]
    ui.table(by_market, "Report counts and historical coverage per commodity and market.")
    ui.download(by_market, "market-coverage")
    with st.expander("Data dictionary", icon=":material/dictionary:"):
        descriptions = {
            "state, district, market": "Complete reporting market identity, including the APMC suffix.",
            "commodity_group, commodity": "Source group and normalized crop name.",
            "variety, grade": "Exact product labels, including Soyabeen and FAQ.",
            "record_date": "Reported arrival date, stored as YYYY-MM-DD.",
            "min_price, modal_price, max_price": "Reported price endpoints and modal price.",
            "price_unit": "Rs./Quintal (₹ per quintal).",
            "arrival_quantity, arrival_unit": "Reported quantity in metric tonnes, including reported zeros.",
            "source_reference, source_row": "Original filename and one-based starting line including headers.",
            "quality_flag": "ok or review codes separated by a vertical bar.",
        }
        ui.table(pd.DataFrame(descriptions.items(), columns=["Fields", "Meaning"]), "Observation field definitions.")


def quality_tab(warnings, counts, prefix):
    st.subheader("Source checks", icon=":material/fact_check:", anchor=False)
    st.write("Preparation checks the schema, required fields, dates, units, price order, positive modal price "
             "and nonnegative arrivals. It normalizes whitespace and Soyabean to Soybean, keeps one exact "
             "duplicate and rejects conflicting duplicates. Reported values remain unfilled.")
    st.caption("Minimum below one tenth of modal, maximum above ten times modal, and zero arrivals trigger "
               "separate review codes. A row can carry several codes. A warning alone cannot establish an anomaly.")
    if warnings.empty:
        ui.empty("No quality warnings", "Review accepted market counts in Coverage.")
        return
    ui.table(counts.rename_axis("warning").reset_index(name="reports"), "Reports carrying each warning.")
    code = st.selectbox("Warning code", ["All", *counts.index], key=f"{prefix}-code")
    if code != "All":
        warnings = warnings.loc[warnings.quality_flag.str.split("|", regex=False).map(lambda codes: code in codes)]
    ui.table(warnings[["record_date", "market", "district", "commodity", "variety", "grade", "quality_flag",
                       "min_price", "modal_price", "max_price", "arrival_quantity", "source_reference", "source_row"]],
             "Flagged reports including source lines, prices in rupees per quintal and arrivals in metric tonnes.")
    st.caption("Prices in ₹/quintal · arrivals in metric tonnes")
    ui.download(warnings, "quality-warnings")


def formula_tab(source):
    with st.container(border=True):
        st.subheader("Historical modified Z-score", icon=":material/functions:", anchor=False)
        st.write("For each market and product, take up to 30 earlier reports, excluding today. "
                 "The rolling median m is the middle price of this history H. MAD measures "
                 "the median absolute distance from that same median.")
        st.latex(r"m=\mathrm{median}(H)\qquad \mathrm{MAD}=\mathrm{median}(|H-m|)\qquad "
                 r"Z=0.6745\,\frac{x-m}{\mathrm{MAD}}")
        st.write("The current modal price x is high above +3.5 and low below −3.5 on the Z scale. "
                 "Equality remains within limits. Fewer than 20 prior reports or zero MAD leave the "
                 "observation unscored. The default includes warnings. Exclusions precede window construction.")
    st.subheader("Parameter sensitivity", icon=":material/tune:", anchor=False)
    st.caption("Six one-factor runs on the complete database, independent of Explorer filters. "
               "Coverage uses included reports. Candidate rate uses scored reports. Settings are not proven optimal.")
    with st.spinner("Running six scenarios…"):
        runs = service.sensitivity(source)
    ui.table(runs[["scenario", "window", "threshold", "include_flagged", "included", "scored", "candidates",
                   "coverage_pct", "candidate_rate_pct"]], "Scoring coverage and candidate rate across six scenarios.")
    ui.download(runs, "full-snapshot-sensitivity")


source, meta, options, prefix = ui.context("methods")
ui.header("Data & Methodology", "Trace reports to their sources and understand the screening rules and limitations.",
          prefix, meta["markets"], ui.full_period(meta))
coverage, by_market, files, warnings, counts = service.audit(source)
scope, quality, formula, limits = st.tabs(
    ["Coverage", "Quality Warnings", "Formula & Sensitivity", "Architecture & Limitations"],
    key=f"{prefix}-tabs", on_change="rerun")
if scope.open:
    with scope:
        coverage_tab(coverage, by_market, files, prefix)
if quality.open:
    with quality:
        quality_tab(warnings, counts, prefix)
if formula.open:
    with formula:
        formula_tab(source)
if limits.open:
    with limits:
        st.subheader("From source to screen", icon=":material/account_tree:", anchor=False)
        st.write("Validated reports → SQLite snapshot → read-only queries → pandas → descriptive "
                 "analytics or historical screening → Plotly and Streamlit. Only the offline builder writes SQLite.")
        st.subheader("Validation", icon=":material/rule:", anchor=False)
        st.write("An independent scalar implementation uses a queue of earlier reports and Python medians "
                 "to check keys, baselines, MAD, scores and statuses. Synthetic tests exercise spikes, drops, "
                 "sparse histories, repeated prices and date invariance. These checks validate calculations.")
        st.subheader("Interpretation limits", icon=":material/info:", anchor=False)
        st.write("Only six districts are represented in the supplied reports. Historical data is not live market "
                 "information. Missing reporting dates remain unfilled and cannot confirm market closures.")
        st.write("Source warnings identify records for review. Statistical candidates reflect deviations "
                 "from earlier prices. Neither establishes causation. Verified real-world anomalies are "
                 "unavailable. Without verified labels, accuracy, precision, recall and F1-score cannot be measured.")
