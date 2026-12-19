"""Display-only labels and formats shared by Streamlit and Plotly."""

import pandas as pd

NA = "Not available"
DIRECTIONS = {"high": "High ▲", "low": "Low ▼"}
STATUSES = {
    "high": "Unusually high",
    "low": "Unusually low",
    "within_threshold": "Within statistical limits",
    "insufficient_history": "Insufficient history",
    "zero_mad": "Zero MAD — score unavailable",
}
WARNINGS = {
    "ok": "No source quality warnings",
    "extreme_min_price": "Minimum below 10% of modal price",
    "extreme_max_price": "Maximum above 10 times modal price",
    "zero_arrival_quantity": "Zero reported arrivals",
}


def quality(flags):
    return " · ".join(WARNINGS.get(code, code.replace("_", " ").capitalize())
                      for code in flags.split("|"))


def money(value, *, signed=False):
    if pd.isna(value):
        return NA
    sign = "-" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}₹{abs(value):,.2f}"


def percent(value, *, signed=False):
    if pd.isna(value):
        return NA
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:,.2f}%"


def score(value, threshold):
    if pd.isna(value):
        return NA
    rounded = f"{value:+.4f}"
    if threshold is not None and abs(value) > threshold >= abs(float(rounded)):
        return f">+{threshold:.4f}" if value > 0 else f"<-{threshold:.4f}"
    return rounded


def market_label(market, peers=()):
    """Keep enough geography to distinguish peers without changing their keys."""
    state, district, name = market
    others = [m for m in peers if m != market and m[2] == name]
    if not others and name.removesuffix(" APMC").casefold() == district.casefold():
        return name
    label = f"{name} · {district}"
    if any(m[1] == district for m in others):
        label += f" · {state}"
    return label
