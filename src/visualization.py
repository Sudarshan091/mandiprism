"""Plotly views of prepared results. Never resample or fill absent reports."""

import pandas as pd
import plotly.graph_objects as go

from src.analytics import MARKET
from src.anomaly_detection import DetectionConfig
from src.presentation import STATUSES, market_label, money, quality, score

FOREST = "#0C5945"
SAGE = "#52826C"
GOLD = "#A46C12"
HIGH = "#C05A0B"
LOW = "#205DA3"
GREY = "#67737C"
PALETTE = [FOREST, LOW, GOLD, "#81588F", "#AE434A"]
PRICE = "Modal price (₹/quintal)"
CONFIG = {"displaylogo": False, "responsive": True,
          "modeBarButtonsToRemove": ["select2d", "lasso2d", "toggleSpikelines"]}


def _figure(x="Reporting date", y=PRICE, height=345, *, price_level=False):
    fig = go.Figure()
    fig.update_layout(
        template="none", height=height, margin=dict(l=8, r=32, t=12, b=8),
        modebar=dict(orientation="v"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="system-ui, sans-serif", size=12, color="#29483E"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
        hovermode="x unified", hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(title=x, showgrid=False, automargin=True, zeroline=False)
    fig.update_yaxes(title=y, showgrid=True, gridcolor="#DFE6DE", automargin=True,
                     zeroline=False, tickformat=",~f" if "₹" in y else ",~g",
                     tickprefix="₹" if "₹" in y else "")
    if price_level:
        fig.update_yaxes(minallowed=0, autorangeoptions=dict(clipmin=0))
    return fig


def _date_axis(fig, dates, label="%d %b %Y"):
    """One reported day should have one tick, without subsecond time labels."""
    fig.update_xaxes(hoverformat=label)
    if dates.nunique() == 1:
        day = dates.iloc[0]
        fig.update_xaxes(tickmode="array", tickvals=[day], ticktext=[day.strftime(label)])


def _line(fig, data, field, name, color, dash="solid", *, date="record_date", details=None):
    if data.empty or not data[field].notna().any():
        return
    _date_axis(fig, data[date])
    hover = name + " · ₹%{y:,.2f}/quintal"
    if details:
        hover += "<br>" + details[1]
    fig.add_scatter(x=data[date], y=data[field], name=name, connectgaps=False,
                    mode="lines+markers", marker=dict(size=4 if len(data) > 1 else 8),
                    line=dict(color=color, width=2 if dash == "solid" else 1.7, dash=dash),
                    customdata=data[details[0]] if details else None,
                    hovertemplate=hover + "<extra></extra>")


def _markers(fig, data, name, color, symbol):
    if not data.empty:
        fig.add_scatter(x=data.record_date, y=data.modal_price, name=name, mode="markers",
                        marker=dict(color=color, size=9 if color == GREY else 12,
                                    symbol=symbol, line=dict(width=1, color="white")),
                        hoverinfo="skip")


def prices(daily: pd.DataFrame, show_range=False):
    fig = _figure(price_level=True)
    if daily.empty:
        return fig
    data = daily.sort_values("record_date")
    data["quality"] = data.quality_flag.map(quality)
    if show_range:
        _line(fig, data, "min_price", "Reported minimum", LOW, "dot")
        _line(fig, data, "max_price", "Reported maximum", GOLD, "dot")
    _line(fig, data, "modal_price", "Observed modal", FOREST,
          details=("quality", "%{customdata}"))
    _line(fig, data, "rolling_mean", "7-report mean", GOLD, "dash")
    _markers(fig, data.loc[data.quality_flag.ne("ok")], "Source warning", HIGH, "diamond")
    return fig


def periods(frame: pd.DataFrame, frequency: str):
    fig = _figure(f"{frequency} start", "Mean modal price (₹/quintal)", 300, price_level=True)
    if not frame.empty:
        _line(fig, frame.sort_values("period_start"), "mean_modal_price", f"{frequency} mean",
              FOREST, date="period_start", details=("observations", "%{customdata:,d} reports"))
    return fig


def arrivals(frame: pd.DataFrame):
    fig = _figure("Month", "Reported arrivals (metric tonnes)", 290)
    if not frame.empty:
        data = frame.sort_values("period_start")
        fig.add_bar(x=data.period_start, y=data.total_arrival, marker_color=SAGE,
                    customdata=data.arrival_count,
                    hovertemplate="%{y:,.2f} metric tonnes · %{customdata:,d} reports<extra></extra>")
        fig.update_xaxes(tickformat="%b %Y")
        _date_axis(fig, data.period_start, "%b %Y")
    return fig


def relationship(pairs: pd.DataFrame):
    fig = _figure("Reported arrivals (metric tonnes)", PRICE, 290)
    fig.update_layout(hovermode="closest")
    if not pairs.empty:
        fig.add_scatter(x=pairs.arrival_quantity, y=pairs.modal_price, mode="markers",
                        marker=dict(color=FOREST, opacity=.65, size=8),
                        customdata=pairs.record_date.dt.strftime("%d %b %Y"),
                        hovertemplate="%{customdata}<br>%{x:,.2f} t · ₹%{y:,.2f}/quintal<extra></extra>")
    return fig


def matched(frame: pd.DataFrame):
    fig = _figure("Common reporting date", price_level=True)
    if not frame.empty:
        groups = frame.groupby(MARKET)
        for i, (market, group) in enumerate(groups):
            _line(fig, group.sort_values("record_date"), "modal_price", market_label(market, groups.groups),
                  PALETTE[i], ["solid", "dash", "dot", "dashdot", "longdash"][i])
    return fig


def spreads(frame: pd.DataFrame):
    fig = _figure("Common reporting date", "Absolute spread (₹/quintal)", 285, price_level=True)
    if not frame.empty:
        days = frame.sort_values("record_date").drop_duplicates("record_date")
        _line(fig, days, "absolute_spread", "High minus low", GOLD,
              details=("percentage_spread", "%{customdata:.2f}% of lowest price"))
    return fig


def counts(values: pd.Series, colors=None):
    fig = _figure("Observations", "", max(215, 38 * len(values) + 50))
    if not values.empty:
        fig.add_bar(x=values.values, y=values.index, orientation="h", marker_color=colors or SAGE,
                    texttemplate="%{x:,d}", textposition="outside", cliponaxis=False,
                    hovertemplate="%{y} · %{x:,d} reports<extra></extra>")
        fig.update_xaxes(range=[0, max(1, values.max()) * 1.32], tickformat=",d")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_layout(hovermode="closest", bargap=.38)
    return fig


def outcomes(summary: pd.Series):
    labels = ["Within limits", "High candidate", "Low candidate", "Short history", "Zero MAD"]
    fields = ["within_threshold", "high", "low", "insufficient_history", "zero_mad"]
    values = summary[fields].set_axis(labels) if not summary.empty else summary
    return counts(values, [SAGE, HIGH, LOW, GREY, GREY])


def _observation_details(row, config):
    lines = [STATUSES[row.detection_status]]
    if row.detection_status == "insufficient_history":
        lines.append(f"{row.history_count:,} prior reports · minimum {config.min_history:,} required")
    else:
        lines.append(f"Prior median · {money(row.baseline_median)}/quintal")
        if pd.notna(row.modified_z_score):
            lines.extend([
                f"Lower limit · {money(row.lower_threshold_price)}/quintal",
                f"Upper limit · {money(row.upper_threshold_price)}/quintal",
                f"Modified Z {score(row.modified_z_score, config.threshold)}",
            ])
    lines.append(quality(row.quality_flag))
    return "<br>".join(lines)


def anomalies(frame: pd.DataFrame, config: DetectionConfig = DetectionConfig()):
    fig = _figure(height=405, price_level=True)
    if frame.empty:
        return fig
    data = frame.sort_values("record_date")
    valid = data[["lower_threshold_price", "upper_threshold_price"]].notna().all(axis=1)
    # One closed polygon per valid run. Plotly tonexty can bridge invalid rows.
    for _, run in data.loc[valid].groupby((~valid).cumsum()[valid]):
        if len(run) > 1:
            fig.add_scatter(x=[*run.record_date, *run.record_date[::-1]],
                            y=[*run.lower_threshold_price, *run.upper_threshold_price[::-1]],
                            mode="lines", line=dict(width=0), fill="toself",
                            fillcolor="rgba(82,130,108,0.13)", showlegend=False, hoverinfo="skip")
    _line(fig, data, "lower_threshold_price", "Lower limit", SAGE, "dot")
    _line(fig, data, "upper_threshold_price", "Upper limit", SAGE, "dot")
    _line(fig, data, "baseline_median", "Prior median", SAGE, "dash")
    # Unified hover can borrow a nearby date's limit across a gap. Use only
    # the observed row for hover, leaving all overlays available in the legend.
    fig.update_traces(hovertemplate=None, hoverinfo="skip")
    data["details"] = [_observation_details(row, config) for row in data.itertuples()]
    _line(fig, data, "modal_price", "Observed modal", FOREST,
          details=(["quality_flag", "details"], "%{customdata[1]}"))
    for status, label, color, symbol in [
        ("high", "High candidate", HIGH, "triangle-up"),
        ("low", "Low candidate", LOW, "triangle-down"),
        ("insufficient_history", "Short history", GREY, "circle-open"),
        ("zero_mad", "Zero MAD", GREY, "x"),
    ]:
        _markers(fig, data.loc[data.detection_status.eq(status)], label, color, symbol)
    return fig
