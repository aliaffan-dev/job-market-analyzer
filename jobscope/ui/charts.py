"""Plotly chart builders with consistent marks, hover and accessibility conventions.

Conventions: thin bars with rounded data-ends, 2px lines, hover tooltips on every mark,
a single axis per chart, titles that name the measure, no legend for single-series charts.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from jobscope.ui.theme import PRIMARY, SEQUENTIAL, SERIES

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def finish(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15}} if title else None,
        margin={"l": 8, "r": 16, "t": 48 if title else 12, "b": 8},
        font={"family": FONT},
        hoverlabel={"font": {"family": FONT}},
        bargap=0.28,
        barcornerradius=4,
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(zeroline=False)
    return fig


def bar_h(
    frame: pd.DataFrame,
    x: str,
    y: str,
    *,
    title: str | None = None,
    x_title: str = "",
    x_format: str = ",",
    hover: dict[str, str] | None = None,
    color: str = PRIMARY,
    height: int | None = None,
) -> go.Figure:
    """Horizontal bar chart, largest at top. ``hover`` maps column -> label."""
    data = frame.sort_values(x, ascending=True)
    labels = data[y].astype(str)
    short = [s if len(s) <= 32 else s[:30] + "…" for s in labels]
    custom_cols = list((hover or {}).keys())
    fig = go.Figure(
        go.Bar(
            x=data[x],
            y=data[y].astype(str),
            orientation="h",
            marker={"color": color},
            customdata=data[custom_cols].to_numpy() if custom_cols else None,
            hovertemplate=(
                f"<b>%{{y}}</b><br>{x_title or x}: %{{x:{x_format}}}"
                + "".join(
                    f"<br>{label}: %{{customdata[{i}]}}"
                    for i, label in enumerate((hover or {}).values())
                )
                + "<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title=x_title, tickformat=x_format, showgrid=True)
    fig.update_yaxes(showgrid=False, tickmode="array", tickvals=list(labels), ticktext=short)
    return finish(fig, height or max(260, 28 * len(data) + 80), title)


def line(
    frame: pd.DataFrame,
    x: str,
    y: str,
    *,
    color: str | None = None,
    title: str | None = None,
    y_title: str = "",
    y_format: str = ",",
    height: int = 320,
) -> go.Figure:
    """Line chart; with ``color`` each series gets a fixed categorical slot and a legend."""
    series = sorted(frame[color].unique()) if color else []
    fig = px.line(
        frame,
        x=x,
        y=y,
        color=color,
        color_discrete_sequence=SERIES,
        category_orders={color: series} if color else None,
        markers=True,
    )
    fig.update_traces(line={"width": 2}, marker={"size": 8})
    fig.update_traces(
        hovertemplate=f"%{{x|%b %Y}}<br>{y_title or y}: %{{y:{y_format}}}<extra>%{{fullData.name}}</extra>"
    )
    fig.update_yaxes(title=y_title, tickformat=y_format, rangemode="tozero")
    fig.update_xaxes(title="")
    finish(fig, height, title)
    if color:
        fig.update_layout(
            showlegend=True,
            legend={"orientation": "h", "y": -0.18, "x": 0, "title": None},
            hovermode="x unified",
        )
    return fig


def histogram(
    values: pd.Series,
    *,
    title: str | None = None,
    x_title: str = "",
    nbins: int = 40,
    x_format: str = ",",
    height: int = 320,
    markers: dict[str, float] | None = None,
) -> go.Figure:
    """Histogram with labelled reference lines (e.g. median).

    The x-axis is limited to the 99.5th percentile so a few extreme values do not flatten the
    distribution (the caption/hover still reflect all values).
    """
    upper = float(values.quantile(0.995)) if len(values) else None
    shown = values[values <= upper] if upper is not None else values
    hidden = len(values) - len(shown)
    fig = go.Figure(
        go.Histogram(
            x=shown,
            nbinsx=nbins,
            marker={"color": PRIMARY, "line": {"width": 1, "color": "rgba(0,0,0,0)"}},
            hovertemplate=f"{x_title}: %{{x:{x_format}}}<br>Postings: %{{y:,}}<extra></extra>",
        )
    )
    for i, (label, value) in enumerate((markers or {}).items()):
        fig.add_vline(
            x=value,
            line={"width": 2, "dash": "dash", "color": SERIES[(1 + i) % len(SERIES)]},
            annotation_text=f"{label}: {value:,.0f}",
            annotation_position="top left" if i % 2 == 0 else "top right",
            annotation_yshift=-14 * i,
        )
    if hidden:
        fig.add_annotation(
            text=f"{hidden:,} value(s) above {upper:,.0f} not shown",
            xref="paper",
            yref="paper",
            x=1,
            y=1,
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            font={"size": 11, "color": "#898781"},
        )
    fig.update_xaxes(title=x_title, tickformat=x_format)
    fig.update_yaxes(title="Postings", showgrid=True, tickformat=",")
    return finish(fig, height, title)


def box_by_group(
    frame: pd.DataFrame,
    value: str,
    group: str,
    *,
    order: list[str],
    title: str | None = None,
    x_title: str = "",
    height: int | None = None,
) -> go.Figure:
    """Horizontal box plots (one per group), single colour, ordered by ``order``."""
    fig = go.Figure()
    for name in reversed(order):
        sub = frame.loc[frame[group] == name, value]
        fig.add_trace(
            go.Box(
                x=sub,
                name=str(name),
                orientation="h",
                marker={"color": PRIMARY, "size": 4},
                line={"width": 1.5},
                boxpoints="outliers",
                hovertemplate=f"<b>{name}</b><br>{x_title}: %{{x:,.0f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title=x_title, tickformat=",", showgrid=True)
    return finish(fig, height or max(280, 34 * len(order) + 90), title)


def heatmap(
    matrix: pd.DataFrame,
    *,
    title: str | None = None,
    value_label: str = "Share",
    z_format: str = ".0%",
    height: int | None = None,
) -> go.Figure:
    """Sequential heatmap with per-cell hover."""
    fig = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=[str(c) for c in matrix.columns],
            y=[str(i) for i in matrix.index],
            colorscale=SEQUENTIAL,
            xgap=2,
            ygap=2,
            colorbar={"title": {"text": value_label}, "tickformat": z_format, "thickness": 12},
            hovertemplate=f"%{{y}} × %{{x}}<br>{value_label}: %{{z:{z_format}}}<extra></extra>",
        )
    )
    fig.update_xaxes(tickangle=-40, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return finish(fig, height or max(320, 30 * len(matrix.index) + 140), title)


def us_states_map(
    frame: pd.DataFrame,
    state_col: str,
    value_col: str,
    *,
    title: str | None = None,
    value_label: str = "",
    value_format: str = ",.0f",
    hover_n: str | None = None,
    height: int = 420,
) -> go.Figure:
    """US choropleth by two-letter state code (sequential blue)."""
    custom = frame[[hover_n]].to_numpy() if hover_n else None
    fig = go.Figure(
        go.Choropleth(
            locations=frame[state_col],
            z=frame[value_col],
            locationmode="USA-states",
            colorscale=SEQUENTIAL,
            marker={"line": {"color": "rgba(255,255,255,0.6)", "width": 0.6}},
            colorbar={"title": {"text": value_label}, "tickformat": value_format, "thickness": 12},
            customdata=custom,
            hovertemplate=(
                f"<b>%{{location}}</b><br>{value_label}: %{{z:{value_format}}}"
                + ("<br>Observations: %{customdata[0]:,}" if hover_n else "")
                + "<extra></extra>"
            ),
        )
    )
    fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", showlakes=False)
    return finish(fig, height, title)
