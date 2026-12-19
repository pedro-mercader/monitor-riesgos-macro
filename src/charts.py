"""Minimalist dark-mode Plotly charts for the Macro Risk Monitor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics import IndicatorMetrics, classify_zone
from src.config import INDICATORS, PALETTE, IndicatorSpec

PLOTLY_CONFIG: dict[str, object] = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "zoomIn2d",
        "zoomOut2d",
        "resetScale2d",
        "select2d",
        "lasso2d",
        "autoScale2d",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleSpikelines",
    ],
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"


def _base_layout(height: int = 380, margin: dict[str, int] | None = None) -> dict[str, object]:
    return {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(17, 24, 39, 0.50)",
        "font": {"family": FONT_FAMILY, "color": PALETTE["text_muted"], "size": 12},
        "margin": margin or {"l": 12, "r": 18, "t": 18, "b": 16},
        "hoverlabel": {
            "bgcolor": "#0F172A",
            "bordercolor": "#334155",
            "font": {"family": FONT_FAMILY, "color": "#F3F4F6", "size": 12},
        },
        "xaxis": {
            "showgrid": False,
            "zeroline": False,
            "linecolor": PALETTE["border"],
            "tickfont": {"color": PALETTE["text_dim"], "size": 11},
        },
        "yaxis": {
            "gridcolor": "rgba(30, 41, 59, 0.55)",
            "gridwidth": 1,
            "zeroline": False,
            "showline": False,
            "tickfont": {"color": PALETTE["text_dim"], "size": 11},
        },
    }


def _compute_y_bounds(spec: IndicatorSpec, series: pd.Series) -> tuple[float, float]:
    s_min = float(series.min())
    s_max = float(series.max())
    # Include equilibrium reference so the structural anchor is always visible
    lo = min(s_min, spec.equilibrium_ref)
    hi = max(s_max, spec.equilibrium_ref)
    span = max(hi - lo, 0.25 if spec.unit != "pb" else 80.0)
    pad = span * 0.14
    return lo - pad, hi + pad


def _hline_shape(y: float, **line: object) -> dict[str, object]:
    """Full-width horizontal line as a raw layout shape dict (avoids slow `fig.add_hline`)."""
    opacity = line.pop("opacity", None)
    shape: dict[str, object] = {
        "type": "line",
        "xref": "x domain",
        "x0": 0,
        "x1": 1,
        "yref": "y",
        "y0": y,
        "y1": y,
        "layer": "below",
        "line": line,
    }
    if opacity is not None:
        shape["opacity"] = opacity
    return shape


def _zone_indices(spec: IndicatorSpec, values: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of `classify_zone` (zones are contiguous, low-inclusive / high-exclusive)."""
    upper_bounds = np.array([z.high for z in spec.zones[:-1]], dtype=np.float64)
    return np.searchsorted(upper_bounds, values, side="right")


def build_regime_timeseries_chart(
    spec: IndicatorSpec,
    window_series: pd.Series,
    metrics: IndicatorMetrics,
) -> go.Figure:
    """Main historical series chart with shaded regime bands and equilibrium anchor.

    Shapes/annotations are assembled as plain dicts and applied in a single `update_layout`
    call: Plotly's `add_hrect` / `add_hline` / `add_annotation` re-validate the whole layout on
    every call and used to account for ~70% of the build time.
    """
    y_min, y_max = _compute_y_bounds(spec, window_series)
    y_span = max(y_max - y_min, 1e-6)

    shapes: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []

    # Shaded horizontal regime bands clipped to visible Y bounds
    for zone in spec.zones:
        z_lo = y_min if zone.low is None else max(zone.low, y_min)
        z_hi = y_max if zone.high is None else min(zone.high, y_max)
        if z_hi <= z_lo:
            continue

        shapes.append(
            {
                "type": "rect",
                "xref": "x domain",
                "x0": 0,
                "x1": 1,
                "yref": "y",
                "y0": z_lo,
                "y1": z_hi,
                "fillcolor": zone.band_fill,
                "line": {"width": 0},
                "layer": "below",
            }
        )

        # Subtle threshold divider line at zone upper bound
        if zone.high is not None and y_min < zone.high < y_max:
            shapes.append(_hline_shape(zone.high, color="rgba(148, 163, 184, 0.18)", width=1))

        # Right-aligned minimalist zone label anchored at top-right of band to avoid colliding with the line
        if (z_hi - z_lo) / y_span >= 0.085:
            annotations.append(
                {
                    "xref": "paper",
                    "x": 0.992,
                    "y": z_hi,
                    "yshift": -6,
                    "text": zone.name,
                    "showarrow": False,
                    "xanchor": "right",
                    "yanchor": "top",
                    "bgcolor": "rgba(11, 15, 23, 0.70)",
                    "borderpad": 2,
                    "font": {
                        "size": 10.5,
                        "color": zone.accent if zone.level == metrics.current_zone.level else "rgba(156, 163, 175, 0.68)",
                    },
                }
            )

    # Structural equilibrium reference line
    if y_min <= spec.equilibrium_ref <= y_max:
        shapes.append(
            _hline_shape(spec.equilibrium_ref, color=PALETTE["accent"], dash="dot", width=1.25, opacity=0.85)
        )

    # Optional secondary reference line (e.g., 800 pb on HY OAS or 1.00 parity on EUR/USD)
    if spec.secondary_ref_line is not None:
        ref_val, ref_text = spec.secondary_ref_line
        if y_min < ref_val < y_max:
            shapes.append(_hline_shape(ref_val, color="rgba(148, 163, 184, 0.35)", dash="dash", width=1))
            annotations.append(
                {
                    "xref": "paper",
                    "x": 0.01,
                    "y": ref_val,
                    "text": ref_text,
                    "showarrow": False,
                    "xanchor": "left",
                    "yanchor": "bottom",
                    "font": {"size": 10, "color": "rgba(156, 163, 175, 0.65)"},
                }
            )

    # Custom hover text with Spanish formatting and active zone name per observation (vectorized lookup)
    values = window_series.to_numpy(dtype=np.float64)
    zone_name_arr = np.array([z.name for z in spec.zones], dtype=object)
    zone_names = zone_name_arr[_zone_indices(spec, values)]
    formatted_vals = np.array([spec.format_value(v) for v in values.tolist()], dtype=object)
    custom_data = np.column_stack([formatted_vals, zone_names])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=window_series.index,
            y=values,
            mode="lines",
            name=spec.short_title,
            line={"color": PALETTE["line"], "width": 1.85},
            customdata=custom_data,
            hovertemplate=(
                "<b>%{x|%d/%m/%Y}</b><br>"
                f"{spec.short_title}: <b>%{{customdata[0]}}</b><br>"
                "Régimen: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    # Highlighted latest observation dot
    fig.add_trace(
        go.Scatter(
            x=[metrics.current_date],
            y=[metrics.current_value],
            mode="markers",
            showlegend=False,
            marker={
                "size": 9,
                "color": metrics.current_zone.accent,
                "line": {"color": PALETTE["bg"], "width": 2},
            },
            hoverinfo="skip",
        )
    )

    layout = _base_layout(height=440, margin={"l": 10, "r": 14, "t": 14, "b": 14})
    layout["showlegend"] = False
    layout["hovermode"] = "x unified"
    layout["shapes"] = shapes
    layout["annotations"] = annotations
    layout["yaxis"].update(
        {
            "range": [y_min, y_max],
            "tickformat": ".2f" if spec.unit == "%" else (",.0f" if spec.unit == "pb" else ".2f"),
            "ticksuffix": "%" if spec.unit == "%" else (" pb" if spec.unit == "pb" else ""),
            "side": "left",
        }
    )
    layout["xaxis"].update(
        {
            "showspikes": True,
            "spikemode": "across",
            "spikethickness": 1,
            "spikecolor": "rgba(148, 163, 184, 0.35)",
            "spikedash": "dot",
        }
    )
    fig.update_layout(**layout)
    return fig


def build_distribution_chart(
    spec: IndicatorSpec,
    window_series: pd.Series,
    metrics: IndicatorMetrics,
) -> go.Figure:
    """Histogram of values colored by regime band with current and median markers."""
    values = window_series.to_numpy(dtype=np.float64)
    n_bins = min(max(int(np.sqrt(len(values)) * 0.8), 16), 36)
    counts, edges = np.histogram(values, bins=n_bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    widths = np.diff(edges) * 0.88

    bar_colors = []
    zone_labels = []
    for c in centers:
        z = classify_zone(spec, float(c))
        bar_colors.append(z.accent)
        zone_labels.append(z.name)

    pct_counts = (counts / max(len(values), 1)) * 100.0
    custom_data = np.column_stack(
        [[spec.format_value(float(c)) for c in centers], zone_labels, counts]
    )

    fig = go.Figure(
        go.Bar(
            x=centers,
            y=pct_counts,
            width=widths,
            marker={
                "color": bar_colors,
                "opacity": 0.65,
                "line": {"width": 0},
            },
            customdata=custom_data,
            hovertemplate=(
                "Nivel aprox.: <b>%{customdata[0]}</b><br>"
                "Régimen: %{customdata[1]}<br>"
                "Frecuencia: %{y:.1f}% (%{customdata[2]} sesiones)<extra></extra>"
            ),
        )
    )

    # Window median line
    fig.add_vline(
        x=metrics.median_win,
        line_color=PALETTE["text_muted"],
        line_dash="dot",
        line_width=1.2,
    )
    fig.add_annotation(
        x=metrics.median_win,
        y=1.02,
        yref="paper",
        text=f"Mediana {spec.format_value(metrics.median_win)}",
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        font={"size": 10, "color": PALETTE["text_muted"]},
    )

    # Current value line
    fig.add_vline(
        x=metrics.current_value,
        line_color=metrics.current_zone.accent,
        line_width=2,
    )
    fig.add_annotation(
        x=metrics.current_value,
        y=0.95,
        yref="paper",
        text=f"Actual {spec.format_value(metrics.current_value)}",
        showarrow=False,
        xanchor="left" if metrics.current_value <= metrics.median_win else "right",
        xshift=6 if metrics.current_value <= metrics.median_win else -6,
        yanchor="top",
        bgcolor="rgba(11, 15, 23, 0.85)",
        bordercolor=metrics.current_zone.accent,
        borderwidth=1,
        borderpad=3,
        font={"size": 10.5, "color": PALETTE["text"]},
    )

    layout = _base_layout(height=270, margin={"l": 10, "r": 12, "t": 28, "b": 14})
    layout["showlegend"] = False
    layout["bargap"] = 0.08
    layout["xaxis"].update(
        {
            "ticksuffix": "%" if spec.unit == "%" else (" pb" if spec.unit == "pb" else ""),
            "tickformat": ".1f" if spec.unit == "%" else (",.0f" if spec.unit == "pb" else ".2f"),
        }
    )
    layout["yaxis"].update({"ticksuffix": "%", "title": None})
    fig.update_layout(**layout)
    return fig


def build_zone_occupancy_chart(
    spec: IndicatorSpec,
    metrics: IndicatorMetrics,
) -> go.Figure:
    """Horizontal bar chart showing percentage of sessions spent in each regime."""
    labels = [f"{occ.zone.name}" for occ in metrics.occupancy]
    pct_win = [occ.pct_window for occ in metrics.occupancy]
    pct_all = [occ.pct_all for occ in metrics.occupancy]
    colors = [
        occ.zone.accent if occ.zone.level == metrics.current_zone.level else "rgba(148, 163, 184, 0.28)"
        for occ in metrics.occupancy
    ]
    border_colors = [
        occ.zone.accent if occ.zone.level == metrics.current_zone.level else occ.zone.accent
        for occ in metrics.occupancy
    ]
    text_labels = [f" {p:.1f}%" for p in pct_win]
    custom_data = np.column_stack([[occ.zone.range_label for occ in metrics.occupancy], pct_all])

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=pct_win,
            orientation="h",
            marker={
                "color": colors,
                "line": {"color": border_colors, "width": 1},
            },
            text=text_labels,
            textposition="outside",
            textfont={"size": 11, "color": PALETTE["text_muted"]},
            customdata=custom_data,
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "Ventana actual: <b>%{x:.1f}%</b><br>"
                "Histórico completo: %{customdata[1]:.1f}%<extra></extra>"
            ),
            cliponaxis=False,
        )
    )

    max_x = max(max(pct_win, default=10.0) * 1.22, 20.0)
    layout = _base_layout(height=270, margin={"l": 8, "r": 38, "t": 14, "b": 14})
    layout["showlegend"] = False
    layout["xaxis"].update({"range": [0, min(max_x, 112.0)], "ticksuffix": "%", "showgrid": True, "gridcolor": "rgba(30, 41, 59, 0.45)"})
    layout["yaxis"].update(
        {
            "showgrid": False,
            "autorange": "reversed",
            "tickfont": {"color": PALETTE["text"], "size": 11},
        }
    )
    fig.update_layout(**layout)
    return fig


def build_joint_percentile_chart(percentiles_window: pd.DataFrame) -> go.Figure:
    """Compare historical percentile trajectory (0-100%) across the 3 risk factors."""
    color_map = {spec.short_title: spec.chart_color for spec in INDICATORS}
    fig = go.Figure()

    # Soft interquartile reference band (P25 - P75)
    fig.add_hrect(
        y0=25,
        y1=75,
        fillcolor="rgba(200, 162, 106, 0.06)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(
        y=50,
        line_color="rgba(200, 162, 106, 0.45)",
        line_dash="dot",
        line_width=1.1,
        layer="below",
    )

    for col in percentiles_window.columns:
        fig.add_trace(
            go.Scatter(
                x=percentiles_window.index,
                y=percentiles_window[col].to_numpy(dtype=np.float64),
                mode="lines",
                name=col,
                line={"color": color_map.get(col, PALETTE["line"]), "width": 1.9},
                hovertemplate=f"<b>{col}</b>: P%{{y:.0f}}<extra></extra>",
            )
        )

    layout = _base_layout(height=360, margin={"l": 10, "r": 14, "t": 34, "b": 14})
    layout["hovermode"] = "x unified"
    layout["legend"] = {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "left",
        "x": 0.0,
        "font": {"size": 11.5, "color": PALETTE["text"]},
        "bgcolor": "rgba(0,0,0,0)",
    }
    layout["yaxis"].update({"range": [-2, 102], "tickvals": [0, 25, 50, 75, 100], "ticktext": ["P0", "P25", "P50", "P75", "P100"]})
    fig.update_layout(**layout)
    return fig


def build_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Minimalist dark-mode 3x3 correlation heatmap."""
    short_labels = [
        lbl.replace("US 20Y Real Yield", "20Y Real").replace("US High Yield OAS", "HY OAS").replace("Par EUR/USD", "EUR/USD")
        for lbl in corr_df.columns
    ]
    z = corr_df.to_numpy(dtype=np.float64)
    text = [[f"{val:+.2f}".replace(".", ",") for val in row] for row in z]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=short_labels,
            y=short_labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale=[
                [0.0, "#1D4ED8"],
                [0.5, "#111827"],
                [1.0, "#B45309"],
            ],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#F3F4F6", "family": FONT_FAMILY},
            showscale=False,
            hovertemplate="%{y} vs %{x}: <b>%{z:+.2f}</b><extra></extra>",
            xgap=4,
            ygap=4,
        )
    )

    layout = _base_layout(height=285, margin={"l": 10, "r": 10, "t": 12, "b": 12})
    layout["plot_bgcolor"] = "rgba(0,0,0,0)"
    layout["xaxis"].update({"side": "bottom", "tickfont": {"color": PALETTE["text"], "size": 11.5}})
    layout["yaxis"].update({"autorange": "reversed", "showgrid": False, "tickfont": {"color": PALETTE["text"], "size": 11.5}})
    fig.update_layout(**layout)
    return fig


def build_rolling_correlation_chart(rolling_df: pd.DataFrame) -> go.Figure:
    """60-session rolling correlation chart for the 3 indicator pairs."""
    pair_colors = {
        "Duración vs Crédito HY": "#C084FC",
        "Duración vs EUR/USD": "#60A5FA",
        "Crédito HY vs EUR/USD": "#2DD4BF",
    }
    fig = go.Figure()
    fig.add_hline(y=0.0, line_color="rgba(148, 163, 184, 0.35)", line_dash="dot", line_width=1)

    for col in rolling_df.columns:
        fig.add_trace(
            go.Scatter(
                x=rolling_df.index,
                y=rolling_df[col].to_numpy(dtype=np.float64),
                mode="lines",
                name=col,
                line={"color": pair_colors.get(col, PALETTE["line"]), "width": 1.65},
                hovertemplate=f"<b>{col}</b>: %{{y:+.2f}}<extra></extra>",
            )
        )

    layout = _base_layout(height=285, margin={"l": 10, "r": 12, "t": 34, "b": 12})
    layout["hovermode"] = "x unified"
    layout["legend"] = {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "left",
        "x": 0.0,
        "font": {"size": 11, "color": PALETTE["text_muted"]},
        "bgcolor": "rgba(0,0,0,0)",
    }
    layout["yaxis"].update({"range": [-1.05, 1.05], "tickvals": [-1, -0.5, 0, 0.5, 1]})
    fig.update_layout(**layout)
    return fig
