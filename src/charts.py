"""Minimalist dark-mode Plotly regime chart for the Macro Risk Monitor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics import IndicatorMetrics
from src.config import PALETTE, IndicatorSpec

PLOTLY_CONFIG: dict[str, object] = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": False,
    "doubleClick": False,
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
    """Main historical series chart with shaded regime bands and equilibrium anchor."""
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

        # Right-aligned minimalist zone label anchored at top-right of band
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

    # Structural equilibrium reference line + left-aligned label
    if y_min <= spec.equilibrium_ref <= y_max:
        shapes.append(
            _hline_shape(spec.equilibrium_ref, color=PALETTE["accent"], dash="dot", width=1.25, opacity=0.85)
        )
        annotations.append(
            {
                "xref": "paper",
                "x": 0.008,
                "y": spec.equilibrium_ref,
                "yshift": 2,
                "text": spec.equilibrium_label,
                "showarrow": False,
                "xanchor": "left",
                "yanchor": "bottom",
                "bgcolor": "rgba(11, 15, 23, 0.72)",
                "borderpad": 2,
                "font": {"size": 10, "color": "rgba(200, 162, 106, 0.90)"},
            }
        )

    # Optional secondary reference line (e.g., 800 pb on HY OAS or 1.00 parity on EUR/USD)
    if spec.secondary_ref_line is not None:
        ref_val, ref_text = spec.secondary_ref_line
        if y_min < ref_val < y_max:
            shapes.append(_hline_shape(ref_val, color="rgba(148, 163, 184, 0.35)", dash="dash", width=1))
            annotations.append(
                {
                    "xref": "paper",
                    "x": 0.008,
                    "y": ref_val,
                    "yshift": 2,
                    "text": ref_text,
                    "showarrow": False,
                    "xanchor": "left",
                    "yanchor": "bottom",
                    "bgcolor": "rgba(11, 15, 23, 0.72)",
                    "borderpad": 2,
                    "font": {"size": 10, "color": "rgba(156, 163, 175, 0.72)"},
                }
            )

    # Custom hover text with Spanish formatting and active zone name per observation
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

    xaxis_cfg: dict[str, object] = {
        "fixedrange": True,
        "showgrid": False,
        "zeroline": False,
        "linecolor": PALETTE["border"],
        "tickfont": {"color": PALETTE["text_dim"], "size": 11},
        "showspikes": True,
        "spikemode": "across",
        "spikethickness": 1,
        "spikecolor": "rgba(148, 163, 184, 0.35)",
        "spikedash": "dot",
    }
    if len(window_series) > 1:
        x_start = pd.Timestamp(window_series.index[0])
        x_end = pd.Timestamp(window_series.index[-1])
        x_pad_right = max((x_end - x_start) * 0.035, pd.Timedelta(days=4))
        xaxis_cfg["range"] = [x_start, x_end + x_pad_right]

    fig.update_layout(
        height=440,
        separators=",.",
        dragmode=False,
        showlegend=False,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.50)",
        font={"family": FONT_FAMILY, "color": PALETTE["text_muted"], "size": 12},
        margin={"l": 10, "r": 14, "t": 14, "b": 14},
        hoverlabel={
            "bgcolor": "#0F172A",
            "bordercolor": "#334155",
            "font": {"family": FONT_FAMILY, "color": "#F3F4F6", "size": 12},
        },
        shapes=shapes,
        annotations=annotations,
        xaxis=xaxis_cfg,
        yaxis={
            "fixedrange": True,
            "gridcolor": "rgba(30, 41, 59, 0.55)",
            "gridwidth": 1,
            "zeroline": False,
            "showline": False,
            "tickfont": {"color": PALETTE["text_dim"], "size": 11},
            "range": [y_min, y_max],
            "tickformat": ".2f" if spec.unit == "%" else (",.0f" if spec.unit == "pb" else ".3f"),
            "ticksuffix": "%" if spec.unit == "%" else (" pb" if spec.unit == "pb" else ""),
            "side": "left",
        },
    )
    return fig
