"""Risk analytics: regime classification, lookback windowing, deltas, and gauge position."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import IndicatorSpec, ZoneSpec

WINDOW_YEARS: dict[str, int | None] = {
    "1A": 1,
    "3A": 3,
    "5A": 5,
    "10A": 10,
    "Máx": None,
}


@dataclass(frozen=True)
class IndicatorMetrics:
    """Regime and delta snapshot for one risk indicator."""

    current_value: float
    current_date: pd.Timestamp
    current_zone: ZoneSpec
    zone_position_pct: float  # 0..100 position mapped across the 5 visual zone segments
    delta_1m: float | None
    delta_1y: float | None


def classify_zone(spec: IndicatorSpec, value: float) -> ZoneSpec:
    """Classify a numeric observation into its exact ZoneSpec."""
    for zone in spec.zones:
        if zone.contains(value):
            return zone
    return spec.zones[-1]


def filter_window(series: pd.Series, window_key: str) -> pd.Series:
    """Slice a sorted DatetimeIndex series to the requested lookback window."""
    if series.empty:
        return series
    years = WINDOW_YEARS.get(window_key)
    if years is None:
        return series
    end_date = series.index[-1]
    start_date = end_date - pd.DateOffset(years=years)
    sliced = series.loc[series.index >= start_date]
    return sliced if not sliced.empty else series.iloc[-1:]


def _value_on_or_before(series: pd.Series, target_date: pd.Timestamp) -> float | None:
    if series.empty or target_date < series.index[0]:
        return None
    pos = int(series.index.searchsorted(target_date, side="right")) - 1
    if pos < 0:
        return None
    return float(series.iloc[pos])


def _compute_delta(spec: IndicatorSpec, current: float, past: float | None) -> float | None:
    if past is None:
        return None
    if spec.delta_unit == "%":
        if past == 0:
            return None
        return (current / past) - 1.0
    return current - past


def _compute_zone_position_pct(spec: IndicatorSpec, value: float, zone: ZoneSpec) -> float:
    """Map `value` smoothly into 0..100 where each of the 5 zones owns a 20-point segment."""
    segment_start = (zone.level - 1) * 20.0
    if zone.low is not None and zone.high is not None and zone.high > zone.low:
        frac = (value - zone.low) / (zone.high - zone.low)
    elif zone.low is None and zone.high is not None:
        next_zone = spec.zones[1]
        span = (next_zone.high - next_zone.low) if (next_zone.high is not None and next_zone.low is not None) else 1.0
        frac = 1.0 - min(max((zone.high - value) / max(span, 1e-6), 0.0), 1.0)
    elif zone.high is None and zone.low is not None:
        prev_zone = spec.zones[-2]
        span = (prev_zone.high - prev_zone.low) if (prev_zone.high is not None and prev_zone.low is not None) else 1.0
        frac = min(max((value - zone.low) / max(span, 1e-6), 0.0), 1.0)
    else:
        frac = 0.5

    frac = float(np.clip(frac, 0.08, 0.92))
    return segment_start + frac * 20.0


def compute_indicator_metrics(spec: IndicatorSpec, series: pd.Series) -> IndicatorMetrics:
    """Compute current regime classification, gauge position, and 1M/1Y deltas."""
    if series.empty:
        raise ValueError(f"Serie vacía para {spec.key}.")

    current_date = pd.Timestamp(series.index[-1])
    current_value = float(series.iloc[-1])
    current_zone = classify_zone(spec, current_value)

    past_1m = _value_on_or_before(series, current_date - pd.DateOffset(months=1))
    past_1y = _value_on_or_before(series, current_date - pd.DateOffset(years=1))

    return IndicatorMetrics(
        current_value=current_value,
        current_date=current_date,
        current_zone=current_zone,
        zone_position_pct=_compute_zone_position_pct(spec, current_value, current_zone),
        delta_1m=_compute_delta(spec, current_value, past_1m),
        delta_1y=_compute_delta(spec, current_value, past_1y),
    )
