"""Risk analytics: regime classification, percentiles, deltas, occupancy, and joint metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import INDICATORS, IndicatorSpec, ZoneSpec


WINDOW_YEARS: dict[str, int | None] = {
    "1A": 1,
    "3A": 3,
    "5A": 5,
    "10A": 10,
    "Máx": None,
}


@dataclass(frozen=True)
class ZoneOccupancy:
    """Share of observations spent in a specific regime band."""

    zone: ZoneSpec
    pct_window: float
    pct_all: float
    count_window: int


@dataclass(frozen=True)
class IndicatorMetrics:
    """Comprehensive statistical and regime snapshot for one risk indicator."""

    spec: IndicatorSpec
    current_value: float
    current_date: pd.Timestamp
    current_zone: ZoneSpec
    zone_position_pct: float  # 0..100 position mapped across the 5 visual zone segments
    days_in_current_zone: int
    delta_1m: float | None
    delta_3m: float | None
    delta_1y: float | None
    delta_ytd: float | None
    distance_to_eq: float
    percentile_all: float
    percentile_win: float
    median_all: float
    median_win: float
    mean_all: float
    std_all: float
    zscore_all: float
    min_win: float
    max_win: float
    min_all: float
    max_all: float
    history_start: pd.Timestamp
    obs_count_all: int
    obs_count_win: int
    occupancy: tuple[ZoneOccupancy, ...]


@dataclass(frozen=True)
class JointAnalytics:
    """Cross-factor aligned percentiles, correlation matrices, and rolling correlations."""

    aligned_levels: pd.DataFrame
    percentiles_window: pd.DataFrame
    corr_changes: pd.DataFrame
    corr_levels: pd.DataFrame
    rolling_corr_60d: pd.DataFrame
    overlap_start: pd.Timestamp
    overlap_end: pd.Timestamp
    obs_count: int


def classify_zone(spec: IndicatorSpec, value: float) -> ZoneSpec:
    """Classify a numeric observation into its exact ZoneSpec."""
    for zone in spec.zones:
        if zone.contains(value):
            return zone
    # Defensive fallback (should not trigger with contiguous open-ended zones)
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
        # Open lower tail: use next zone's width as scale
        next_zone = spec.zones[1]
        span = (next_zone.high - next_zone.low) if (next_zone.high is not None and next_zone.low is not None) else 1.0
        frac = 1.0 - min(max((zone.high - value) / max(span, 1e-6), 0.0), 1.0)
    elif zone.high is None and zone.low is not None:
        # Open upper tail: use previous zone's width as scale
        prev_zone = spec.zones[-2]
        span = (prev_zone.high - prev_zone.low) if (prev_zone.high is not None and prev_zone.low is not None) else 1.0
        frac = min(max((value - zone.low) / max(span, 1e-6), 0.0), 1.0)
    else:
        frac = 0.5

    frac = float(np.clip(frac, 0.08, 0.92))
    return segment_start + frac * 20.0


def _count_consecutive_days_in_zone(series: pd.Series, zone: ZoneSpec) -> int:
    values = series.to_numpy(dtype=np.float64)
    count = 0
    for val in values[::-1]:
        if zone.contains(float(val)):
            count += 1
        else:
            break
    return count


def _zone_mask(values: np.ndarray, zone: ZoneSpec) -> np.ndarray:
    mask = np.ones(len(values), dtype=bool)
    if zone.low is not None:
        mask &= values >= zone.low
    if zone.high is not None:
        mask &= values < zone.high
    return mask


def compute_indicator_metrics(
    spec: IndicatorSpec,
    full_series: pd.Series,
    window_series: pd.Series,
) -> IndicatorMetrics:
    """Compute regime classification, deltas, percentiles, and zone occupancy."""
    if full_series.empty:
        raise ValueError(f"Serie vacía para {spec.key}.")
    if window_series.empty:
        window_series = full_series

    current_date = pd.Timestamp(full_series.index[-1])
    current_value = float(full_series.iloc[-1])
    current_zone = classify_zone(spec, current_value)

    past_1m = _value_on_or_before(full_series, current_date - pd.DateOffset(months=1))
    past_3m = _value_on_or_before(full_series, current_date - pd.DateOffset(months=3))
    past_1y = _value_on_or_before(full_series, current_date - pd.DateOffset(years=1))
    ytd_anchor = pd.Timestamp(year=current_date.year - 1, month=12, day=31)
    past_ytd = _value_on_or_before(full_series, ytd_anchor)

    all_vals = full_series.to_numpy(dtype=np.float64)
    win_vals = window_series.to_numpy(dtype=np.float64)

    mean_all = float(np.mean(all_vals))
    std_all = float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else 0.0
    zscore_all = (current_value - mean_all) / std_all if std_all > 1e-12 else 0.0

    occupancy_list: list[ZoneOccupancy] = []
    n_win = max(len(win_vals), 1)
    n_all = max(len(all_vals), 1)
    for zone in spec.zones:
        w_count = int(np.sum(_zone_mask(win_vals, zone)))
        a_count = int(np.sum(_zone_mask(all_vals, zone)))
        occupancy_list.append(
            ZoneOccupancy(
                zone=zone,
                pct_window=(w_count / n_win) * 100.0,
                pct_all=(a_count / n_all) * 100.0,
                count_window=w_count,
            )
        )

    return IndicatorMetrics(
        spec=spec,
        current_value=current_value,
        current_date=current_date,
        current_zone=current_zone,
        zone_position_pct=_compute_zone_position_pct(spec, current_value, current_zone),
        days_in_current_zone=_count_consecutive_days_in_zone(full_series, current_zone),
        delta_1m=_compute_delta(spec, current_value, past_1m),
        delta_3m=_compute_delta(spec, current_value, past_3m),
        delta_1y=_compute_delta(spec, current_value, past_1y),
        delta_ytd=_compute_delta(spec, current_value, past_ytd),
        distance_to_eq=current_value - spec.equilibrium_ref,
        percentile_all=float(np.mean(all_vals <= current_value) * 100.0),
        percentile_win=float(np.mean(win_vals <= current_value) * 100.0),
        median_all=float(np.median(all_vals)),
        median_win=float(np.median(win_vals)),
        mean_all=mean_all,
        std_all=std_all,
        zscore_all=zscore_all,
        min_win=float(np.min(win_vals)),
        max_win=float(np.max(win_vals)),
        min_all=float(np.min(all_vals)),
        max_all=float(np.max(all_vals)),
        history_start=pd.Timestamp(full_series.index[0]),
        obs_count_all=len(all_vals),
        obs_count_win=len(win_vals),
        occupancy=tuple(occupancy_list),
    )


def compute_joint_analytics(
    series_by_key: dict[str, pd.Series],
    window_key: str,
) -> JointAnalytics:
    """Align the available risk factors (2 or 3) and compute normalized percentiles and correlations."""
    available_specs = [spec for spec in INDICATORS if spec.key in series_by_key and not series_by_key[spec.key].empty]
    if len(available_specs) < 2:
        raise ValueError("Se necesitan al menos 2 factores cargados para la visión conjunta.")

    label_map = {spec.key: spec.short_title for spec in available_specs}

    # Compute full-history empirical percentile ranks before window slicing
    pct_series: dict[str, pd.Series] = {}
    level_series: dict[str, pd.Series] = {}
    for spec in available_specs:
        s = series_by_key[spec.key]
        level_series[label_map[spec.key]] = s
        pct_series[label_map[spec.key]] = s.rank(pct=True) * 100.0

    # Align on union of dates, forward-fill small US/EU holiday gaps (max 5 days), drop non-overlapping edges
    aligned_full = pd.DataFrame(level_series).sort_index().ffill(limit=5).dropna()
    pct_full = pd.DataFrame(pct_series).sort_index().ffill(limit=5).dropna()

    years = WINDOW_YEARS.get(window_key)
    if years is not None and not aligned_full.empty:
        cutoff = aligned_full.index[-1] - pd.DateOffset(years=years)
        aligned_win = aligned_full.loc[aligned_full.index >= cutoff]
        pct_win = pct_full.loc[pct_full.index >= cutoff]
    else:
        aligned_win = aligned_full
        pct_win = pct_full

    # Daily changes: first differences for rates/spreads, pct change for FX
    changes = pd.DataFrame(index=aligned_win.index)
    for spec in available_specs:
        col = label_map[spec.key]
        changes[col] = aligned_win[col].pct_change() if spec.delta_unit == "%" else aligned_win[col].diff()
    changes = changes.dropna()

    corr_changes = changes.corr()
    corr_levels = aligned_win.corr()

    # 60-trading-day rolling correlations on daily changes (computed on full history then sliced)
    changes_full = pd.DataFrame(index=aligned_full.index)
    for spec in available_specs:
        col = label_map[spec.key]
        changes_full[col] = aligned_full[col].pct_change() if spec.delta_unit == "%" else aligned_full[col].diff()
    changes_full = changes_full.dropna()

    pair_defs = [
        ("real_yield_20y", "hy_oas", "Duración vs Crédito HY"),
        ("real_yield_20y", "eur_usd", "Duración vs EUR/USD"),
        ("hy_oas", "eur_usd", "Crédito HY vs EUR/USD"),
    ]
    roll_cols: dict[str, pd.Series] = {}
    for k1, k2, title in pair_defs:
        if k1 in label_map and k2 in label_map:
            roll_cols[title] = changes_full[label_map[k1]].rolling(60).corr(changes_full[label_map[k2]])

    roll = pd.DataFrame(roll_cols).dropna() if roll_cols else pd.DataFrame()
    if years is not None and not roll.empty:
        cutoff = aligned_full.index[-1] - pd.DateOffset(years=years)
        roll = roll.loc[roll.index >= cutoff]

    return JointAnalytics(
        aligned_levels=aligned_win,
        percentiles_window=pct_win,
        corr_changes=corr_changes,
        corr_levels=corr_levels,
        rolling_corr_60d=roll,
        overlap_start=pd.Timestamp(aligned_win.index[0]),
        overlap_end=pd.Timestamp(aligned_win.index[-1]),
        obs_count=len(aligned_win),
    )
