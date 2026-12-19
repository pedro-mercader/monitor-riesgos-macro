"""Unit and integration tests for Macro Risk Monitor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics import (
    classify_zone,
    compute_indicator_metrics,
    compute_joint_analytics,
    filter_window,
)
from src.charts import (
    build_correlation_heatmap,
    build_distribution_chart,
    build_joint_percentile_chart,
    build_regime_timeseries_chart,
    build_rolling_correlation_chart,
    build_zone_occupancy_chart,
)
from src.config import INDICATOR_BY_KEY, INDICATORS
from src.data_loader import (
    DataLoadError,
    MissingFredApiKeyError,
    import_csv_to_cache,
    load_indicator,
    parse_ecb_csv,
    parse_fred_api_json,
    parse_fred_csv,
    parse_treasury_real_yield_csv,
)


class TestZoneClassification:
    @pytest.mark.parametrize(
        "value,expected_level",
        [
            (-1.20, 1),
            (-0.01, 1),
            (0.00, 2),
            (0.99, 2),
            (1.00, 3),
            (1.40, 3),
            (1.799, 3),
            (1.80, 4),
            (2.49, 4),
            (2.50, 5),
            (3.40, 5),
        ],
    )
    def test_real_yield_20y_boundaries(self, value: float, expected_level: int) -> None:
        spec = INDICATOR_BY_KEY["real_yield_20y"]
        assert classify_zone(spec, value).level == expected_level

    @pytest.mark.parametrize(
        "value,expected_level",
        [
            (250.0, 1),
            (324.9, 1),
            (325.0, 2),
            (399.9, 2),
            (400.0, 3),
            (450.0, 3),
            (499.9, 3),
            (500.0, 4),
            (699.9, 4),
            (700.0, 5),
            (1050.0, 5),
        ],
    )
    def test_hy_oas_boundaries(self, value: float, expected_level: int) -> None:
        spec = INDICATOR_BY_KEY["hy_oas"]
        assert classify_zone(spec, value).level == expected_level

    @pytest.mark.parametrize(
        "value,expected_level",
        [
            (0.98, 1),
            (1.0499, 1),
            (1.05, 2),
            (1.125, 2),
            (1.13, 3),
            (1.18, 3),
            (1.2199, 3),
            (1.22, 4),
            (1.2999, 4),
            (1.30, 5),
            (1.55, 5),
        ],
    )
    def test_eur_usd_continuous_boundaries(self, value: float, expected_level: int) -> None:
        spec = INDICATOR_BY_KEY["eur_usd"]
        assert classify_zone(spec, value).level == expected_level

    def test_no_gaps_across_dense_grid(self) -> None:
        for spec in INDICATORS:
            grid = np.linspace(-5.0, 2000.0, 5000)
            for v in grid:
                matches = [z for z in spec.zones if z.contains(float(v))]
                assert len(matches) == 1, f"{spec.key} value {v} matched {len(matches)} zones"


class TestParsersCacheAndFallbacks:
    def test_parse_treasury_real_yield_csv(self) -> None:
        raw = (
            'Date,"5 YR","7 YR","10 YR","20 YR","30 YR"\n'
            "12/18/2026,2.69,2.76,2.84,3.08,3.22\n"
            "01/03/2003,1.75,2.25,2.43,,\n"
            "12/17/2026,2.65,2.70,2.80,3.01,3.18\n"
        )
        s = parse_treasury_real_yield_csv(raw, column="20 YR")
        assert len(s) == 2
        assert s.index[0] == pd.Timestamp("2026-12-17")
        assert s.iloc[-1] == pytest.approx(3.08)

    def test_parse_fred_csv_handles_dots_and_scale(self) -> None:
        raw = (
            "observation_date,BAMLH0A0HYM2\n"
            "2025-01-02,3.15\n"
            "2025-01-03,.\n"
            "2025-01-06,3.20\n"
            "2025-01-06,3.25\n"
        )
        s = parse_fred_csv(raw, value_scale=100.0)
        assert len(s) == 2
        assert s.iloc[0] == pytest.approx(315.0)
        assert s.iloc[1] == pytest.approx(325.0)

    def test_parse_fred_api_json(self) -> None:
        payload = {
            "observations": [
                {"date": "2025-01-02", "value": "3.12"},
                {"date": "2025-01-03", "value": "."},
                {"date": "2025-01-06", "value": "3.45"},
            ]
        }
        s = parse_fred_api_json(payload, value_scale=100.0)
        assert len(s) == 2
        assert s.iloc[-1] == pytest.approx(345.0)

    def test_parse_ecb_csv(self) -> None:
        raw = (
            "KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n"
            "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2025-01-02,1.0321\n"
            "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2025-01-03,1.0298\n"
        )
        s = parse_ecb_csv(raw, value_scale=1.0)
        assert len(s) == 2
        assert s.iloc[-1] == pytest.approx(1.0298)

    def test_ecb_falls_back_to_fred_api_when_ecb_fails(self, tmp_path: Path) -> None:
        spec = INDICATOR_BY_KEY["eur_usd"]
        idx = pd.date_range("2024-01-02", periods=5, freq="B")
        fred_series = pd.Series([1.08, 1.09, 1.10, 1.11, 1.12], index=idx)

        payload = load_indicator(
            spec,
            force_refresh=True,
            fred_api_key="dummy_test_key",
            cache_dir=tmp_path,
            ecb_fetcher=lambda sid, scale: (_ for _ in ()).throw(ConnectionError("ECB down")),
            fred_api_fetcher=lambda sid, key, scale: fred_series,
        )
        assert not payload.from_cache
        assert not payload.is_stale
        assert "fallback" in payload.source_label.lower()
        assert payload.warning is not None
        assert len(payload.series) == 5

    def test_disk_cache_hit_and_stale_fallback(self, tmp_path: Path) -> None:
        spec = INDICATOR_BY_KEY["real_yield_20y"]
        idx = pd.date_range("2024-01-02", periods=10, freq="B")
        initial = pd.Series(np.linspace(1.5, 2.1, 10), index=idx)

        live = load_indicator(
            spec,
            force_refresh=True,
            cache_dir=tmp_path,
            treasury_fetcher=lambda col: initial,
        )
        assert not live.from_cache

        cached = load_indicator(
            spec,
            force_refresh=False,
            cache_dir=tmp_path,
            ttl_hours=6.0,
            treasury_fetcher=lambda col: (_ for _ in ()).throw(AssertionError("Should hit cache")),
        )
        assert cached.from_cache
        assert not cached.is_stale

        stale = load_indicator(
            spec,
            force_refresh=True,
            cache_dir=tmp_path,
            treasury_fetcher=lambda col: (_ for _ in ()).throw(ConnectionError("offline")),
        )
        assert stale.from_cache
        assert stale.is_stale
        assert stale.warning is not None
        assert len(stale.series) == 10

    def test_load_all_serves_stale_cache_and_refreshes_in_background(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading
        from datetime import datetime, timedelta, timezone

        import src.data_loader as dl

        idx = pd.date_range("2024-01-02", periods=10, freq="B")
        old_time = datetime.now(timezone.utc) - timedelta(hours=10)  # older than 6h TTL, younger than 72h
        for spec in INDICATORS:
            dl._save_to_cache(tmp_path, spec.key, pd.Series(np.linspace(1, 2, 10), index=idx), "test", old_time)

        refreshed: list[str] = []
        done = threading.Event()

        def fake_load_indicator(spec, **kwargs):  # type: ignore[no-untyped-def]
            assert kwargs["force_refresh"] is True
            refreshed.append(spec.key)
            if len(refreshed) == len(INDICATORS):
                done.set()

        monkeypatch.setattr(dl, "load_indicator", fake_load_indicator)
        result = dl.load_all_indicators(cache_dir=tmp_path, ttl_hours=6.0)

        assert set(result.payloads) == {s.key for s in INDICATORS}
        assert all(p.from_cache and p.is_stale and p.warning is None for p in result.payloads.values())
        assert done.wait(5.0)
        assert sorted(refreshed) == sorted(s.key for s in INDICATORS)

    def test_hy_oas_raises_missing_key_when_unconfigured(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.data_loader as dl

        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.setattr(dl, "ENV_FILE", tmp_path / ".env")
        spec = INDICATOR_BY_KEY["hy_oas"]
        with pytest.raises(MissingFredApiKeyError):
            load_indicator(spec, force_refresh=True, fred_api_key=None, cache_dir=tmp_path)

    def test_import_csv_to_cache_autoscales_hy_oas(self, tmp_path: Path) -> None:
        spec = INDICATOR_BY_KEY["hy_oas"]
        csv_pct = "observation_date,BAMLH0A0HYM2\n2025-01-02,3.15\n2025-01-03,3.30\n"
        p = import_csv_to_cache(spec, csv_pct, cache_dir=tmp_path)
        assert p.series.iloc[-1] == pytest.approx(330.0)

        # Already in bp -> stays in bp
        csv_bp = "observation_date,BAMLH0A0HYM2\n2025-01-02,315\n2025-01-03,330\n"
        p2 = import_csv_to_cache(spec, csv_bp, cache_dir=tmp_path)
        assert p2.series.iloc[-1] == pytest.approx(330.0)


class TestAnalyticsAndCharts:
    @staticmethod
    def _sample_series() -> dict[str, pd.Series]:
        rng = np.random.default_rng(42)
        idx = pd.date_range("2020-01-02", periods=600, freq="B")
        return {
            "real_yield_20y": pd.Series(1.4 + np.cumsum(rng.normal(0, 0.03, len(idx))), index=idx),
            "hy_oas": pd.Series(np.clip(440 + np.cumsum(rng.normal(0, 8, len(idx))), 250, 1100), index=idx),
            "eur_usd": pd.Series(np.clip(1.12 + np.cumsum(rng.normal(0, 0.004, len(idx))), 0.96, 1.38), index=idx),
        }

    def test_metrics_and_charts_build_cleanly(self) -> None:
        series_map = self._sample_series()
        for spec in INDICATORS:
            s = series_map[spec.key]
            win = filter_window(s, "1A")
            m = compute_indicator_metrics(spec, s, win)
            assert 0.0 <= m.percentile_all <= 100.0
            assert 0.0 <= m.zone_position_pct <= 100.0
            assert m.days_in_current_zone >= 1
            assert sum(o.pct_window for o in m.occupancy) == pytest.approx(100.0, abs=0.01)

            fig_ts = build_regime_timeseries_chart(spec, win, m)
            fig_dist = build_distribution_chart(spec, win, m)
            fig_occ = build_zone_occupancy_chart(spec, m)
            assert len(fig_ts.data) == 2
            assert len(fig_dist.data) == 1
            assert len(fig_occ.data) == 1

    def test_joint_analytics_3_and_2_factors(self) -> None:
        series_map = self._sample_series()
        joint3 = compute_joint_analytics(series_map, "3A")
        assert joint3.corr_changes.shape == (3, 3)
        assert joint3.corr_levels.shape == (3, 3)
        assert not joint3.rolling_corr_60d.empty

        fig_pct = build_joint_percentile_chart(joint3.percentiles_window)
        fig_hm = build_correlation_heatmap(joint3.corr_changes)
        fig_roll = build_rolling_correlation_chart(joint3.rolling_corr_60d)
        assert len(fig_pct.data) == 3
        assert len(fig_hm.data) == 1
        assert len(fig_roll.data) == 3

        # 2-factor partial mode (e.g., before FRED_API_KEY is entered)
        partial = {k: v for k, v in series_map.items() if k != "hy_oas"}
        joint2 = compute_joint_analytics(partial, "3A")
        assert joint2.corr_changes.shape == (2, 2)
        assert len(joint2.rolling_corr_60d.columns) == 1
