"""Resilient concurrent data loader for US Treasury, ECB, and official FRED API with Parquet cache."""

from __future__ import annotations

import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import BASE_DIR, CACHE_DIR, CACHE_TTL_HOURS, INDICATORS, SEED_DIR, IndicatorSpec

TREASURY_REAL_YIELD_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/all/all"
)
ECB_CSV_URL = "https://data-api.ecb.europa.eu/service/data/{series_id}"
FRED_API_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
REQUEST_TIMEOUT: tuple[float, float] = (8.0, 25.0)
ENV_FILE = BASE_DIR / ".env"

# Stale-while-revalidate: an expired disk snapshot younger than this is served instantly while a
# background thread refreshes it, so no user ever waits on a slow upstream API for routine refreshes.
MAX_STALE_SERVE_HOURS = 72.0
_BG_REFRESH_LOCK = threading.Lock()
_BG_REFRESH_INFLIGHT: set[str] = set()


class DataLoadError(RuntimeError):
    """Raised when neither live sources nor local cache can provide a series."""


class MissingFredApiKeyError(DataLoadError):
    """Raised when FRED official API is required and no FRED_API_KEY is configured."""


@dataclass(frozen=True)
class SeriesPayload:
    """Loaded time series along with provenance and cache metadata."""

    indicator_key: str
    series: pd.Series  # DatetimeIndex (sorted, unique), float64 values
    source_label: str
    fetched_at: datetime
    from_cache: bool
    is_stale: bool
    warning: str | None = None


@dataclass(frozen=True)
class LoadAllResult:
    """Aggregate result of loading all indicators, supporting partial availability."""

    payloads: dict[str, SeriesPayload]
    errors: dict[str, str]
    missing_fred_keys: tuple[str, ...]


def resolve_fred_api_key(explicit_key: str | None = None) -> str | None:
    """Resolve FRED_API_KEY from explicit input, env var, or local .env file."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=False)
    env_val = os.environ.get("FRED_API_KEY", "").strip()
    return env_val or None


def save_fred_api_key_to_env(api_key: str, env_path: Path = ENV_FILE) -> None:
    """Persist FRED_API_KEY cleanly into local .env file and current process env."""
    cleaned = api_key.strip()
    os.environ["FRED_API_KEY"] = cleaned

    lines: list[str] = []
    replaced = False
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("FRED_API_KEY="):
                lines.append(f"FRED_API_KEY={cleaned}")
                replaced = True
            else:
                lines.append(line)
    if not replaced:
        lines.append(f"FRED_API_KEY={cleaned}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "MacroRiskMonitor/1.0 (Streamlit; Python requests)",
            "Accept": "application/json,text/csv,text/plain,*/*",
        }
    )
    return session


def _clean_series(
    dates_raw: pd.Series,
    values_raw: pd.Series,
    value_scale: float = 1.0,
) -> pd.Series:
    dates = pd.to_datetime(dates_raw, errors="coerce")
    values = pd.to_numeric(values_raw, errors="coerce") * value_scale

    frame = pd.DataFrame({"date": dates, "value": values}).dropna(subset=["date", "value"])
    frame = frame[np.isfinite(frame["value"])]
    if frame.empty:
        raise ValueError("La serie descargada no contiene observaciones válidas.")

    frame = frame.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return pd.Series(
        frame["value"].to_numpy(dtype=np.float64),
        index=pd.DatetimeIndex(frame["date"], name="date"),
        name="value",
    )


def parse_treasury_real_yield_csv(csv_text: str, column: str = "20 YR") -> pd.Series:
    """Parse U.S. Department of the Treasury Daily Real Yield Curve CSV."""
    if not csv_text or not csv_text.strip():
        raise ValueError("Respuesta CSV vacía de US Treasury.")

    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    if "Date" not in df.columns or column not in df.columns:
        raise ValueError(f"Columnas esperadas ('Date', '{column}') no encontradas en US Treasury: {list(df.columns)}.")

    return _clean_series(df["Date"], df[column], value_scale=1.0)


def parse_ecb_csv(csv_text: str, value_scale: float = 1.0) -> pd.Series:
    """Parse ECB SDMX CSV (`TIME_PERIOD` + `OBS_VALUE`) into a clean Series."""
    if not csv_text or not csv_text.strip():
        raise ValueError("Respuesta CSV vacía del BCE.")

    df = pd.read_csv(io.StringIO(csv_text))
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        raise ValueError(f"Columnas esperadas no encontradas en BCE: {list(df.columns)}.")

    return _clean_series(df["TIME_PERIOD"], df["OBS_VALUE"], value_scale=value_scale)


def parse_fred_csv(csv_text: str, value_scale: float = 1.0) -> pd.Series:
    """Parse a standard FRED exported CSV (`observation_date`/`DATE` + value column)."""
    if not csv_text or not csv_text.strip():
        raise ValueError("Archivo CSV vacío.")

    df = pd.read_csv(io.StringIO(csv_text), na_values=[".", "", "NA", "NaN"])
    if df.shape[1] < 2:
        raise ValueError(f"Formato CSV inesperado: columnas {list(df.columns)}.")

    return _clean_series(df.iloc[:, 0], df.iloc[:, 1], value_scale=value_scale)


def parse_fred_api_json(payload: dict[str, Any], value_scale: float = 1.0) -> pd.Series:
    """Parse official FRED Web Services JSON observations payload."""
    observations = payload.get("observations")
    if not isinstance(observations, list) or not observations:
        msg = payload.get("error_message", "Respuesta vacía de FRED API.")
        raise ValueError(str(msg))

    dates = pd.Series([obs.get("date") for obs in observations])
    raw_vals = pd.Series([None if obs.get("value") == "." else obs.get("value") for obs in observations])
    return _clean_series(dates, raw_vals, value_scale=value_scale)


def fetch_treasury_real_yield(
    column: str = "20 YR",
    session: requests.Session | None = None,
) -> pd.Series:
    """Download official U.S. Treasury Daily Par Real Yield Curve Rates CSV (no API key)."""
    sess = session or _build_session()
    resp = sess.get(
        TREASURY_REAL_YIELD_URL,
        params={
            "type": "daily_treasury_real_yield_curve",
            "field_tdr_date_value": "all",
            "_format": "csv",
        },
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return parse_treasury_real_yield_csv(resp.text, column=column)


def fetch_ecb_series(
    series_id: str,
    value_scale: float = 1.0,
    session: requests.Session | None = None,
) -> pd.Series:
    """Download a daily series from the ECB Data Portal public CSV endpoint (no API key)."""
    sess = session or _build_session()
    url = ECB_CSV_URL.format(series_id=series_id)
    resp = sess.get(
        url,
        params={"format": "csvdata", "detail": "dataonly"},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return parse_ecb_csv(resp.text, value_scale=value_scale)


def fetch_fred_api_series(
    series_id: str,
    api_key: str,
    value_scale: float = 1.0,
    session: requests.Session | None = None,
) -> pd.Series:
    """Download a daily series from the official St. Louis Fed FRED Web Services API."""
    if not api_key or not api_key.strip():
        raise MissingFredApiKeyError("Se requiere FRED_API_KEY para consultar api.stlouisfed.org.")

    sess = session or _build_session()
    resp = sess.get(
        FRED_API_OBSERVATIONS_URL,
        params={
            "series_id": series_id,
            "api_key": api_key.strip(),
            "file_type": "json",
        },
        timeout=REQUEST_TIMEOUT,
    )
    if resp.status_code == 400:
        detail = ""
        try:
            detail = resp.json().get("error_message", "")
        except Exception:
            detail = resp.text[:160]
        raise ValueError(f"FRED API rechazó la petición ({detail or 'API key inválida'}).")
    resp.raise_for_status()
    return parse_fred_api_json(resp.json(), value_scale=value_scale)


def _cache_paths(cache_dir: Path, key: str) -> tuple[Path, Path]:
    return cache_dir / f"{key}.parquet", cache_dir / f"{key}.meta.json"


def _save_to_cache(
    cache_dir: Path,
    key: str,
    series: pd.Series,
    source_label: str,
    fetched_at: datetime,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path, meta_path = _cache_paths(cache_dir, key)

    # Unique temp names so a background refresh and a user-forced refresh never collide
    tag = f"{os.getpid()}.{threading.get_ident()}"
    tmp_parquet = parquet_path.with_name(f"{parquet_path.name}.{tag}.tmp")
    tmp_meta = meta_path.with_name(f"{meta_path.name}.{tag}.tmp")

    df = pd.DataFrame({"value": series.to_numpy(dtype=np.float64)}, index=series.index)
    df.to_parquet(tmp_parquet, engine="pyarrow")
    os.replace(tmp_parquet, parquet_path)

    meta = {
        "indicator_key": key,
        "source_label": source_label,
        "fetched_at": fetched_at.isoformat(),
        "last_obs_date": series.index[-1].strftime("%Y-%m-%d"),
        "rows": int(len(series)),
    }
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)


def _read_snapshot_files(directory: Path, key: str) -> tuple[pd.Series, str, datetime] | None:
    parquet_path, meta_path = _cache_paths(directory, key)
    if not parquet_path.exists() or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        df = pd.read_parquet(parquet_path, engine="pyarrow")
        if df.empty or "value" not in df.columns:
            return None
        series = df["value"].astype(np.float64)
        series.index = pd.DatetimeIndex(series.index, name="date")
        series = series.sort_index()
        fetched_at = datetime.fromisoformat(meta["fetched_at"])
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        source_label = str(meta.get("source_label", "Caché local"))
        return series, source_label, fetched_at
    except Exception:
        return None


def _resolve_seed_dir(cache_dir: Path, seed_dir: Path | None) -> Path | None:
    if seed_dir is not None:
        return seed_dir
    return SEED_DIR if cache_dir == CACHE_DIR else None


def _load_from_cache(
    cache_dir: Path,
    key: str,
    seed_dir: Path | None = None,
) -> tuple[pd.Series, str, datetime] | None:
    snapshot = _read_snapshot_files(cache_dir, key)
    if snapshot is not None:
        return snapshot
    effective_seed = _resolve_seed_dir(cache_dir, seed_dir)
    if effective_seed is not None:
        return _read_snapshot_files(effective_seed, key)
    return None


def import_csv_to_cache(
    spec: IndicatorSpec,
    csv_text: str,
    *,
    cache_dir: Path = CACHE_DIR,
) -> SeriesPayload:
    """Import an official CSV file (e.g., BAMLH0A0HYM2.csv from FRED) into local Parquet cache."""
    # Auto-detect whether HY OAS CSV is already in bp (median > 50) or % (FRED native)
    raw_series = parse_fred_csv(csv_text, value_scale=1.0)
    scale = spec.value_scale
    if spec.key == "hy_oas" and float(raw_series.median()) > 50.0:
        scale = 1.0
    series = raw_series * scale

    now = datetime.now(timezone.utc)
    source_label = f"CSV importado ({spec.primary_series_id})"
    _save_to_cache(cache_dir, spec.key, series, source_label, now)
    return SeriesPayload(
        indicator_key=spec.key,
        series=series,
        source_label=source_label,
        fetched_at=now,
        from_cache=True,
        is_stale=False,
    )


def _is_cache_fresh(fetched_at: datetime, ttl_hours: float, now: datetime) -> bool:
    age_seconds = (now - fetched_at).total_seconds()
    return 0 <= age_seconds < ttl_hours * 3600.0


def load_indicator(
    spec: IndicatorSpec,
    *,
    force_refresh: bool = False,
    fred_api_key: str | None = None,
    cache_dir: Path = CACHE_DIR,
    seed_dir: Path | None = None,
    ttl_hours: float = CACHE_TTL_HOURS,
    treasury_fetcher: Callable[[str], pd.Series] | None = None,
    ecb_fetcher: Callable[[str, float], pd.Series] | None = None,
    fred_api_fetcher: Callable[[str, str, float], pd.Series] | None = None,
) -> SeriesPayload:
    """Load a single indicator using disk cache (or versioned seed), official APIs, and graceful fallbacks."""
    now = datetime.now(timezone.utc)
    cached = _load_from_cache(cache_dir, spec.key, seed_dir=seed_dir)
    api_key = resolve_fred_api_key(fred_api_key)

    if not force_refresh and cached is not None:
        c_series, c_source, c_fetched = cached
        if _is_cache_fresh(c_fetched, ttl_hours, now):
            return SeriesPayload(
                indicator_key=spec.key,
                series=c_series,
                source_label=c_source,
                fetched_at=c_fetched,
                from_cache=True,
                is_stale=False,
            )

    session = _build_session()
    _treasury = treasury_fetcher or (lambda col: fetch_treasury_real_yield(col, session=session))
    _ecb = ecb_fetcher or (lambda sid, scale: fetch_ecb_series(sid, scale, session=session))
    _fred_api = fred_api_fetcher or (
        lambda sid, key, scale: fetch_fred_api_series(sid, key, scale, session=session)
    )

    errors: list[str] = []
    warning: str | None = None
    series: pd.Series | None = None
    source_label = spec.primary_source_label
    missing_key = False

    if spec.source_kind == "treasury_with_fred_fallback":
        try:
            series = _treasury(spec.primary_series_id)
            source_label = spec.primary_source_label
        except Exception as exc_tr:
            errors.append(f"US Treasury: {exc_tr}")
            if spec.fallback_series_id and api_key:
                try:
                    series = _fred_api(spec.fallback_series_id, api_key, spec.value_scale)
                    source_label = f"FRED API ({spec.fallback_series_id} · fallback Treasury)"
                    warning = "US Treasury no disponible temporalmente; usando respaldo oficial FRED API."
                except Exception as exc_fred:
                    errors.append(f"FRED API ({spec.fallback_series_id}): {exc_fred}")

    elif spec.source_kind == "ecb_with_fred_fallback":
        try:
            series = _ecb(spec.primary_series_id, spec.value_scale)
            source_label = spec.primary_source_label
        except Exception as exc_ecb:
            errors.append(f"BCE ({spec.primary_series_id}): {exc_ecb}")
            if spec.fallback_series_id and api_key:
                try:
                    series = _fred_api(spec.fallback_series_id, api_key, spec.value_scale)
                    source_label = f"FRED API ({spec.fallback_series_id} · fallback BCE)"
                    warning = (
                        "API del BCE no disponible temporalmente; "
                        f"usando respaldo oficial FRED API ({spec.fallback_series_id})."
                    )
                except Exception as exc_fred:
                    errors.append(f"FRED API ({spec.fallback_series_id}): {exc_fred}")

    elif spec.source_kind == "fred_api":
        if not api_key:
            missing_key = True
            errors.append(
                "FRED API requiere una clave gratuita (FRED_API_KEY) para descargar BAMLH0A0HYM2."
            )
        else:
            try:
                series = _fred_api(spec.primary_series_id, api_key, spec.value_scale)
                source_label = spec.primary_source_label
            except Exception as exc_fred:
                errors.append(f"FRED API ({spec.primary_series_id}): {exc_fred}")

    if series is not None:
        try:
            _save_to_cache(cache_dir, spec.key, series, source_label, now)
        except Exception:
            pass
        return SeriesPayload(
            indicator_key=spec.key,
            series=series,
            source_label=source_label,
            fetched_at=now,
            from_cache=False,
            is_stale=False,
            warning=warning,
        )

    # Graceful fallback to disk cache if live fetch failed or API key not set
    if cached is not None:
        c_series, c_source, c_fetched = cached
        return SeriesPayload(
            indicator_key=spec.key,
            series=c_series,
            source_label=f"{c_source} (caché local)",
            fetched_at=c_fetched,
            from_cache=True,
            is_stale=True,
            warning=(
                f"Mostrando último snapshot local de {spec.short_title} "
                f"({c_series.index[-1].strftime('%d/%m/%Y')})."
            ),
        )

    detail = " | ".join(errors) or "Error desconocido"
    if missing_key:
        raise MissingFredApiKeyError(detail)
    raise DataLoadError(f"No se pudo cargar {spec.short_title}: {detail}")


def _refresh_in_background(
    spec: IndicatorSpec,
    *,
    fred_api_key: str | None,
    cache_dir: Path,
    seed_dir: Path | None,
    ttl_hours: float,
    on_complete: Callable[[str], None] | None = None,
) -> bool:
    """Fire-and-forget live refresh of one indicator into the disk cache (deduplicated per key)."""
    with _BG_REFRESH_LOCK:
        if spec.key in _BG_REFRESH_INFLIGHT:
            return False
        _BG_REFRESH_INFLIGHT.add(spec.key)

    def _run() -> None:
        try:
            load_indicator(
                spec,
                force_refresh=True,
                fred_api_key=fred_api_key,
                cache_dir=cache_dir,
                seed_dir=seed_dir,
                ttl_hours=ttl_hours,
            )
            if on_complete is not None:
                try:
                    on_complete(spec.key)
                except Exception:
                    pass
        except Exception:
            pass  # Keep serving the existing snapshot; next cycle will retry
        finally:
            with _BG_REFRESH_LOCK:
                _BG_REFRESH_INFLIGHT.discard(spec.key)

    threading.Thread(target=_run, name=f"refresh-{spec.key}", daemon=True).start()
    return True


def _load_indicator_fast(
    spec: IndicatorSpec,
    *,
    force_refresh: bool,
    fred_api_key: str | None,
    cache_dir: Path,
    seed_dir: Path | None,
    ttl_hours: float,
    stale_while_revalidate: bool,
    max_stale_hours: float,
    on_background_refresh: Callable[[str], None] | None = None,
) -> SeriesPayload:
    """Serve from disk when possible (fresh, or moderately stale + background refresh); else block."""
    if stale_while_revalidate and not force_refresh:
        cached = _load_from_cache(cache_dir, spec.key, seed_dir=seed_dir)
        if cached is not None:
            c_series, c_source, c_fetched = cached
            now = datetime.now(timezone.utc)
            fresh = _is_cache_fresh(c_fetched, ttl_hours, now)
            if fresh or _is_cache_fresh(c_fetched, max_stale_hours, now):
                if not fresh:
                    _refresh_in_background(
                        spec,
                        fred_api_key=fred_api_key,
                        cache_dir=cache_dir,
                        seed_dir=seed_dir,
                        ttl_hours=ttl_hours,
                        on_complete=on_background_refresh,
                    )
                return SeriesPayload(
                    indicator_key=spec.key,
                    series=c_series,
                    source_label=c_source,
                    fetched_at=c_fetched,
                    from_cache=True,
                    is_stale=not fresh,
                )
    return load_indicator(
        spec,
        force_refresh=force_refresh,
        fred_api_key=fred_api_key,
        cache_dir=cache_dir,
        seed_dir=seed_dir,
        ttl_hours=ttl_hours,
    )


def load_all_indicators(
    *,
    force_refresh: bool = False,
    fred_api_key: str | None = None,
    cache_dir: Path = CACHE_DIR,
    seed_dir: Path | None = None,
    ttl_hours: float = CACHE_TTL_HOURS,
    stale_while_revalidate: bool = True,
    max_stale_hours: float = MAX_STALE_SERVE_HOURS,
    on_background_refresh: Callable[[str], None] | None = None,
) -> LoadAllResult:
    """Load all 3 macro risk indicators concurrently without failing the whole app on 1 missing key."""
    payloads: dict[str, SeriesPayload] = {}
    errors: dict[str, str] = {}
    missing_fred_keys: list[str] = []

    with ThreadPoolExecutor(max_workers=len(INDICATORS)) as pool:
        futures = {
            spec.key: pool.submit(
                _load_indicator_fast,
                spec,
                force_refresh=force_refresh,
                fred_api_key=fred_api_key,
                cache_dir=cache_dir,
                seed_dir=seed_dir,
                ttl_hours=ttl_hours,
                stale_while_revalidate=stale_while_revalidate,
                max_stale_hours=max_stale_hours,
                on_background_refresh=on_background_refresh,
            )
            for spec in INDICATORS
        }
        for key, future in futures.items():
            try:
                payloads[key] = future.result()
            except MissingFredApiKeyError as exc:
                missing_fred_keys.append(key)
                errors[key] = str(exc)
            except Exception as exc:
                errors[key] = str(exc)

    return LoadAllResult(
        payloads=payloads,
        errors=errors,
        missing_fred_keys=tuple(missing_fred_keys),
    )
