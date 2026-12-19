"""Minimalist Dark-Mode Macro Risk Monitor (Duration · HY Credit · USD FX)."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import IndicatorMetrics, compute_indicator_metrics, filter_window
from src.charts import PLOTLY_CONFIG, build_regime_timeseries_chart
from src.config import BASE_DIR, DEFAULT_WINDOW, INDICATOR_BY_KEY, INDICATORS, PALETTE, WINDOW_OPTIONS, IndicatorSpec
from src.data_loader import (
    LoadAllResult,
    SeriesPayload,
    import_csv_to_cache,
    load_all_indicators,
    resolve_fred_api_key,
    save_fred_api_key_to_env,
)

_FAVICON_PATH = BASE_DIR / "assets" / "favicon.png"

st.set_page_config(
    page_title="Monitor de Riesgos Macro",
    page_icon=str(_FAVICON_PATH) if _FAVICON_PATH.exists() else "📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CUSTOM_CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }}

    .stApp {{
        background-color: {PALETTE["bg"]};
        color: {PALETTE["text"]};
    }}

    .block-container {{
        max-width: 1360px;
        padding-top: 1.35rem;
        padding-bottom: 1.25rem;
    }}

    header[data-testid="stHeader"] {{
        background: transparent;
    }}

    /* Header block */
    .app-title {{
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: {PALETTE["text"]};
        margin: 0;
        line-height: 1.15;
    }}
    .app-subtitle {{
        font-size: 0.80rem;
        color: {PALETTE["text_muted"]};
        margin-top: 0.25rem;
        letter-spacing: 0.01em;
    }}

    /* Risk summary cards */
    .risk-card {{
        background: {PALETTE["surface"]};
        border: 1px solid {PALETTE["border"]};
        border-radius: 10px;
        padding: 1.05rem 1.15rem 0.95rem 1.15rem;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
        display: flex;
        flex-direction: column;
        min-height: 214px;
    }}
    .risk-card:hover {{
        border-color: {PALETTE["border_strong"]};
    }}
    .risk-card-active {{
        border-color: rgba(200, 162, 106, 0.58);
        box-shadow: 0 0 0 1px rgba(200, 162, 106, 0.16), 0 10px 24px -14px rgba(0, 0, 0, 0.75);
    }}
    .risk-card-pending {{
        border-style: dashed;
        border-color: rgba(200, 162, 106, 0.35);
    }}
    .risk-card-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.45rem;
    }}
    .risk-category {{
        font-size: 0.70rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: {PALETTE["text_dim"]};
    }}
    .zone-pill {{
        font-size: 0.70rem;
        font-weight: 600;
        padding: 0.16rem 0.52rem;
        border-radius: 999px;
        border: 1px solid;
        white-space: nowrap;
        max-width: 68%;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .risk-name {{
        font-size: 0.88rem;
        font-weight: 500;
        color: {PALETTE["text_muted"]};
        margin-bottom: 0.32rem;
    }}
    .risk-value-row {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.55rem;
    }}
    .risk-value {{
        font-size: 1.72rem;
        font-weight: 650;
        letter-spacing: -0.03em;
        font-variant-numeric: tabular-nums;
        color: {PALETTE["text"]};
        line-height: 1.1;
    }}
    .risk-meta-inline {{
        font-size: 0.76rem;
        font-variant-numeric: tabular-nums;
        color: {PALETTE["text_muted"]};
        text-align: right;
    }}
    .risk-meta-inline span {{
        margin-left: 0.55rem;
    }}

    /* 5-segment horizontal zone gauge */
    .zone-gauge-wrap {{
        position: relative;
        margin: 0.5rem 0 0.7rem 0;
    }}
    .zone-gauge {{
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 3px;
        height: 6px;
    }}
    .zone-seg {{
        border-radius: 2px;
        height: 100%;
    }}
    .zone-marker {{
        position: absolute;
        top: 50%;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        transform: translate(-50%, -50%);
        border: 2px solid {PALETTE["surface"]};
        box-shadow: 0 0 0 1px rgba(255,255,255,0.28);
    }}
    .risk-implication {{
        font-size: 0.79rem;
        line-height: 1.48;
        color: #CBD5E1;
        margin: 0;
        white-space: normal;
        overflow: visible;
    }}
    .risk-date {{
        font-size: 0.69rem;
        color: {PALETTE["text_dim"]};
        margin-top: auto;
        padding-top: 0.7rem;
        display: flex;
        justify-content: space-between;
    }}

    /* Unified chart toolbar divider */
    .chart-divider {{
        border: none;
        border-top: 1px solid {PALETTE["border"]};
        margin: 0.95rem 0 0.75rem 0;
    }}

    /* Align right-side segmented control flush right on desktop only */
    @media (min-width: 641px) {{
        div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:last-child div[data-testid="stButtonGroup"] {{
            justify-content: flex-end;
        }}
    }}

    /* Hide Streamlit's injected fullscreen button in the Plotly modebar */
    .modebar-btn[data-title="Fullscreen"],
    .modebar-btn[data-title="Close fullscreen"] {{
        display: none !important;
    }}

    /* Compact warning strip */
    .notice-strip {{
        background: rgba(200, 162, 106, 0.08);
        border: 1px solid rgba(200, 162, 106, 0.28);
        border-radius: 8px;
        padding: 0.52rem 0.85rem;
        font-size: 0.77rem;
        color: #E5D2B1;
        margin: 0.45rem 0 0.75rem 0;
    }}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

TAB_OPTIONS: tuple[str, ...] = tuple(spec.tab_label for spec in INDICATORS)


@st.cache_resource(ttl=15 * 60, max_entries=16, show_spinner=False)
def _cached_load(
    refresh_nonce: int,
    force_refresh: bool,
    has_fred_key: bool,
    _fred_api_key: str | None,
) -> LoadAllResult:
    # cache_resource (no pickle round-trip on every rerun). When a stale-while-revalidate
    # background thread finishes updating the Parquet cache, it clears this resource cache
    # immediately so the next interaction reads the fresh snapshot.
    _ = (refresh_nonce, has_fred_key)
    return load_all_indicators(
        force_refresh=force_refresh,
        fred_api_key=_fred_api_key,
        on_background_refresh=lambda _key: _cached_load.clear(),
    )


def _series_token(payload: SeriesPayload) -> tuple[str, str, int, str]:
    """Cheap content fingerprint used as cache key for derived metrics/figures."""
    s = payload.series
    return (payload.indicator_key, payload.fetched_at.isoformat(), len(s), str(s.index[-1]))


@st.cache_resource(max_entries=32, show_spinner=False)
def _cached_metrics(spec_key: str, token: tuple, _series: pd.Series) -> IndicatorMetrics:
    spec = INDICATOR_BY_KEY[spec_key]
    return compute_indicator_metrics(spec, _series)


@st.cache_resource(max_entries=64, show_spinner=False)
def _cached_chart(spec_key: str, window_key: str, token: tuple, _series: pd.Series) -> go.Figure:
    # Streamlit's plotly_chart does not mutate the figure, so sharing the instance is safe.
    spec = INDICATOR_BY_KEY[spec_key]
    metrics = _cached_metrics(spec_key, token, _series)
    return build_regime_timeseries_chart(spec, filter_window(_series, window_key), metrics)


def _trigger_reload(force: bool = True) -> None:
    _cached_load.clear()
    st.session_state["refresh_nonce"] = st.session_state.get("refresh_nonce", 0) + 1
    st.session_state["force_next_refresh"] = force


def _on_indicator_pill_change() -> None:
    picked = st.session_state.get("indicator_selector")
    if not picked:
        # Guard against Streamlit segmented_control deselection when clicking the active pill
        st.session_state["indicator_selector"] = st.session_state["active_tab_label"]
    else:
        st.session_state["active_tab_label"] = picked


def _on_window_pill_change() -> None:
    picked = st.session_state.get("window_selector")
    if not picked:
        st.session_state["window_selector"] = st.session_state["active_window"]
    else:
        st.session_state["active_window"] = picked


def _import_uploaded_csv(spec: IndicatorSpec, uploaded) -> None:
    """Import an uploaded CSV once. `st.file_uploader` keeps returning the same file on every
    rerun, so without this guard `import → st.rerun()` would loop forever."""
    if uploaded is None:
        return
    marker = f"{spec.key}:{uploaded.file_id}"
    if st.session_state.get("last_imported_upload") == marker:
        return
    try:
        import_csv_to_cache(spec, uploaded.getvalue().decode("utf-8", errors="replace"))
    except Exception as exc:
        st.error(f"No se pudo importar el CSV: {exc}")
        return
    st.session_state["last_imported_upload"] = marker
    _trigger_reload(force=False)
    st.rerun()


def _render_risk_card(
    spec: IndicatorSpec,
    metrics: IndicatorMetrics,
    payload: SeriesPayload,
    is_active: bool,
) -> str:
    zone = metrics.current_zone
    accent = zone.accent
    card_cls = "risk-card risk-card-active" if is_active else "risk-card"

    segments_html = []
    for z in spec.zones:
        z_active = z.level == zone.level
        bg = z.accent if z_active else "rgba(148, 163, 184, 0.16)"
        opacity = "0.90" if z_active else "1"
        segments_html.append(
            f'<div class="zone-seg" style="background:{bg};opacity:{opacity};" '
            f'title="{html.escape(z.name)} ({html.escape(z.range_label)})"></div>'
        )

    delta_1m = spec.format_delta(metrics.delta_1m)
    delta_1y = spec.format_delta(metrics.delta_1y)
    obs_date = metrics.current_date.strftime("%d/%m/%Y")

    return f"""
    <div class="{card_cls}">
        <div class="risk-card-top">
            <span class="risk-category">{html.escape(spec.risk_category)}</span>
            <span class="zone-pill" style="color:{accent};border-color:{accent}55;background:{accent}18;"
                  title="{html.escape(zone.name)}">
                {html.escape(zone.name)}
            </span>
        </div>
        <div class="risk-name">{html.escape(spec.short_title)}</div>
        <div class="risk-value-row">
            <div class="risk-value">{html.escape(spec.format_value(metrics.current_value))}</div>
            <div class="risk-meta-inline">
                <span>1M {html.escape(delta_1m)}</span>
                <span>1A {html.escape(delta_1y)}</span>
            </div>
        </div>
        <div class="zone-gauge-wrap">
            <div class="zone-gauge">{''.join(segments_html)}</div>
            <div class="zone-marker" style="left:{metrics.zone_position_pct:.1f}%;background:{accent};"></div>
        </div>
        <p class="risk-implication">{html.escape(zone.portfolio_implication)}</p>
        <div class="risk-date">
            <span>{html.escape(payload.source_label)}</span>
            <span>Dato: {obs_date}</span>
        </div>
    </div>
    """


def _render_pending_card(spec: IndicatorSpec, is_missing_key: bool, is_active: bool) -> str:
    pill_text = "Requiere FRED API Key" if is_missing_key else "Sin datos"
    msg = (
        "Configura tu clave gratuita de FRED en «⚙ Datos» o en la pestaña Crédito (o importa BAMLH0A0HYM2.csv)."
        if is_missing_key
        else "No se pudo conectar a la fuente oficial. Reintenta con el botón Refrescar."
    )
    active_cls = " risk-card-active" if is_active else ""
    return f"""
    <div class="risk-card risk-card-pending{active_cls}">
        <div class="risk-card-top">
            <span class="risk-category">{html.escape(spec.risk_category)}</span>
            <span class="zone-pill" style="color:{PALETTE['accent']};border-color:{PALETTE['accent']}55;background:{PALETTE['accent']}18;">
                {html.escape(pill_text)}
            </span>
        </div>
        <div class="risk-name">{html.escape(spec.short_title)}</div>
        <div class="risk-value-row">
            <div class="risk-value" style="color:{PALETTE['text_dim']};">—</div>
        </div>
        <p class="risk-implication">{html.escape(msg)}</p>
        <div class="risk-date">
            <span>{html.escape(spec.primary_source_label)}</span>
            <span>Pendiente</span>
        </div>
    </div>
    """


def _render_fred_setup_panel(spec: IndicatorSpec, error_msg: str, key_prefix: str) -> None:
    st.markdown(
        f'<div class="notice-strip">{html.escape(error_msg)}</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("**Opción 1 · API oficial de FRED (recomendada, gratuita)**")
        st.caption(
            "Obtén tu clave gratuita en [fred.stlouisfed.org/docs/api/api_key.html]"
            "(https://fred.stlouisfed.org/docs/api/api_key.html) y pégala aquí:"
        )
        api_in = st.text_input(
            "FRED_API_KEY",
            type="password",
            placeholder="32 caracteres alfanuméricos",
            key=f"{key_prefix}_api_input",
            label_visibility="collapsed",
        )
        persist = st.checkbox("Guardar en archivo local .env", value=True, key=f"{key_prefix}_persist")
        if st.button("Conectar FRED API", key=f"{key_prefix}_save_btn", type="primary"):
            if api_in.strip():
                st.session_state["fred_api_key"] = api_in.strip()
                if persist:
                    save_fred_api_key_to_env(api_in.strip())
                _trigger_reload(force=True)
                st.rerun()
            else:
                st.warning("Introduce una clave FRED_API_KEY válida.")

    with c2:
        st.markdown(f"**Opción 2 · Importar CSV oficial (`{spec.primary_series_id}.csv`)**")
        st.caption(
            "Si prefieres no usar clave, descarga el CSV desde la página de FRED de la serie "
            f"`{spec.primary_series_id}` y súbelo aquí (quedará guardado en caché local):"
        )
        uploaded = st.file_uploader(
            "Subir CSV de FRED",
            type=["csv"],
            key=f"{key_prefix}_csv_upload",
            label_visibility="collapsed",
        )
        _import_uploaded_csv(spec, uploaded)


@st.fragment
def _render_chart_section(result: LoadAllResult, rendered_card_tab: str) -> None:
    """Chart toolbar + main regime chart.
    Timeframe changes run inside this fragment; indicator changes sync with top cards."""
    payloads = result.payloads

    tb_left, tb_right = st.columns([1.8, 1.0], vertical_alignment="center")
    with tb_left:
        st.segmented_control(
            "Indicador",
            options=list(TAB_OPTIONS),
            label_visibility="collapsed",
            key="indicator_selector",
            on_change=_on_indicator_pill_change,
        )
    with tb_right:
        st.segmented_control(
            "Ventana temporal",
            options=list(WINDOW_OPTIONS),
            label_visibility="collapsed",
            key="window_selector",
            on_change=_on_window_pill_change,
        )

    active_tab = st.session_state["active_tab_label"]
    if active_tab != rendered_card_tab:
        # Sync active highlight on top summary cards when indicator changes
        st.rerun(scope="app")

    active_spec = next(
        (s for s in INDICATORS if s.tab_label == active_tab),
        INDICATORS[0],
    )
    window_key = st.session_state["active_window"]
    active_payload = payloads.get(active_spec.key)

    if active_payload is None:
        _render_fred_setup_panel(
            active_spec,
            result.errors.get(active_spec.key) or f"Sin datos disponibles para {active_spec.short_title}.",
            key_prefix=f"tab_{active_spec.key}",
        )
        return

    fig_ts = _cached_chart(active_spec.key, window_key, _series_token(active_payload), active_payload.series)
    st.plotly_chart(fig_ts, width="stretch", config=PLOTLY_CONFIG)


def main() -> None:
    if "refresh_nonce" not in st.session_state:
        st.session_state["refresh_nonce"] = 0
    if "force_next_refresh" not in st.session_state:
        st.session_state["force_next_refresh"] = False
    if "active_tab_label" not in st.session_state:
        st.session_state["active_tab_label"] = INDICATORS[0].tab_label
    if "active_window" not in st.session_state:
        st.session_state["active_window"] = DEFAULT_WINDOW
    if "indicator_selector" not in st.session_state:
        st.session_state["indicator_selector"] = st.session_state["active_tab_label"]
    if "window_selector" not in st.session_state:
        st.session_state["window_selector"] = st.session_state["active_window"]

    secret_key: str | None = None
    try:
        raw_secret = st.secrets.get("FRED_API_KEY")
        secret_key = str(raw_secret).strip() if raw_secret else None
    except Exception:
        secret_key = None

    managed_by_secrets = bool(secret_key)
    active_fred_key = secret_key if managed_by_secrets else resolve_fred_api_key(st.session_state.get("fred_api_key"))

    # Compact horizontal header bar (hide ⚙ Datos when key is managed via Streamlit Secrets)
    if managed_by_secrets:
        h_left, h_ref = st.columns([4.1, 0.62], vertical_alignment="center")
        h_cfg = None
    else:
        h_left, h_cfg, h_ref = st.columns([3.5, 0.58, 0.62], vertical_alignment="center")

    with h_left:
        st.markdown(
            """
            <div>
                <div class="app-title">Monitor de Riesgos Macro</div>
                <div class="app-subtitle">Duración (US 20Y Real) · Crédito (US HY OAS) · Divisa USD (EUR/USD)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if h_cfg is not None:
        with h_cfg:
            with st.popover("⚙ Datos", width="stretch"):
                st.markdown("**Configuración de fuentes oficiales**")
                key_status = "Configurada" if active_fred_key else "No configurada"
                st.caption(f"US Treasury (20Y Real) y BCE (EUR/USD): activos sin clave · FRED API Key: **{key_status}**")
                new_key = st.text_input(
                    "FRED_API_KEY",
                    type="password",
                    placeholder="Clave gratuita de FRED API",
                    key="popover_fred_key",
                )
                save_env = st.checkbox("Guardar en .env", value=True, key="popover_save_env")
                if st.button("Guardar clave", width="stretch", key="popover_save_btn"):
                    if new_key.strip():
                        st.session_state["fred_api_key"] = new_key.strip()
                        if save_env:
                            save_fred_api_key_to_env(new_key.strip())
                        _trigger_reload(force=True)
                        st.rerun()
                st.divider()
                hy_spec = INDICATOR_BY_KEY["hy_oas"]
                csv_file = st.file_uploader(
                    "Importar BAMLH0A0HYM2.csv (opcional)",
                    type=["csv"],
                    key="popover_csv_upload",
                )
                _import_uploaded_csv(hy_spec, csv_file)
    with h_ref:
        if st.button("↻ Refrescar", width="stretch", help="Descargar datos más recientes"):
            _trigger_reload(force=True)

    force_refresh = bool(st.session_state["force_next_refresh"])
    st.session_state["force_next_refresh"] = False

    with st.spinner("Cargando series oficiales (US Treasury · BCE · FRED)..."):
        result = _cached_load(
            st.session_state["refresh_nonce"],
            force_refresh,
            bool(active_fred_key),
            active_fred_key,
        )

    payloads = result.payloads

    warnings = [p.warning for p in payloads.values() if p.warning]
    if warnings:
        st.markdown(
            f'<div class="notice-strip">{" · ".join(html.escape(w) for w in warnings)}</div>',
            unsafe_allow_html=True,
        )

    active_tab = st.session_state["active_tab_label"]

    # Top summary cards (3 columns — independent of chart timeframe, active card highlighted)
    st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
    card_cols = st.columns(3, gap="medium")
    for col, spec in zip(card_cols, INDICATORS):
        is_active = active_tab == spec.tab_label
        with col:
            if spec.key in payloads:
                payload = payloads[spec.key]
                metrics = _cached_metrics(spec.key, _series_token(payload), payload.series)
                st.markdown(
                    _render_risk_card(spec, metrics, payload, is_active=is_active),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    _render_pending_card(
                        spec,
                        is_missing_key=spec.key in result.missing_fred_keys,
                        is_active=is_active,
                    ),
                    unsafe_allow_html=True,
                )

    # Unified chart toolbar: indicator selector (left) + timeframe selector (right)
    st.markdown('<hr class="chart-divider" />', unsafe_allow_html=True)
    _render_chart_section(result, rendered_card_tab=active_tab)


if __name__ == "__main__":
    main()
