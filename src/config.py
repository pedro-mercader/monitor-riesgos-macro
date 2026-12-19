"""Domain configuration: risk indicators, zone maps (from PDFs), and dark palette."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_TTL_HOURS = 6.0

WINDOW_OPTIONS: tuple[str, ...] = ("1A", "3A", "5A", "10A", "Máx")
DEFAULT_WINDOW = "5A"

# Minimalist dark institutional palette
PALETTE = {
    "bg": "#0B0F17",
    "surface": "#111827",
    "surface_alt": "#161F30",
    "border": "#1F2937",
    "border_strong": "#334155",
    "text": "#F3F4F6",
    "text_muted": "#9CA3AF",
    "text_dim": "#6B7280",
    "grid": "#1E293B",
    "line": "#F1F5F9",
    "accent": "#C8A26A",
}

# Semantic 5-tier zone colors (Zone 1 unfavorable asymmetry -> Zone 3 equilibrium -> Zone 5 historic opportunity)
ZONE_COLORS: dict[int, tuple[str, str]] = {
    1: ("#F87171", "rgba(248, 113, 113, 0.09)"),  # Coral red
    2: ("#FBBF24", "rgba(251, 191, 36, 0.06)"),   # Muted amber
    3: ("#C8A26A", "rgba(200, 162, 106, 0.12)"),  # Institutional bronze (equilibrium)
    4: ("#38BDF8", "rgba(56, 189, 248, 0.07)"),   # Calm sky cyan
    5: ("#34D399", "rgba(52, 211, 153, 0.09)"),   # Emerald teal
}


@dataclass(frozen=True)
class ZoneSpec:
    """Single regime band within an indicator's 5-tier zone map."""

    level: int  # 1..5
    name: str
    subtitle: str
    range_label: str
    low: float | None   # Inclusive lower bound (None = -inf)
    high: float | None  # Exclusive upper bound (None = +inf)
    economic_interpretation: str
    portfolio_implication: str
    is_equilibrium: bool = False

    @property
    def accent(self) -> str:
        return ZONE_COLORS[self.level][0]

    @property
    def band_fill(self) -> str:
        return ZONE_COLORS[self.level][1]

    def contains(self, value: float) -> bool:
        if self.low is not None and value < self.low:
            return False
        if self.high is not None and value >= self.high:
            return False
        return True


@dataclass(frozen=True)
class IndicatorSpec:
    """Metadata, data-source spec, formatting, and zone map for a risk factor."""

    key: str
    risk_category: str
    short_title: str
    title: str
    subtitle: str
    tab_label: str
    unit: str
    decimals: int
    delta_unit: str
    delta_scale: float
    delta_decimals: int
    source_kind: Literal["treasury_with_fred_fallback", "fred_api", "ecb_with_fred_fallback"]
    primary_series_id: str
    primary_source_label: str
    fallback_series_id: str | None
    value_scale: float
    equilibrium_ref: float
    equilibrium_label: str
    secondary_ref_line: tuple[float, str] | None
    chart_color: str
    zones: tuple[ZoneSpec, ...]

    def format_value(self, value: float) -> str:
        formatted = f"{value:,.{self.decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
        if self.unit == "%":
            return f"{formatted}%"
        if self.unit == "pb":
            return f"{formatted} pb"
        return formatted

    def format_delta(self, delta: float | None) -> str:
        if delta is None:
            return "—"
        scaled = delta * self.delta_scale
        sign = "+" if scaled > 0 else ""
        formatted = (
            f"{scaled:,.{self.delta_decimals}f}"
            .replace(",", "X")
            .replace(".", ",")
            .replace("X", ".")
        )
        suffix = f" {self.delta_unit}" if self.delta_unit else ""
        return f"{sign}{formatted}{suffix}"


INDICATORS: tuple[IndicatorSpec, ...] = (
    IndicatorSpec(
        key="real_yield_20y",
        risk_category="Riesgo Duración",
        short_title="US 20Y Real Yield",
        title="US 20Y Real Yield (TIPS)",
        subtitle="Bonos ligados a la inflación USD · US Treasury / FRED DFII20",
        tab_label="Duración · 20Y Real",
        unit="%",
        decimals=2,
        delta_unit="pb",
        delta_scale=100.0,
        delta_decimals=0,
        source_kind="treasury_with_fred_fallback",
        primary_series_id="20 YR",
        primary_source_label="US Treasury (20Y Real)",
        fallback_series_id="DFII20",
        value_scale=1.0,
        equilibrium_ref=1.40,
        equilibrium_label="Equilibrio neutral r* (~1,40%)",
        secondary_ref_line=None,
        chart_color="#60A5FA",
        zones=(
            ZoneSpec(
                level=1,
                name="Represión financiera",
                subtitle="Tipos reales negativos",
                range_label="< 0,00%",
                low=None,
                high=0.00,
                economic_interpretation=(
                    "Política monetaria ultralaxa (QE), tipos oficiales anclados cerca de cero "
                    "y demanda forzada de activos refugio."
                ),
                portfolio_implication=(
                    "Bonos largos caros en términos reales; alta vulnerabilidad de duración "
                    "ante cualquier normalización de tipos."
                ),
            ),
            ZoneSpec(
                level=2,
                name="Condiciones acomodaticias",
                subtitle="Tipos reales bajos",
                range_label="0,00% – 1,00%",
                low=0.00,
                high=1.00,
                economic_interpretation=(
                    "Crecimiento moderado, postura monetaria suave de la FED y abundancia "
                    "de liquidez global."
                ),
                portfolio_implication=(
                    "Coste de oportunidad bajo para activos de riesgo; rentabilidad real futura "
                    "muy limitada en bonos soberanos largos."
                ),
            ),
            ZoneSpec(
                level=3,
                name="Banda de equilibrio estructural",
                subtitle="Tipo real neutral (r*)",
                range_label="1,00% – 1,80%",
                low=1.00,
                high=1.80,
                economic_interpretation=(
                    "Rango coherente con el crecimiento potencial de EE. UU., la productividad "
                    "a largo plazo y una política monetaria neutral."
                ),
                portfolio_implication=(
                    "Valoración justa: los TIPS a 20 años preservan poder adquisitivo y ofrecen "
                    "una prima real razonable sin exceso de restricción."
                ),
                is_equilibrium=True,
            ),
            ZoneSpec(
                level=4,
                name="Política restrictiva",
                subtitle="Tipos reales elevados",
                range_label="1,80% – 2,50%",
                low=1.80,
                high=2.50,
                economic_interpretation=(
                    "FED en modo restrictivo para contener presiones inflacionarias, fuerte "
                    "crecimiento real o prima fiscal por emisión de deuda."
                ),
                portfolio_implication=(
                    "Punto de entrada muy atractivo para asegurar rentabilidad real a largo plazo; "
                    "mayor presión sobre valoraciones de renta variable."
                ),
            ),
            ZoneSpec(
                level=5,
                name="Estrés de liquidez / Restricción extrema",
                subtitle="Máximos de ciclo",
                range_label="> 2,50%",
                low=2.50,
                high=None,
                economic_interpretation=(
                    "Endurecimiento financiero severo, tensiones de financiación del Tesoro "
                    "o shock de liquidez en el mercado de bonos."
                ),
                portfolio_implication=(
                    "Oportunidad histórica para fijar rentas reales elevadas durante dos décadas "
                    "con alta asimetría favorable si los tipos ceden."
                ),
            ),
        ),
    ),
    IndicatorSpec(
        key="hy_oas",
        risk_category="Riesgo Crédito HY",
        short_title="US High Yield OAS",
        title="US High Yield OAS",
        subtitle="ICE BofA US HY Option-Adjusted Spread · FRED BAMLH0A0HYM2",
        tab_label="Crédito · US HY OAS",
        unit="pb",
        decimals=0,
        delta_unit="pb",
        delta_scale=1.0,
        delta_decimals=0,
        source_kind="fred_api",
        primary_series_id="BAMLH0A0HYM2",
        primary_source_label="FRED API (BAMLH0A0HYM2)",
        fallback_series_id=None,
        value_scale=100.0,  # FRED publishes in percentage points; convert to basis points
        equilibrium_ref=450.0,
        equilibrium_label="Mediana histórica (~450 pb)",
        secondary_ref_line=(800.0, "Referencia estrés agudo (800 pb)"),
        chart_color="#C084FC",
        zones=(
            ZoneSpec(
                level=1,
                name="Complacencia extrema",
                subtitle="Spreads muy comprimidos",
                range_label="< 325 pb",
                low=None,
                high=325.0,
                economic_interpretation=(
                    "Liquidez abundante, apetito máximo por el riesgo (risk-on) y baja "
                    "percepción de impagos futuros."
                ),
                portfolio_implication=(
                    "Asimetría desfavorable: escaso margen de compresión adicional y alta "
                    "vulnerabilidad ante cualquier repunte de volatilidad."
                ),
            ),
            ZoneSpec(
                level=2,
                name="Expansión / Ciclo maduro",
                subtitle="Spreads estrechos",
                range_label="325 – 400 pb",
                low=325.0,
                high=400.0,
                economic_interpretation=(
                    "Crecimiento económico estable, beneficios corporativos sólidos y "
                    "condiciones financieras benignas."
                ),
                portfolio_implication=(
                    "El retorno proviene principalmente del devengo del cupón (carry); "
                    "conviene priorizar calidad crediticia (IG o tramos BB)."
                ),
            ),
            ZoneSpec(
                level=3,
                name="Zona de equilibrio histórico",
                subtitle="Valoración neutral",
                range_label="400 – 500 pb",
                low=400.0,
                high=500.0,
                economic_interpretation=(
                    "Rango central de consenso histórico donde el diferencial compensa de forma "
                    "justa la tasa media de impagos y recuperación."
                ),
                portfolio_implication=(
                    "Zona de valoración equilibrada; prima de riesgo adecuada para mantener "
                    "exposición estratégica a crédito corporativo."
                ),
                is_equilibrium=True,
            ),
            ZoneSpec(
                level=4,
                name="Desaceleración / Estrés",
                subtitle="Spreads amplios",
                range_label="500 – 700 pb",
                low=500.0,
                high=700.0,
                economic_interpretation=(
                    "Endurecimiento financiero, temor a recesión, aumento de rebajas de rating "
                    "y dificultades de refinanciación."
                ),
                portfolio_implication=(
                    "Punto de entrada atractivo a medio plazo (2–3 años); el elevado diferencial "
                    "absorbe pérdidas por impago y ofrece potencial de ganancia de capital."
                ),
            ),
            ZoneSpec(
                level=5,
                name="Capitulación / Crisis",
                subtitle="Estrés sistémico",
                range_label="> 700 pb",
                low=700.0,
                high=None,
                economic_interpretation=(
                    "Recesión severa, cierre de mercados primarios o shock sistémico "
                    "(ej. 2008, 2020) con repunte agudo de defaults."
                ),
                portfolio_implication=(
                    "Oportunidad histórica de retorno asimétrico al alza una vez estabilizada "
                    "la liquidez, aunque con alta volatilidad a corto plazo."
                ),
            ),
        ),
    ),
    IndicatorSpec(
        key="eur_usd",
        risk_category="Riesgo Divisa USD",
        short_title="Par EUR/USD",
        title="Par EUR/USD (Inversor Eurozona)",
        subtitle="Tipo de cambio de referencia diario · BCE EXR (fallback FRED DEXUSEU)",
        tab_label="Divisa · EUR/USD",
        unit="USD/EUR",
        decimals=4,
        delta_unit="%",
        delta_scale=100.0,  # Note: FX delta uses percentage change in analytics
        delta_decimals=2,
        source_kind="ecb_with_fred_fallback",
        primary_series_id="EXR/D.USD.EUR.SP00.A",
        primary_source_label="BCE (EXR)",
        fallback_series_id="DEXUSEU",
        value_scale=1.0,
        equilibrium_ref=1.18,
        equilibrium_label="Media estructural PPA (~1,18)",
        secondary_ref_line=(1.00, "Paridad (1,00)"),
        chart_color="#2DD4BF",
        zones=(
            ZoneSpec(
                level=1,
                name="Euro muy débil",
                subtitle="Infravalorado",
                range_label="< 1,05",
                low=None,
                high=1.05,
                economic_interpretation=(
                    "Estrés macroeconómico en Europa, fuerte diferencial de tipos a favor "
                    "de EE. UU. o búsqueda extrema de refugio en el dólar."
                ),
                portfolio_implication=(
                    "El dólar cotiza muy caro; el riesgo de reversión a la media "
                    "(apreciación futura del EUR) es elevado."
                ),
            ),
            ZoneSpec(
                level=2,
                name="Euro moderadamente débil",
                subtitle="Neutro-bajo",
                range_label="1,05 – 1,13",
                low=1.05,
                high=1.13,
                economic_interpretation=(
                    "Zona habitual en ciclos de mayor crecimiento estadounidense o política "
                    "monetaria más restrictiva de la FED frente al BCE."
                ),
                portfolio_implication=(
                    "Territorio neutro-bajo; punto de partida razonable a largo plazo, "
                    "aunque aún con margen de oscilación."
                ),
            ),
            ZoneSpec(
                level=3,
                name="Banda de equilibrio estructural",
                subtitle="Valoración justa (PPA)",
                range_label="1,13 – 1,22",
                low=1.13,
                high=1.22,
                economic_interpretation=(
                    "Rango central de consenso histórico y de modelos de Paridad de Poder "
                    "Adquisitivo (PPA) ajustados por productividad."
                ),
                portfolio_implication=(
                    "Zona de valoración justa; el impacto cambiario esperado a largo plazo "
                    "tiende a ser más simétrico."
                ),
                is_equilibrium=True,
            ),
            ZoneSpec(
                level=4,
                name="Euro moderadamente fuerte",
                subtitle="USD barato",
                range_label="1,22 – 1,30",
                low=1.22,
                high=1.30,
                economic_interpretation=(
                    "Ciclo expansivo europeo, estrechamiento de diferenciales de tipos a favor "
                    "del euro o debilidad estructural del dólar."
                ),
                portfolio_implication=(
                    "El dólar resulta barato en términos históricos; ofrece potencial viento "
                    "de cola si el USD rebota."
                ),
            ),
            ZoneSpec(
                level=5,
                name="Euro muy fuerte",
                subtitle="Sobrevalorado",
                range_label="> 1,30",
                low=1.30,
                high=None,
                economic_interpretation=(
                    "Pérdida de competitividad exportadora de la Eurozona y sobrevaloración "
                    "clara frente a fundamentales de precios."
                ),
                portfolio_implication=(
                    "Momento históricamente favorable para asumir exposición a USD sin cubrir "
                    "o reducir coberturas de divisa."
                ),
            ),
        ),
    ),
)

INDICATOR_BY_KEY: dict[str, IndicatorSpec] = {spec.key: spec for spec in INDICATORS}
