# Monitor de Riesgos Macro

Aplicación minimalista en **Python (Streamlit + Plotly)** en tema oscuro para monitorizar tres riesgos clave de cartera utilizando tus mapas de zonas de consulta rápida:

- **Riesgo Duración** — US 20Y Real Yield (TIPS) · *Fuente oficial: US Treasury (Daily Par Real Yield Curve, sin API key; fallback FRED `DFII20`)*
- **Riesgo Crédito HY** — US High Yield OAS · *Fuente oficial: FRED API (`BAMLH0A0HYM2`, en puntos básicos)*
- **Riesgo Divisa USD** — Par EUR/USD · *Fuente oficial: Banco Central Europeo (`EXR/D.USD.EUR.SP00.A`, sin API key; fallback FRED `DEXUSEU`)*

## Inicio rápido

```powershell
# 1. Ejecutar la aplicación
streamlit run app.py

# 2. Ejecutar los tests unitarios
python -m pytest -v
```

## Configuración de US High Yield OAS (Streamlit Secrets / local)

La serie `BAMLH0A0HYM2` utiliza la **API oficial gratuita de FRED** (`api.stlouisfed.org`):

### En Streamlit Community Cloud (recomendado)
1. Sube el repositorio a GitHub (`.env`, `.streamlit/secrets.toml` y `data/cache/` ya están excluidos en `.gitignore`).
2. En Streamlit Cloud ve a **Settings → Secrets** y añade:
   ```toml
   FRED_API_KEY = "tu_clave_de_32_caracteres"
   ```
3. Cuando la clave viene de `st.secrets`, la interfaz oculta automáticamente el menú `⚙ Datos` para que ningún visitante pueda modificar la configuración.

### En local
- Puedes crear `.streamlit/secrets.toml` con `FRED_API_KEY = "..."`, o usar `.env`, o introducirla desde `⚙ Datos` (o importar `BAMLH0A0HYM2.csv`).

## Estructura

- `app.py` — Interfaz Streamlit minimalista en tema oscuro: 3 tarjetas resumen con indicador activo resaltado y gráfico de regímenes con selector de indicador y ventana temporal.
- `src/config.py` — Modelo de dominio y los 5 regímenes por indicador (extraídos de las fichas PDF).
- `src/data_loader.py` — Descarga concurrente (US Treasury, BCE, FRED API), caché Parquet local (TTL 6 h), semilla pública `data/seed/` para arranque en frío instantáneo y refresco *Stale-While-Revalidate* en segundo plano.
- `src/analytics.py` — Clasificación de régimen, filtrado por ventana temporal, posición en el gauge y variaciones `1M`/`1A`.
- `src/charts.py` — Gráfico Plotly minimalista de regímenes en tema oscuro con formato numérico español.
- `tests/test_risk_app.py` — Suite de pruebas unitarias y de interfaz (`pytest` + `AppTest`).
