"""Streamlit application for implied volatility surface exploration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ivsurface.data.fetcher import DEFAULT_CACHE_DIR
from ivsurface.pricing import greeks
from ivsurface.viz.helpers import (
    PipelineResult,
    contract_row,
    fetch_clean_chain,
    list_cache_files,
    run_full_pipeline,
    slice_market_context,
)
from ivsurface.viz.plots import (
    plot_iv_scatter_3d,
    plot_smile,
    plot_smile_comparison,
    plot_surface_3d,
    plot_svi_fit_errors,
    plot_svi_smile,
)


@st.cache_data(show_spinner="Chargement des données...")
def load_market_data(
    ticker: str,
    max_expiries: int,
    expiry_mode: str,
    source: str,
    cache_path: str | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fetch or load cached market data."""
    return fetch_clean_chain(
        ticker,
        max_expiries=max_expiries,
        expiry_mode=expiry_mode,  # type: ignore[arg-type]
        source=source,
        cache_path=cache_path,
    )


@st.cache_data(show_spinner="Construction de la surface...")
def load_pipeline(
    df: pd.DataFrame,
    stats_json: str,
) -> PipelineResult:
    """Run the full IV surface pipeline with caching."""
    del stats_json
    return run_full_pipeline(df)


def _format_expiry(expiry: pd.Timestamp) -> str:
    return f"{pd.Timestamp(expiry).date()}"


def _sidebar() -> tuple[str, int, str, str | None, str, bool]:
    st.sidebar.header("Paramètres")
    ticker = st.sidebar.text_input("Ticker", value="SPY").upper().strip()
    source_label = st.sidebar.radio("Source", ["Live (yfinance)", "Cache parquet"])
    source = "cache" if source_label.startswith("Cache") else "live"

    cache_path: str | None = None
    if source == "cache":
        cache_files = list_cache_files(ticker, DEFAULT_CACHE_DIR)
        if not cache_files:
            st.sidebar.warning(f"Aucun cache trouvé pour {ticker}")
        else:
            labels = [path.name for path in cache_files]
            selected = st.sidebar.selectbox("Fichier cache", labels)
            cache_path = str(DEFAULT_CACHE_DIR / selected)

    expiry_mode_labels = {
        "Courtes (premières maturités)": "short",
        "Longues (dernières maturités)": "long",
        "Mixte (term structure)": "mixed",
    }
    expiry_label = st.sidebar.selectbox("Sélection expiries", list(expiry_mode_labels.keys()))
    expiry_mode = expiry_mode_labels[expiry_label]

    max_expiries = st.sidebar.slider("Max expiries", min_value=3, max_value=15, value=6)
    refresh = st.sidebar.button("Refresh")
    return ticker, max_expiries, source, cache_path, expiry_mode, refresh


def _stat_float(
    stats: dict[str, object],
    key: str,
    *,
    nested_key: str | None = None,
) -> float | None:
    """Extract a numeric stat from flat or nested pipeline metadata."""
    value = stats.get(key)
    if isinstance(value, dict) and nested_key is not None:
        value = value.get(nested_key)
    if value is None:
        return None
    return float(value)  # type: ignore[arg-type]


def _render_metadata(stats: dict[str, object]) -> None:
    st.sidebar.subheader("Marché")
    spot = _stat_float(stats, "spot")
    if spot is None and isinstance(stats.get("underlying"), dict):
        spot = _stat_float(stats["underlying"], "spot")  # type: ignore[arg-type]
    if spot is not None:
        st.sidebar.metric("Spot", f"{spot:.2f}")

    rate = _stat_float(stats, "risk_free_rate", nested_key="rate")
    if rate is None:
        rate = _stat_float(stats, "risk_free_rate")
    curve = stats.get("risk_free_curve")
    if isinstance(curve, dict):
        short_rate = float(curve["short_rate"])  # type: ignore[arg-type]
        long_rate = float(curve["long_rate"])  # type: ignore[arg-type]
        st.sidebar.metric("Taux court", f"{short_rate:.2%}")
        st.sidebar.metric("Taux long", f"{long_rate:.2%}")
        st.sidebar.caption(
            f"Courbe: {curve['short_ticker']} → {curve['long_ticker']} "
            f"(interpolation linéaire en T)"
        )
    elif rate is not None:
        st.sidebar.metric("Taux sans risque", f"{rate:.2%}")

    div_yield = _stat_float(stats, "dividend_yield")
    if div_yield is None and isinstance(stats.get("underlying"), dict):
        div_yield = _stat_float(stats["underlying"], "dividend_yield")  # type: ignore[arg-type]
    if div_yield is not None:
        st.sidebar.metric("Dividend yield", f"{div_yield:.2%}")
        div_source = stats.get("dividend_yield_source")
        if div_source:
            st.sidebar.caption(f"Source dividende: {div_source}")
    if "fetched_at" in stats:
        st.sidebar.caption(f"Fetched at: {stats['fetched_at']}")
    st.sidebar.caption(
        f"Quotes: {stats.get('final_rows', '—')} | Expiries: {stats.get('expiries', '—')}"
    )
    if stats.get("ssvi_calibrated"):
        st.sidebar.success("SSVI calibré")
    if stats.get("svi_calibrated"):
        st.sidebar.caption("Raw SVI conservé pour comparaison des smiles")
    if stats.get("heston_calibrated"):
        st.sidebar.success("Heston calibré")
    elif stats.get("heston_error"):
        st.sidebar.warning(f"Heston : {stats['heston_error']}")


def _tab_smile(result: PipelineResult) -> None:
    has_svi = result.calibrations is not None and len(result.calibrations) > 0
    has_heston = result.heston_params is not None

    if has_svi and has_heston:
        title = "Smile — marché vs SVI vs Heston"
    elif has_svi:
        title = "Smile — marché vs SVI"
    elif has_heston:
        title = "Smile — marché vs Heston"
    else:
        title = "Smile — marché"
    st.subheader(title)

    if has_svi:
        expiries = sorted(result.calibrations.keys())  # type: ignore[union-attr]
    else:
        expiries = sorted(pd.Timestamp(e) for e in result.grid["expiry"].unique())
    if not expiries:
        st.warning("Aucune expiry disponible.")
        return

    expiry_labels = {_format_expiry(e): e for e in expiries}
    selected_label = st.selectbox("Expiry", list(expiry_labels.keys()))
    expiry = expiry_labels[selected_label]

    if has_heston:
        ctx = slice_market_context(result.df, expiry)
        svi_params = result.calibrations.get(expiry) if has_svi else None
        st.plotly_chart(
            plot_smile_comparison(
                result.grid,
                expiry,
                result.heston_params,  # type: ignore[arg-type]
                S=ctx["S"],
                r=ctx["r"],
                q=ctx["q"],
                forward=ctx["forward"],
                svi_params=svi_params,
            ),
            use_container_width=True,
        )
        return

    if not has_svi:
        st.plotly_chart(plot_smile(result.grid, expiry), use_container_width=True)
        return

    show_flat = st.checkbox("Afficher volatilité constante (ATM)", value=False)

    if show_flat:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                plot_svi_smile(result.grid, expiry, result.calibrations[expiry]),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                plot_smile(result.grid, expiry, show_constant_vol=True),
                use_container_width=True,
            )
    else:
        st.plotly_chart(
            plot_svi_smile(result.grid, expiry, result.calibrations[expiry]),
            use_container_width=True,
        )


def _tab_surface(result: PipelineResult) -> None:
    st.subheader("Surface 3D")
    grid = result.grid
    st.plotly_chart(plot_iv_scatter_3d(grid), use_container_width=True)
    if result.svi_surface is None:
        st.info("Surface SSVI disponible après calibration SVI.")
        return
    t_range = (float(grid["t_years"].min()), float(grid["t_years"].max()))
    k_range = (float(grid["log_moneyness"].min()), float(grid["log_moneyness"].max()))
    st.plotly_chart(
        plot_surface_3d(result.svi_surface, t_range, k_range),
        use_container_width=True,
    )


def _tab_greeks(result: PipelineResult) -> None:
    st.subheader("Greeks")
    df = result.df
    expiries = sorted(df["expiry"].unique())
    expiry_labels = {_format_expiry(e): pd.Timestamp(e) for e in expiries}
    selected_expiry_label = st.selectbox("Expiry ", list(expiry_labels.keys()))
    expiry = expiry_labels[selected_expiry_label]

    subset = df[pd.to_datetime(df["expiry"]) == expiry]
    option_type = st.selectbox("Type", sorted(subset["option_type"].unique()))
    type_subset = subset[subset["option_type"] == option_type]
    strikes = sorted(type_subset["strike"].unique())
    strike = st.selectbox("Strike", strikes)

    row = contract_row(df, expiry, option_type, float(strike))
    g = greeks(
        float(row["underlying_price"]),
        float(row["strike"]),
        float(row["t_years"]),
        float(row["risk_free_rate"]),
        float(row["iv_mid"]),
        option_type,  # type: ignore[arg-type]
        float(row["dividend_yield"]),
    )

    st.metric("Mid price", f"{float(row['mid_price']):.4f}")
    cols = st.columns(5)
    for col, (name, value) in zip(cols, g.items(), strict=True):
        col.metric(name.capitalize(), f"{float(value):.6f}")


def _tab_metrics(result: PipelineResult) -> None:
    if result.metrics is not None and not result.metrics.empty:
        st.subheader("Métriques raw SVI (comparaison)")
        st.dataframe(result.metrics, use_container_width=True)
        st.plotly_chart(plot_svi_fit_errors(result.metrics), use_container_width=True)
    elif result.stats.get("svi_calibrated") is False and result.calibrations is None:
        st.info("Calibration SVI non exécutée.")

    if result.metrics_ssvi is not None and not result.metrics_ssvi.empty:
        st.subheader("Métriques SSVI")
        if result.ssvi_params is not None:
            params = result.ssvi_params
            cols = st.columns(3)
            for col, name in zip(cols, ("rho", "eta", "gamma"), strict=True):
                col.metric(name, f"{getattr(params, name):.4f}")
        st.dataframe(result.metrics_ssvi, use_container_width=True)

    if result.heston_params is not None and result.metrics_heston is not None:
        st.subheader("Métriques Heston")
        params = result.heston_params
        cols = st.columns(5)
        labels = ("v0", "kappa", "theta", "sigma_v", "rho")
        for col, name in zip(cols, labels, strict=True):
            col.metric(name, f"{getattr(params, name):.4f}")
        st.dataframe(result.metrics_heston, use_container_width=True)
    elif result.stats.get("heston_error"):
        st.info(f"Calibration Heston indisponible : {result.stats['heston_error']}")


def main() -> None:
    st.set_page_config(page_title="IVSurface", layout="wide")
    st.title("IVSurface — Implied Volatility Surface")

    ticker, max_expiries, source, cache_path, expiry_mode, refresh = _sidebar()
    if refresh:
        st.cache_data.clear()

    if source == "cache" and not cache_path:
        st.info("Sélectionnez un fichier cache ou passez en mode Live.")
        return

    try:
        df, stats = load_market_data(ticker, max_expiries, expiry_mode, source, cache_path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Erreur de chargement : {exc}")
        return

    if df.empty:
        st.warning("Aucune donnée disponible.")
        return

    _render_metadata(stats)

    try:
        pipeline = load_pipeline(df, str(stats))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Erreur pipeline : {exc}")
        return

    _render_metadata({**stats, **pipeline.stats})

    tab_smile, tab_surface, tab_greeks, tab_metrics = st.tabs(
        ["Smile / SVI / Heston", "Surface 3D", "Greeks", "Métriques"]
    )
    with tab_smile:
        _tab_smile(pipeline)
    with tab_surface:
        _tab_surface(pipeline)
    with tab_greeks:
        _tab_greeks(pipeline)
    with tab_metrics:
        _tab_metrics(pipeline)


if __name__ == "__main__":
    main()
