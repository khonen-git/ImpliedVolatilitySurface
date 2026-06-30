"""End-to-end options chain preparation pipeline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from ivsurface.data.cleaner import (
    CleanConfig,
    clean_options_chain,
    compute_implied_vols,
    enrich_options_chain,
)
from ivsurface.data.fetcher import (
    DEFAULT_CACHE_DIR,
    fetch_options_chain,
    fetch_risk_free_rate,
    fetch_underlying,
    save_options_chain,
)
from ivsurface.data.rates import FetchConfig, RiskFreeCurve, resolve_dividend_yield


def prepare_options_chain(
    ticker: str,
    *,
    config: CleanConfig | None = None,
    fetch_config: FetchConfig | None = None,
    max_expiries: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    save: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fetch, enrich, clean, and compute implied vols for an options chain."""
    cfg = config or CleanConfig()
    fetch_cfg = fetch_config or FetchConfig()
    if max_expiries is not None:
        fetch_cfg = replace(fetch_cfg, max_expiries=max_expiries)

    underlying = fetch_underlying(ticker)
    dividend_yield, dividend_source = resolve_dividend_yield(
        underlying,
        ticker,
        fallback=fetch_cfg.dividend_yield_fallback,
    )

    curve: RiskFreeCurve | None = None
    if fetch_cfg.use_term_structure:
        curve = RiskFreeCurve.fetch(
            short_ticker=fetch_cfg.short_rate_ticker,
            long_ticker=fetch_cfg.long_rate_ticker,
            short_t_years=fetch_cfg.short_rate_t_years,
            long_t_years=fetch_cfg.long_rate_t_years,
        )
        flat_rate = curve.flat_rate()
    else:
        flat_rate = float(fetch_risk_free_rate()["rate"])  # type: ignore[arg-type]

    raw = fetch_options_chain(
        ticker,
        max_expiries=fetch_cfg.max_expiries,
        expiry_mode=fetch_cfg.expiry_mode,
    )

    enriched = enrich_options_chain(
        raw,
        r=flat_rate if curve is None else None,
        q=dividend_yield,
        risk_free_curve=curve,
    )
    cleaned, clean_stats = clean_options_chain(enriched, cfg)
    final, iv_stats = compute_implied_vols(cleaned, cfg)

    result_stats: dict[str, object] = {
        "ticker": ticker.upper(),
        "underlying": underlying,
        "dividend_yield": dividend_yield,
        "dividend_yield_source": dividend_source,
        "expiry_mode": fetch_cfg.expiry_mode,
        "raw_rows": len(raw),
        **{f"clean_{key}": value for key, value in clean_stats.items()},
        **{f"iv_{key}": value for key, value in iv_stats.items()},
        "final_rows": len(final),
        "expiries": int(final["expiry"].nunique()) if not final.empty else 0,
    }
    if curve is not None:
        result_stats["risk_free_curve"] = curve.to_metadata()
        result_stats["risk_free_rate"] = flat_rate
    else:
        result_stats["risk_free_rate"] = {"rate": flat_rate}

    if save and not final.empty:
        path = save_options_chain(
            final,
            ticker,
            cache_dir=cache_dir,
            label=f"{ticker.upper()}_clean",
        )
        result_stats["cache_path"] = str(path)

    return final, result_stats
