"""End-to-end options chain preparation pipeline."""

from __future__ import annotations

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


def prepare_options_chain(
    ticker: str,
    *,
    config: CleanConfig | None = None,
    max_expiries: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    save: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fetch, enrich, clean, and compute implied vols for an options chain."""
    cfg = config or CleanConfig()

    underlying = fetch_underlying(ticker)
    rate = fetch_risk_free_rate()
    raw = fetch_options_chain(ticker, max_expiries=max_expiries)

    enriched = enrich_options_chain(
        raw,
        r=float(rate["rate"]),  # type: ignore[arg-type]
        q=underlying.get("dividend_yield"),  # type: ignore[arg-type]
    )
    cleaned, clean_stats = clean_options_chain(enriched, cfg)
    final, iv_stats = compute_implied_vols(cleaned, cfg)

    result_stats: dict[str, object] = {
        "ticker": ticker.upper(),
        "underlying": underlying,
        "risk_free_rate": rate,
        "raw_rows": len(raw),
        **{f"clean_{key}": value for key, value in clean_stats.items()},
        **{f"iv_{key}": value for key, value in iv_stats.items()},
        "final_rows": len(final),
        "expiries": int(final["expiry"].nunique()) if not final.empty else 0,
    }

    if save and not final.empty:
        path = save_options_chain(
            final,
            ticker,
            cache_dir=cache_dir,
            label=f"{ticker.upper()}_clean",
        )
        result_stats["cache_path"] = str(path)

    return final, result_stats
