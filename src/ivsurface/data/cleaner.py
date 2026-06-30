"""Clean and enrich options chain data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ivsurface.data.rates import RiskFreeCurve
from ivsurface.pricing.implied_vol import ImpliedVolError, implied_volatility


@dataclass(frozen=True)
class CleanConfig:
    max_spread_pct: float = 0.20
    min_iv: float = 0.01
    max_iv: float = 3.0
    min_t_years: float = 1.0 / 365.0
    min_volume: float = 0.0
    min_open_interest: float = 0.0
    deep_moneyness_threshold: float = 0.40
    deep_min_volume: float = 5.0
    deep_min_open_interest: float = 10.0


def enrich_options_chain(
    df: pd.DataFrame,
    *,
    r: float | None = None,
    q: float | None = None,
    risk_free_curve: RiskFreeCurve | None = None,
) -> pd.DataFrame:
    """Add pricing inputs and derived columns to a raw options chain."""
    if r is None and risk_free_curve is None:
        msg = "Either r or risk_free_curve must be provided"
        raise ValueError(msg)

    enriched = df.copy()
    dividend_yield = 0.0 if q is None else float(q)

    if risk_free_curve is not None:
        enriched["risk_free_rate"] = risk_free_curve.rate_at(enriched["t_years"].to_numpy())
    else:
        enriched["risk_free_rate"] = float(r)

    bid = enriched["bid"].fillna(0.0)
    ask = enriched["ask"].fillna(0.0)
    last = enriched["last"].fillna(0.0)
    has_two_way = (bid > 0) & (ask > 0) & (ask >= bid)

    enriched["dividend_yield"] = dividend_yield
    enriched["quote_source"] = np.where(
        has_two_way,
        "mid",
        np.where(last > 0, "last", "none"),
    )
    enriched["mid_price"] = np.where(
        has_two_way,
        (bid + ask) / 2.0,
        np.where(last > 0, last, np.nan),
    )
    enriched["forward"] = enriched["underlying_price"] * np.exp(
        (enriched["risk_free_rate"] - enriched["dividend_yield"]) * enriched["t_years"]
    )
    enriched["log_moneyness"] = np.log(enriched["strike"] / enriched["forward"])
    spread_denominator = enriched["mid_price"].where(enriched["mid_price"] != 0)
    enriched["spread_pct"] = np.where(
        has_two_way,
        (ask - bid) / spread_denominator,
        np.nan,
    )
    return enriched


def _count_excluded(before: int, after: int) -> int:
    return before - after


def clean_options_chain(
    df: pd.DataFrame,
    config: CleanConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter invalid or low-quality quotes from an enriched options chain."""
    cfg = config or CleanConfig()
    stats: dict[str, int] = {"input_rows": len(df)}

    valid = df.copy()
    before = len(valid)

    quote_mask = valid["quote_source"] != "none"
    valid = valid[quote_mask]
    stats["excluded_invalid_quotes"] = _count_excluded(before, len(valid))
    before = len(valid)

    spread_ok = valid["quote_source"].eq("last") | (valid["spread_pct"] <= cfg.max_spread_pct)
    valid = valid[spread_ok]
    stats["excluded_wide_spread"] = _count_excluded(before, len(valid))
    before = len(valid)

    valid = valid[valid["t_years"] >= cfg.min_t_years]
    stats["excluded_short_maturity"] = _count_excluded(before, len(valid))
    before = len(valid)

    if cfg.min_volume > 0:
        volume = valid["volume"].fillna(0)
        valid = valid[volume >= cfg.min_volume]
        stats["excluded_low_volume"] = _count_excluded(before, len(valid))
        before = len(valid)
    else:
        stats["excluded_low_volume"] = 0

    if cfg.min_open_interest > 0:
        open_interest = valid["open_interest"].fillna(0)
        valid = valid[open_interest >= cfg.min_open_interest]
        stats["excluded_low_open_interest"] = _count_excluded(before, len(valid))
        before = len(valid)
    else:
        stats["excluded_low_open_interest"] = 0

    deep = valid["log_moneyness"].abs() > cfg.deep_moneyness_threshold
    volume = valid["volume"].fillna(0)
    open_interest = valid["open_interest"].fillna(0)
    deep_illiquid = deep & (volume < cfg.deep_min_volume) & (
        open_interest < cfg.deep_min_open_interest
    )
    valid = valid[~deep_illiquid]
    stats["excluded_deep_illiquid"] = _count_excluded(before, len(valid))
    stats["output_rows"] = len(valid)

    return valid.reset_index(drop=True), stats


def compute_implied_vols(
    df: pd.DataFrame,
    config: CleanConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compute mid-price implied volatilities and filter out-of-range values."""
    cfg = config or CleanConfig()
    stats: dict[str, int] = {"input_rows": len(df)}

    iv_values: list[float | None] = []
    for row in df.itertuples(index=False):
        try:
            iv_values.append(
                implied_volatility(
                    float(row.mid_price),
                    float(row.underlying_price),
                    float(row.strike),
                    float(row.t_years),
                    float(row.risk_free_rate),
                    row.option_type,  # type: ignore[arg-type]
                    float(row.dividend_yield),
                )
            )
        except ImpliedVolError:
            iv_values.append(None)

    with_iv = df.copy()
    with_iv["iv_mid"] = iv_values

    before = len(with_iv)
    with_iv = with_iv[with_iv["iv_mid"].notna()]
    stats["excluded_iv_error"] = _count_excluded(before, len(with_iv))
    before = len(with_iv)

    with_iv = with_iv[(with_iv["iv_mid"] >= cfg.min_iv) & (with_iv["iv_mid"] <= cfg.max_iv)]
    stats["excluded_iv_bounds"] = _count_excluded(before, len(with_iv))
    stats["output_rows"] = len(with_iv)

    return with_iv.reset_index(drop=True), stats
