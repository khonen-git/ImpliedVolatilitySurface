"""Tests for options chain cleaning and enrichment."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ivsurface.data.cleaner import (
    CleanConfig,
    clean_options_chain,
    compute_implied_vols,
    enrich_options_chain,
)
from ivsurface.data.fetcher import normalize_dividend_yield
from ivsurface.data.rates import RiskFreeCurve
from ivsurface.pricing.black_scholes import call_price

RAW_COLUMNS = [
    "ticker",
    "underlying_price",
    "expiry",
    "t_years",
    "option_type",
    "strike",
    "bid",
    "ask",
    "last",
    "volume",
    "open_interest",
    "implied_volatility",
    "fetched_at",
]
ENRICHED_DROP = [
    "mid_price",
    "forward",
    "log_moneyness",
    "spread_pct",
    "risk_free_rate",
    "dividend_yield",
    "quote_source",
]


def _re_enrich(df: pd.DataFrame) -> pd.DataFrame:
    return enrich_options_chain(df[RAW_COLUMNS], r=0.05, q=0.02)


def _sample_raw_df() -> pd.DataFrame:
    fetched_at = datetime(2026, 1, 1, tzinfo=UTC)
    expiry = pd.Timestamp("2026-07-01", tz="UTC")
    return pd.DataFrame(
        [
            {
                "ticker": "SPY",
                "underlying_price": 100.0,
                "expiry": expiry,
                "t_years": 0.5,
                "option_type": "call",
                "strike": 100.0,
                "bid": 4.0,
                "ask": 4.2,
                "last": 4.1,
                "volume": 100.0,
                "open_interest": 500.0,
                "implied_volatility": 0.2,
                "fetched_at": fetched_at,
            },
            {
                "ticker": "SPY",
                "underlying_price": 100.0,
                "expiry": expiry,
                "t_years": 0.5,
                "option_type": "put",
                "strike": 100.0,
                "bid": 3.8,
                "ask": 4.0,
                "last": 3.9,
                "volume": 80.0,
                "open_interest": 400.0,
                "implied_volatility": 0.2,
                "fetched_at": fetched_at,
            },
        ]
    )


def _enriched_df() -> pd.DataFrame:
    return enrich_options_chain(_sample_raw_df(), r=0.05, q=0.02)


def test_normalize_dividend_yield() -> None:
    assert normalize_dividend_yield(None) is None
    assert normalize_dividend_yield(0.98) == pytest.approx(0.0098)
    assert normalize_dividend_yield(0.013) == pytest.approx(0.013)


def test_enrich_adds_columns() -> None:
    enriched = _enriched_df()
    row = enriched.iloc[0]

    assert row["mid_price"] == pytest.approx(4.1)
    assert row["quote_source"] == "mid"
    assert row["risk_free_rate"] == pytest.approx(0.05)
    assert row["dividend_yield"] == pytest.approx(0.02)
    assert row["forward"] == pytest.approx(100.0 * np.exp((0.05 - 0.02) * 0.5))
    assert row["log_moneyness"] == pytest.approx(np.log(100.0 / row["forward"]))
    assert row["spread_pct"] == pytest.approx((4.2 - 4.0) / 4.1)


def test_enrich_last_fallback() -> None:
    raw = _sample_raw_df()
    raw.loc[0, "bid"] = 0.0
    raw.loc[0, "ask"] = 0.0
    raw.loc[0, "last"] = 5.5
    enriched = enrich_options_chain(raw, r=0.05, q=0.02)
    assert enriched.iloc[0]["quote_source"] == "last"
    assert enriched.iloc[0]["mid_price"] == pytest.approx(5.5)
    assert pd.isna(enriched.iloc[0]["spread_pct"])


def test_enrich_term_structure_rates() -> None:
    raw = _sample_raw_df()
    curve = RiskFreeCurve(
        short_ticker="^IRX",
        long_ticker="^TNX",
        short_t_years=0.25,
        long_t_years=1.0,
        short_rate=0.04,
        long_rate=0.05,
        as_of="2026-01-01T00:00:00+00:00",
    )
    enriched = enrich_options_chain(raw, q=0.02, risk_free_curve=curve)
    assert enriched["risk_free_rate"].nunique() == 1
    assert enriched.iloc[0]["risk_free_rate"] == pytest.approx(float(curve.rate_at(0.5)))


def test_filter_zero_bid_ask() -> None:
    df = _enriched_df()
    df.loc[0, "bid"] = 0.0
    df.loc[0, "ask"] = 0.0
    df.loc[0, "last"] = 0.0
    df = _re_enrich(df)
    cleaned, stats = clean_options_chain(df)
    assert len(cleaned) == 1
    assert stats["excluded_invalid_quotes"] == 1


def test_filter_wide_spread() -> None:
    df = _enriched_df()
    df.loc[0, "bid"] = 1.0
    df.loc[0, "ask"] = 2.0
    df = _re_enrich(df.drop(columns=ENRICHED_DROP, errors="ignore"))
    cleaned, stats = clean_options_chain(df)
    assert len(cleaned) == 1
    assert stats["excluded_wide_spread"] == 1


def test_filter_short_maturity() -> None:
    df = _enriched_df()
    df.loc[0, "t_years"] = 1.0 / 400.0
    df = _re_enrich(df)
    cleaned, stats = clean_options_chain(df)
    assert len(cleaned) == 1
    assert stats["excluded_short_maturity"] == 1


def test_filter_deep_illiquid() -> None:
    df = _enriched_df()
    df.loc[0, "strike"] = 160.0
    df.loc[0, "volume"] = 0.0
    df.loc[0, "open_interest"] = 0.0
    df = _re_enrich(df)
    cleaned, stats = clean_options_chain(df)
    assert len(cleaned) == 1
    assert stats["excluded_deep_illiquid"] == 1


def test_filter_deep_liquid_kept() -> None:
    df = _enriched_df()
    df.loc[0, "strike"] = 160.0
    df.loc[0, "volume"] = 0.0
    df.loc[0, "open_interest"] = 100.0
    df = _re_enrich(df)
    cleaned, stats = clean_options_chain(df)
    assert len(cleaned) == 2
    assert stats["excluded_deep_illiquid"] == 0


def test_compute_iv_mid() -> None:
    sigma = 0.25
    S, K, T, r, q = 100.0, 100.0, 0.5, 0.05, 0.02
    mid = float(call_price(S, K, T, r, sigma, q))
    df = enrich_options_chain(
        pd.DataFrame(
            [
                {
                    "ticker": "SPY",
                    "underlying_price": S,
                    "expiry": pd.Timestamp("2026-07-01", tz="UTC"),
                    "t_years": T,
                    "option_type": "call",
                    "strike": K,
                    "bid": mid - 0.05,
                    "ask": mid + 0.05,
                    "last": mid,
                    "volume": 100.0,
                    "open_interest": 100.0,
                    "implied_volatility": sigma,
                    "fetched_at": datetime(2026, 1, 1, tzinfo=UTC),
                }
            ]
        ),
        r=r,
        q=q,
    )
    df.loc[0, "mid_price"] = mid

    result, stats = compute_implied_vols(df)
    assert len(result) == 1
    assert stats["excluded_iv_error"] == 0
    assert float(result.iloc[0]["iv_mid"]) == pytest.approx(sigma, abs=1e-4)


def test_compute_iv_invalid_dropped() -> None:
    df = _enriched_df()
    df.loc[0, "mid_price"] = 0.01
    result, stats = compute_implied_vols(df)
    assert len(result) == 1
    assert stats["excluded_iv_error"] == 1


def test_pipeline_stats() -> None:
    raw = _sample_raw_df()
    raw = pd.concat([raw, raw.iloc[[0]].assign(bid=0.0, ask=0.0, last=0.0)], ignore_index=True)
    df = enrich_options_chain(raw, r=0.05, q=0.02)

    cleaned, clean_stats = clean_options_chain(df)
    assert clean_stats["input_rows"] == 3
    assert clean_stats["output_rows"] == 2
    assert clean_stats["excluded_invalid_quotes"] == 1

    final, iv_stats = compute_implied_vols(cleaned, CleanConfig(min_iv=0.5))
    assert iv_stats["input_rows"] == 2
    assert iv_stats["output_rows"] <= 2
