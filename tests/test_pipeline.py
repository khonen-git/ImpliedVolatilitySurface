"""Tests for the end-to-end options chain pipeline."""

import pytest

from ivsurface.data.pipeline import prepare_options_chain

REQUIRED_COLUMNS = {
    "ticker",
    "underlying_price",
    "expiry",
    "t_years",
    "option_type",
    "strike",
    "bid",
    "ask",
    "mid_price",
    "spread_pct",
    "quote_source",
    "risk_free_rate",
    "dividend_yield",
    "forward",
    "log_moneyness",
    "iv_mid",
    "implied_volatility",
    "volume",
    "open_interest",
    "fetched_at",
}


@pytest.mark.integration
def test_prepare_options_chain_spy() -> None:
    df, stats = prepare_options_chain("SPY", max_expiries=4, save=False)

    assert not df.empty
    assert REQUIRED_COLUMNS <= set(df.columns)
    assert stats["raw_rows"] > stats["final_rows"] or stats["final_rows"] > 0
    assert (df["iv_mid"] >= 0.01).all()
    assert (df["iv_mid"] <= 3.0).all()
    assert (df["spread_pct"].isna() | (df["spread_pct"] <= 0.20)).all()
    assert stats["final_rows"] == len(df)
    assert stats["expiries"] == df["expiry"].nunique()
    assert "risk_free_curve" in stats
    assert stats.get("dividend_yield_source") is not None


@pytest.mark.integration
def test_prepare_options_chain_stats_keys() -> None:
    _, stats = prepare_options_chain("SPY", max_expiries=1, save=False)

    assert "raw_rows" in stats
    assert "clean_output_rows" in stats
    assert "iv_output_rows" in stats
    assert "final_rows" in stats
    assert stats["raw_rows"] >= stats["final_rows"]
