"""Validate project setup and yfinance data access."""

import pytest

from ivsurface.data.fetcher import fetch_options_chain, fetch_risk_free_rate, fetch_underlying


@pytest.mark.integration
def test_fetch_underlying_spy() -> None:
    data = fetch_underlying("SPY")
    assert data["ticker"] == "SPY"
    assert data["spot"] > 0


@pytest.mark.integration
def test_fetch_risk_free_rate() -> None:
    data = fetch_risk_free_rate()
    assert 0 < data["rate"] < 0.2


@pytest.mark.integration
def test_fetch_options_chain_spy() -> None:
    df = fetch_options_chain("SPY", max_expiries=1)
    assert not df.empty
    assert {"call", "put"} <= set(df["option_type"].unique())
    assert (df["strike"] > 0).all()
    assert (df["underlying_price"] > 0).all()
    assert (df["t_years"] >= 0).all()
