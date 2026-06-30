"""Tests for rate curve and fetch configuration helpers."""

import pytest

from ivsurface.data.rates import (
    DEFAULT_SPY_DIVIDEND_YIELD,
    RiskFreeCurve,
    resolve_dividend_yield,
    select_expiries,
)


def test_select_expiries_short() -> None:
    expiries = [f"2026-0{i}-01" for i in range(1, 10)]
    selected = select_expiries(expiries, 3, "short")
    assert selected == expiries[:3]


def test_select_expiries_long() -> None:
    expiries = [f"2026-0{i}-01" for i in range(1, 10)]
    selected = select_expiries(expiries, 3, "long")
    assert selected == expiries[-3:]


def test_select_expiries_mixed_spreads() -> None:
    expiries = [f"2026-0{i}-01" for i in range(1, 10)]
    selected = select_expiries(expiries, 4, "mixed")
    assert len(selected) == 4
    assert selected[0] == expiries[0]
    assert selected[-1] == expiries[-1]


def test_risk_free_curve_interpolation() -> None:
    curve = RiskFreeCurve(
        short_ticker="^IRX",
        long_ticker="^TNX",
        short_t_years=0.25,
        long_t_years=10.0,
        short_rate=0.04,
        long_rate=0.05,
        as_of="2026-01-01T00:00:00+00:00",
    )
    assert curve.rate_at(0.25) == pytest.approx(0.04)
    assert curve.rate_at(10.0) == pytest.approx(0.05)
    mid = float(curve.rate_at(5.0))
    assert 0.04 < mid < 0.05
    below = float(curve.rate_at(0.1))
    above = float(curve.rate_at(12.0))
    assert below == pytest.approx(0.04)
    assert above == pytest.approx(0.05)


def test_resolve_dividend_yield_yfinance() -> None:
    q, source = resolve_dividend_yield({"dividend_yield": 0.015}, "SPY")
    assert q == pytest.approx(0.015)
    assert source == "yfinance"


def test_resolve_dividend_yield_spy_fallback() -> None:
    q, source = resolve_dividend_yield({"dividend_yield": None}, "SPY")
    assert q == pytest.approx(DEFAULT_SPY_DIVIDEND_YIELD)
    assert source == "spy_default_fallback"


def test_resolve_dividend_yield_configured() -> None:
    q, source = resolve_dividend_yield({"dividend_yield": None}, "QQQ", fallback=0.008)
    assert q == pytest.approx(0.008)
    assert source == "configured_fallback"
