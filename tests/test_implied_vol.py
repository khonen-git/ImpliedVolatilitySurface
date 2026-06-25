"""Tests for implied volatility inversion."""

import numpy as np
import pytest
from py_vollib.black_scholes import black_scholes as py_bs
from py_vollib.black_scholes.implied_volatility import implied_volatility as py_iv

from ivsurface.pricing.black_scholes import call_price, price, put_price
from ivsurface.pricing.implied_vol import ImpliedVolError, _intrinsic_value, implied_volatility


def _random_grid(n: int, seed: int = 99) -> dict[str, float | np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "S": rng.uniform(80, 150, n),
        "K": rng.uniform(80, 150, n),
        "T": rng.uniform(0.1, 1.5, n),
        "r": rng.uniform(0.0, 0.08, n),
        "sigma": rng.uniform(0.08, 0.6, n),
    }


def test_round_trip() -> None:
    grid = _random_grid(120)
    for idx in range(len(grid["S"])):  # type: ignore[arg-type]
        option_type = "call" if idx % 2 == 0 else "put"
        S = float(grid["S"][idx])  # type: ignore[index]
        K = float(grid["K"][idx])  # type: ignore[index]
        T = float(grid["T"][idx])  # type: ignore[index]
        r = float(grid["r"][idx])  # type: ignore[index]
        sigma = float(grid["sigma"][idx])  # type: ignore[index]

        market_price = float(price(S, K, T, r, sigma, option_type))
        intrinsic = float(_intrinsic_value(S, K, T, r, 0.0, option_type))
        if market_price < 0.05 or market_price - intrinsic < 0.05:
            continue

        recovered = implied_volatility(market_price, S, K, T, r, option_type)
        repriced = float(price(S, K, T, r, recovered, option_type))

        assert recovered == pytest.approx(sigma, abs=1e-5)
        assert repriced == pytest.approx(market_price, abs=1e-6)


def test_cross_check_py_vollib() -> None:
    cases = [
        ("call", 100.0, 100.0, 0.5, 0.05, 0.2),
        ("put", 100.0, 105.0, 0.75, 0.03, 0.25),
        ("call", 120.0, 100.0, 1.0, 0.04, 0.18),
    ]
    for option_type, S, K, T, r, sigma in cases:
        flag = "c" if option_type == "call" else "p"
        market_price = py_bs(flag, S, K, T, r, sigma)
        ours = implied_volatility(market_price, S, K, T, r, option_type)
        ref = py_iv(market_price, S, K, T, r, flag)
        assert ours == pytest.approx(ref, abs=1e-5)
        assert ours == pytest.approx(sigma, abs=1e-5)


def test_invalid_price_raises() -> None:
    S, K, T, r = 100.0, 100.0, 0.5, 0.05
    intrinsic = float(_intrinsic_value(S, K, T, r, 0.0, "call"))
    with pytest.raises(ImpliedVolError):
        implied_volatility(intrinsic - 0.01, S, K, T, r, "call")

    upper = S
    with pytest.raises(ImpliedVolError):
        implied_volatility(upper + 1.0, S, K, T, r, "call")


def test_bisection_fallback_deep_otm() -> None:
    S, K, T, r = 100.0, 150.0, 0.25, 0.03
    sigma = 0.35
    market_price = float(put_price(S, K, T, r, sigma))
    recovered = implied_volatility(market_price, S, K, T, r, "put", sigma_init=0.05)
    assert recovered == pytest.approx(sigma, abs=1e-5)


def test_at_intrinsic_returns_sigma_min() -> None:
    S, K, T, r = 100.0, 100.0, 0.5, 0.05
    intrinsic = float(call_price(S, K, T, r, 1e-6))
    recovered = implied_volatility(intrinsic, S, K, T, r, "call")
    assert recovered == pytest.approx(1e-6, abs=1e-8)
