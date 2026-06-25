"""Tests for Black-Scholes-Merton pricing."""

import numpy as np
import pytest
from py_vollib.black_scholes import black_scholes as py_bs
from py_vollib.black_scholes_merton import black_scholes_merton as py_bsm

from ivsurface.pricing.black_scholes import call_price, forward_price, put_price
from ivsurface.pricing.greeks import gamma


def _random_grid(n: int, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "S": rng.uniform(50, 200, n),
        "K": rng.uniform(50, 200, n),
        "T": rng.uniform(0.05, 2.0, n),
        "r": rng.uniform(0.0, 0.08, n),
        "sigma": rng.uniform(0.05, 0.8, n),
        "q": rng.uniform(0.0, 0.05, n),
    }


def test_put_call_parity() -> None:
    grid = _random_grid(100)
    calls = call_price(grid["S"], grid["K"], grid["T"], grid["r"], grid["sigma"], grid["q"])
    puts = put_price(grid["S"], grid["K"], grid["T"], grid["r"], grid["sigma"], grid["q"])
    lhs = calls - puts
    rhs = grid["S"] * np.exp(-grid["q"] * grid["T"]) - grid["K"] * np.exp(-grid["r"] * grid["T"])
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-10)


def test_forward_price() -> None:
    S, T, r, q = 100.0, 0.5, 0.05, 0.02
    expected = S * np.exp((r - q) * T)
    assert forward_price(S, T, r, q) == pytest.approx(expected)


def test_limit_T_zero() -> None:
    S, K, r, sigma, q = 105.0, 100.0, 0.05, 0.2, 0.01
    assert float(call_price(S, K, 0.0, r, sigma, q)) == pytest.approx(5.0)
    assert float(put_price(S, K, 0.0, r, sigma, q)) == pytest.approx(0.0)
    assert float(put_price(95.0, 100.0, 0.0, r, sigma, q)) == pytest.approx(5.0)


def test_limit_sigma_zero() -> None:
    S, K, T, r, q = 100.0, 100.0, 0.5, 0.05, 0.02
    forward_call = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    forward_put = max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)
    assert float(call_price(S, K, T, r, 0.0, q)) == pytest.approx(forward_call)
    assert float(put_price(S, K, T, r, 0.0, q)) == pytest.approx(forward_put)


def test_cross_check_py_vollib_q0() -> None:
    grid = _random_grid(50, seed=7)
    q0 = np.zeros_like(grid["q"])
    for idx in range(len(grid["S"])):
        flag = "c" if idx % 2 == 0 else "p"
        S, K, T, r, sigma = (
            grid["S"][idx],
            grid["K"][idx],
            grid["T"][idx],
            grid["r"][idx],
            grid["sigma"][idx],
        )
        ours = (
            float(call_price(S, K, T, r, sigma))
            if flag == "c"
            else float(put_price(S, K, T, r, sigma))
        )
        ref = py_bs(flag, S, K, T, r, sigma)
        assert ours == pytest.approx(ref, abs=1e-6)

    calls = call_price(grid["S"], grid["K"], grid["T"], grid["r"], grid["sigma"], q0)
    puts = put_price(grid["S"], grid["K"], grid["T"], grid["r"], grid["sigma"], q0)
    assert calls.shape == grid["S"].shape
    assert puts.shape == grid["S"].shape


def test_cross_check_py_vollib_merton() -> None:
    grid = _random_grid(50, seed=11)
    for idx in range(len(grid["S"])):
        flag = "c" if idx % 2 == 0 else "p"
        S, K, T, r, sigma, q = (
            grid["S"][idx],
            grid["K"][idx],
            grid["T"][idx],
            grid["r"][idx],
            grid["sigma"][idx],
            grid["q"][idx],
        )
        ours = (
            float(call_price(S, K, T, r, sigma, q))
            if flag == "c"
            else float(put_price(S, K, T, r, sigma, q))
        )
        ref = py_bsm(flag, S, K, T, r, sigma, q)
        assert ours == pytest.approx(ref, abs=1e-6)


def test_vectorized() -> None:
    S = np.array([100.0, 110.0, 90.0])
    K = np.array([100.0, 100.0, 100.0])
    T = np.array([0.5, 1.0, 0.25])
    r = np.array([0.05, 0.04, 0.03])
    sigma = np.array([0.2, 0.25, 0.3])
    q = np.array([0.01, 0.0, 0.02])

    calls = call_price(S, K, T, r, sigma, q)
    puts = put_price(S, K, T, r, sigma, q)
    assert calls.shape == (3,)
    assert puts.shape == (3,)
    assert np.all(calls >= 0)
    assert np.all(puts >= 0)

    call_gamma = gamma(S, K, T, r, sigma, q)
    put_gamma = gamma(S, K, T, r, sigma, q)
    np.testing.assert_allclose(call_gamma, put_gamma)


def test_scalar_spot_vector_strikes() -> None:
    """Notebook use case: fixed spot, price a range of strikes."""
    S, T, r, sigma, q = 100.0, 0.5, 0.05, 0.20, 0.02
    strikes = np.linspace(70, 130, 80)

    calls = call_price(S, strikes, T, r, sigma, q)
    puts = put_price(S, strikes, T, r, sigma, q)

    assert calls.shape == strikes.shape
    assert puts.shape == strikes.shape
    assert np.all(calls >= 0)
    assert np.all(puts >= 0)
    assert float(calls[strikes <= S][-1]) > float(calls[strikes > S][0])


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        call_price(-1.0, 100.0, 0.5, 0.05, 0.2)
