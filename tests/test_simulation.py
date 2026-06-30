"""Tests for Monte Carlo simulation, hedging, and exotic pricing."""

import numpy as np
import pytest

from ivsurface.models.heston import HestonParameters, carr_madan_call_price
from ivsurface.simulation import (
    delta_hedge_backtest,
    digital_call_price,
    down_out_call_price_fourier,
    down_out_call_price_mc,
    heston_mc_european_price,
    simulate_heston,
)


def _default_params() -> HestonParameters:
    return HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.7)


def test_simulate_heston_shapes() -> None:
    params = _default_params()
    paths = simulate_heston(100.0, params, 0.5, 0.05, 0.01, n_paths=128, n_steps=32, seed=1)
    assert paths.spot.shape == (33, 128)
    assert paths.variance.shape == (33, 128)
    assert np.all(paths.spot > 0)
    assert np.all(paths.variance >= 0)


def test_heston_mc_near_fft_call() -> None:
    params = _default_params()
    S, K, T, r, q = 100.0, 100.0, 0.5, 0.05, 0.01
    fft_price = float(carr_madan_call_price(S, K, T, r, q, params))
    mc_price = heston_mc_european_price(
        S,
        K,
        T,
        r,
        q,
        params,
        "call",
        n_paths=40_000,
        n_steps=64,
        seed=2,
    )
    assert mc_price == pytest.approx(fft_price, rel=0.05, abs=0.5)


def test_digital_call_in_unit_interval() -> None:
    params = _default_params()
    price = digital_call_price(100.0, 100.0, 0.5, 0.05, 0.01, params)
    assert 0.0 < price < np.exp(-0.05 * 0.5)


def test_down_out_call_mc_below_spot() -> None:
    params = _default_params()
    price = down_out_call_price_mc(
        100.0,
        100.0,
        80.0,
        0.5,
        0.05,
        0.01,
        params,
        n_paths=10_000,
        n_steps=64,
        seed=3,
    )
    vanilla = heston_mc_european_price(
        100.0,
        100.0,
        0.5,
        0.05,
        0.01,
        params,
        "call",
        n_paths=10_000,
        n_steps=64,
        seed=3,
    )
    assert 0.0 <= price <= vanilla


def test_down_out_call_fourier_positive() -> None:
    params = _default_params()
    price = down_out_call_price_fourier(100.0, 100.0, 80.0, 0.5, 0.05, 0.01, params)
    assert price >= 0.0


def test_bs_delta_hedge_on_bs_path_low_error() -> None:
    S0, K, T, r, q, sigma = 100.0, 100.0, 0.5, 0.05, 0.01, 0.20
    n_steps = 126
    rng = np.random.default_rng(4)
    spot = np.empty(n_steps + 1)
    spot[0] = S0
    dt = T / n_steps
    for idx in range(n_steps):
        z = rng.standard_normal()
        spot[idx + 1] = spot[idx] * np.exp(
            (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        )

    result = delta_hedge_backtest(
        S0,
        K,
        T,
        r,
        q,
        "call",
        hedge_model="bs",
        sigma=sigma,
        spot_path=spot,
    )
    assert abs(result.hedging_error) < 1.5


def test_bs_hedge_on_heston_path_has_error() -> None:
    params = _default_params()
    result = delta_hedge_backtest(
        100.0,
        100.0,
        0.5,
        0.05,
        0.01,
        "call",
        hedge_model="bs",
        sigma=0.20,
        params=params,
        n_steps=52,
        seed=5,
    )
    assert abs(result.hedging_error) > 0.01


def test_known_digital_reference() -> None:
    """Regression against a high-resolution Gil-Pelaez integral."""
    params = _default_params()
    price = digital_call_price(100.0, 100.0, 1.0, 0.05, 0.01, params, n=20_000)
    assert price == pytest.approx(0.570254, rel=1e-4)
