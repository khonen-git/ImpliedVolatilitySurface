"""Tests for Heston model pricing and calibration."""

import numpy as np
import pandas as pd
import pytest

from ivsurface.models.heston import (
    HestonParameters,
    calibrate_heston,
    carr_madan_call_price,
    fit_metrics_heston,
    heston_characteristic_function,
    heston_implied_vol_slice,
    heston_option_price,
    heston_put_price,
    is_valid_heston,
    validation_errors,
)
from ivsurface.models.svi import CalibrationError, calibrate_svi_surface
from ivsurface.pricing.black_scholes import call_price


def _default_params() -> HestonParameters:
    return HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.7)


def test_characteristic_function_at_zero() -> None:
    params = _default_params()
    cf = heston_characteristic_function(0.0, 1.0, params, 0.05, 0.01, 100.0)
    assert cf == pytest.approx(1.0 + 0.0j, abs=1e-10)


def test_put_call_parity() -> None:
    params = _default_params()
    S, T, r, q = 100.0, 1.0, 0.05, 0.01
    strikes = np.array([80.0, 100.0, 120.0])
    calls = carr_madan_call_price(S, strikes, T, r, q, params)
    puts = heston_put_price(S, strikes, T, r, q, params)
    lhs = calls - puts
    rhs = S * np.exp(-q * T) - strikes * np.exp(-r * T)
    assert lhs == pytest.approx(rhs, rel=1e-6, abs=1e-6)


def test_call_price_at_least_intrinsic() -> None:
    params = _default_params()
    S, T, r, q = 735.0, 28 / 365, 0.05, 0.01
    for K in (500.0, 650.0, 735.0, 820.0):
        price = heston_option_price(S, K, T, r, q, params, "call")
        intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
        assert price >= intrinsic - 1e-6


def test_put_price_nonnegative() -> None:
    params = _default_params()
    S, T, r, q = 735.0, 28 / 365, 0.05, 0.01
    forward = S * np.exp((r - q) * T)
    for k in np.linspace(-0.4, -0.05, 8):
        K = forward * np.exp(k)
        price = heston_option_price(S, K, T, r, q, params, "put")
        assert price >= 0.0


def test_implied_vol_left_wing_finite() -> None:
    params = _default_params()
    S, T, r, q, forward = 735.0, 28 / 365, 0.05, 0.01, 735.0 * np.exp(0.04 * 28 / 365)
    k = np.linspace(-0.25, -0.05, 9)
    iv = heston_implied_vol_slice(k, T, forward, r, q, params, S)
    assert np.all(np.isfinite(iv))
    assert np.all(iv > 0.01)


def test_smile_skew_direction() -> None:
    params = HestonParameters(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.5, rho=-0.85)
    S, T, r, q, forward = 735.0, 0.5, 0.05, 0.01, 735.0 * np.exp(0.04 * 0.5)
    k = np.linspace(-0.3, 0.3, 13)
    iv = heston_implied_vol_slice(k, T, forward, r, q, params, S)
    valid = np.isfinite(iv)
    assert valid.sum() >= 8
    left = iv[(k < -0.08) & valid].mean()
    right = iv[(k > 0.08) & valid].mean()
    assert left > right


def test_heston_reduces_to_bs_limit() -> None:
    var = 0.04
    params = HestonParameters(v0=var, kappa=10.0, theta=var, sigma_v=1e-4, rho=-0.5)
    S, K, T, r, q = 100.0, 100.0, 0.5, 0.05, 0.0
    heston_c = float(carr_madan_call_price(S, K, T, r, q, params))
    bs_c = float(call_price(S, K, T, r, np.sqrt(var), q))
    assert heston_c == pytest.approx(bs_c, rel=0.15, abs=0.8)


def test_is_valid_heston_feller() -> None:
    valid = _default_params()
    invalid = HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma_v=0.5, rho=-0.7)
    assert is_valid_heston(valid)
    assert not is_valid_heston(invalid)
    assert validation_errors(invalid)


def test_implied_vol_slice_shape() -> None:
    params = _default_params()
    k = np.linspace(-0.2, 0.2, 7)
    iv = heston_implied_vol_slice(k, 1.0, 100.0, 0.05, 0.01, params, 100.0)
    assert iv.shape == k.shape
    assert np.sum(np.isfinite(iv)) >= 5


def test_known_call_price_reference() -> None:
    """Regression against combined FFT/quadrature call pricing."""
    params = _default_params()
    price = float(carr_madan_call_price(100.0, 100.0, 1.0, 0.05, 0.01, params))
    assert price == pytest.approx(9.714552525275488, rel=1e-6)


def _synthetic_calibration_df(
    params: HestonParameters,
    *,
    noise: float = 0.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    expiry = pd.Timestamp("2026-07-01", tz="UTC")
    rows_grid = []
    rows_df = []
    S, r, q = 100.0, 0.05, 0.01
    forward = S * np.exp((r - q) * 0.5)
    for t_years in (0.5, 0.75):
        exp = expiry + pd.Timedelta(days=int((t_years - 0.5) * 365))
        for k in np.linspace(-0.25, 0.25, 8):
            strike = forward * np.exp(k)
            option_type = "call" if strike >= forward else "put"
            mid = float(heston_option_price(S, strike, t_years, r, q, params, option_type))
            if noise > 0:
                mid = max(mid + rng.normal(0, noise), 0.01)
            iv = 0.2
            row = {
                "expiry": exp,
                "t_years": t_years,
                "option_type": option_type,
                "strike": float(strike),
                "log_moneyness": float(k),
                "iv": iv,
            }
            rows_grid.append(row)
            rows_df.append(
                {
                    **row,
                    "underlying_price": S,
                    "risk_free_rate": r,
                    "dividend_yield": q,
                    "mid_price": mid,
                    "forward": forward,
                    "spread_pct": 0.01,
                }
            )
    return pd.DataFrame(rows_grid), pd.DataFrame(rows_df)


def test_calibrate_recovers_synthetic() -> None:
    true_params = _default_params()
    grid, df = _synthetic_calibration_df(true_params, noise=0.02, seed=1)
    fitted = calibrate_heston(grid, df, max_expiries=2, min_t_years=1 / 365)
    assert is_valid_heston(fitted)
    assert fitted.v0 == pytest.approx(true_params.v0, rel=0.5, abs=0.05)
    assert fitted.rho == pytest.approx(true_params.rho, rel=0.5, abs=0.3)


def test_min_t_years_requires_longer_expiries() -> None:
    params = _default_params()
    grid, df = _synthetic_calibration_df(params)
    grid_short = grid.copy()
    grid_short["t_years"] = 3 / 365
    df_short = df.copy()
    df_short["t_years"] = 3 / 365
    with pytest.raises(CalibrationError, match="Need at least 2 expiries"):
        calibrate_heston(grid_short, df_short, max_expiries=2, min_t_years=7 / 365)


def test_fit_metrics_heston() -> None:
    params = _default_params()
    grid, df = _synthetic_calibration_df(params, noise=0.0)
    metrics = fit_metrics_heston(grid, df, params, max_expiries=2, min_t_years=1 / 365)
    assert not metrics.empty
    assert (metrics["rmse_iv"] >= 0).all()


def test_calibrate_with_svi_initial_guess() -> None:
    true_params = _default_params()
    grid, df = _synthetic_calibration_df(true_params, noise=0.02, seed=2)
    svi = calibrate_svi_surface(grid)
    fitted = calibrate_heston(
        grid,
        df,
        max_expiries=2,
        min_t_years=1 / 365,
        svi_calibrations=svi,
        use_svi_initial_guess=True,
    )
    assert is_valid_heston(fitted)
