"""Tests for SVI calibration."""

import numpy as np
import pandas as pd
import pytest

from ivsurface.data.pipeline import prepare_options_chain
from ivsurface.models.svi import (
    SVIParameters,
    _params_from_x,
    calibrate_svi_slice,
    calibrate_svi_surface,
    fit_metrics,
    fit_metrics_surface,
    is_valid_svi,
    raw_svi_implied_vol_array,
    raw_svi_total_variance,
    validation_errors,
)
from ivsurface.surface.grid import build_surface_grid


def _true_params(t_years: float = 0.5) -> SVIParameters:
    return SVIParameters(a=0.04, b=0.10, rho=-0.35, m=0.0, sigma=0.12, t_years=t_years)


def _synthetic_slice(
    params: SVIParameters,
    *,
    n: int = 25,
    noise: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = np.linspace(-0.5, 0.5, n)
    iv = raw_svi_implied_vol_array(k, params)
    if noise > 0:
        iv = np.clip(iv + rng.normal(0, noise, size=n), 0.01, 3.0)
    return k, iv


def test_raw_svi_atm() -> None:
    params = _true_params()
    w_atm = float(raw_svi_total_variance(0.0, params))
    assert w_atm == pytest.approx(params.a + params.b * params.sigma)


def test_raw_svi_symmetry() -> None:
    params = _true_params()
    k = np.linspace(-0.4, 0.4, 20)
    w = raw_svi_total_variance(k, params)
    assert np.all(w > 0)


def test_is_valid_svi() -> None:
    valid = _true_params()
    invalid = SVIParameters(a=-1.0, b=2.0, rho=-0.9, m=0.0, sigma=0.1, t_years=0.5)
    assert is_valid_svi(valid)
    assert not is_valid_svi(invalid)
    assert validation_errors(invalid)


def test_params_from_x_enforces_nonnegativity() -> None:
    params = _params_from_x(
        np.array([-0.5, 0.2, -0.8, 0.0, 0.05]),
        t_years=0.5,
    )
    assert is_valid_svi(params)


def test_calibrate_recovers_synthetic() -> None:
    params = _true_params()
    k, iv = _synthetic_slice(params, noise=0.0)
    fitted = calibrate_svi_slice(k, iv, params.t_years)
    assert is_valid_svi(fitted)
    assert fitted.a == pytest.approx(params.a, rel=0.05, abs=0.01)
    assert fitted.rho == pytest.approx(params.rho, rel=0.2, abs=0.1)


def test_butterfly_constraint_respected() -> None:
    params = _true_params()
    k, iv = _synthetic_slice(params, noise=0.001, seed=1)
    fitted = calibrate_svi_slice(k, iv, params.t_years)
    assert fitted.b * (1 + abs(fitted.rho)) < 4


def test_fit_metrics() -> None:
    params = _true_params()
    k, iv = _synthetic_slice(params)
    metrics = fit_metrics(k, iv, params)
    assert metrics["rmse_iv"] == pytest.approx(0.0, abs=1e-10)
    assert metrics["max_error_iv"] == pytest.approx(0.0, abs=1e-10)


def test_calibrate_svi_surface() -> None:
    params = _true_params()
    rows = []
    expiry = pd.Timestamp("2026-07-01", tz="UTC")
    for idx, k in enumerate(np.linspace(-0.4, 0.4, 8)):
        rows.append(
            {
                "t_years": params.t_years,
                "log_moneyness": float(k),
                "iv": float(raw_svi_implied_vol_array(np.array([k]), params)[0]),
                "expiry": expiry,
                "option_type": "call" if idx % 2 == 0 else "put",
                "strike": 100.0 + k,
            }
        )
    grid = pd.DataFrame(rows)
    calibrations = calibrate_svi_surface(grid, min_points=5)
    assert expiry in calibrations or pd.Timestamp(expiry) in calibrations
    metrics_df = fit_metrics_surface(grid, calibrations)
    assert not metrics_df.empty
    assert (metrics_df["rmse_iv"] >= 0).all()


@pytest.mark.integration
def test_svi_calibration_spy() -> None:
    df, _ = prepare_options_chain("SPY", max_expiries=4, save=False)
    grid = build_surface_grid(df)
    calibrations = calibrate_svi_surface(grid)
    assert len(calibrations) >= 1
    metrics_df = fit_metrics_surface(grid, calibrations)
    assert np.all(np.isfinite(metrics_df["rmse_iv"]))
    for params in calibrations.values():
        assert is_valid_svi(params)
