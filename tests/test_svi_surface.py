"""Tests for SVISurface evaluation."""

import numpy as np
import pandas as pd
import pytest

from ivsurface.models.svi import SVIParameters, calibrate_svi_slice, raw_svi_implied_vol_array
from ivsurface.surface.svi_surface import SVISurface, svi_surface_error


def _params(t_years: float, *, m: float = 0.0) -> SVIParameters:
    return SVIParameters(a=0.04, b=0.10, rho=-0.35, m=m, sigma=0.12, t_years=t_years)


def _calibrations() -> dict[pd.Timestamp, SVIParameters]:
    exp_short = pd.Timestamp("2026-07-01", tz="UTC")
    exp_long = pd.Timestamp("2026-10-01", tz="UTC")
    return {
        exp_short: _params(0.5),
        exp_long: _params(0.75, m=0.02),
    }


def test_slice_consistency_at_calibrated_maturity() -> None:
    calibrations = _calibrations()
    surface = SVISurface.from_calibrations(calibrations)
    for params in calibrations.values():
        k = np.linspace(-0.3, 0.3, 11)
        expected = raw_svi_implied_vol_array(k, params)
        actual = surface(params.t_years, k)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def test_calendar_interpolation_between_slices() -> None:
    surface = SVISurface.from_calibrations(_calibrations())
    t_mid = 0.625
    k = 0.0
    w = surface.total_variance(t_mid, k)
    w_lo = surface.total_variance(0.5, k)
    w_hi = surface.total_variance(0.75, k)
    assert w_lo <= w <= w_hi or w_hi <= w <= w_lo
    assert np.isfinite(w)


def test_extrapolation_uses_boundary_slices() -> None:
    surface = SVISurface.from_calibrations(_calibrations())
    iv_short = surface(0.25, 0.0)
    iv_long = surface(1.0, 0.0)
    assert np.isfinite(iv_short)
    assert np.isfinite(iv_long)
    assert surface.iv_min <= float(iv_short) <= surface.iv_max


def test_evaluate_grid_shape() -> None:
    surface = SVISurface.from_calibrations(_calibrations())
    t_grid = np.linspace(0.5, 0.75, 5)
    k_grid = np.linspace(-0.2, 0.2, 7)
    iv_grid = surface.evaluate_grid(t_grid, k_grid)
    assert iv_grid.shape == (len(t_grid), len(k_grid))
    assert np.all(np.isfinite(iv_grid))


def test_svi_surface_error_on_calibrated_grid() -> None:
    params = _params(0.5)
    k = np.linspace(-0.4, 0.4, 12)
    iv = raw_svi_implied_vol_array(k, params)
    noisy_iv = iv + np.linspace(-0.005, 0.005, len(k))
    fitted = calibrate_svi_slice(k, noisy_iv, params.t_years)
    expiry = pd.Timestamp("2026-07-01", tz="UTC")
    grid = pd.DataFrame(
        {
            "t_years": params.t_years,
            "log_moneyness": k,
            "iv": noisy_iv,
            "expiry": expiry,
            "option_type": ["call"] * len(k),
            "strike": np.exp(k) * 100.0,
        }
    )
    surface = SVISurface.from_calibrations({expiry: fitted})
    errors = svi_surface_error(grid, surface)
    rmse = float(np.sqrt(np.mean(errors["error"] ** 2)))
    assert rmse < 0.02


def test_empty_calibrations_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        SVISurface.from_calibrations({})
