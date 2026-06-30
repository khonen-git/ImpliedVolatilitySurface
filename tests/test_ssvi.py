"""Tests for SSVI calibration and surface evaluation."""

import numpy as np
import pandas as pd
import pytest

from ivsurface.models.ssvi import (
    SSVIParameters,
    SSVISlice,
    calibrate_ssvi_surface,
    is_valid_ssvi,
    ssvi_implied_vol,
    ssvi_total_variance,
)
from ivsurface.models.svi import SVIParameters, raw_svi_implied_vol_array
from ivsurface.surface.ssvi_surface import SSVISurface


def _synthetic_grid(*, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for expiry_str, t_years in [("2026-07-01", 0.5), ("2026-10-01", 0.75)]:
        expiry = pd.Timestamp(expiry_str, tz="UTC")
        params = SVIParameters(a=0.04, b=0.10, rho=-0.35, m=0.0, sigma=0.12, t_years=t_years)
        for k in np.linspace(-0.35, 0.35, 10):
            iv = float(raw_svi_implied_vol_array(np.array([k]), params)[0])
            if noise > 0:
                iv = float(np.clip(iv + rng.normal(0, noise), 0.01, 3.0))
            rows.append(
                {
                    "t_years": t_years,
                    "log_moneyness": float(k),
                    "iv": iv,
                    "expiry": expiry,
                    "option_type": "call",
                    "strike": 100.0 * np.exp(k),
                }
            )
    return pd.DataFrame(rows)


def test_ssvi_total_variance_atm() -> None:
    theta = 0.08
    w = float(ssvi_total_variance(0.0, theta, rho=-0.4, eta=0.3, gamma=0.4))
    assert w == pytest.approx(theta, rel=1e-6)


def test_calibrate_ssvi_recovers_synthetic() -> None:
    grid = _synthetic_grid()
    params = calibrate_ssvi_surface(grid)
    assert is_valid_ssvi(params)
    assert len(params.slices) == 2


def test_ssvi_surface_slice_consistency() -> None:
    grid = _synthetic_grid()
    params = calibrate_ssvi_surface(grid)
    surface = SSVISurface.from_parameters(params)
    for item in params.slices:
        k = np.linspace(-0.2, 0.2, 9)
        expected = ssvi_implied_vol(
            k,
            item.t_years,
            item.theta,
            params.rho,
            params.eta,
            params.gamma,
        )
        actual = surface.iv_at_expiry(item.expiry, k)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def test_ssvi_surface_calendar_interpolation() -> None:
    grid = _synthetic_grid()
    params = calibrate_ssvi_surface(grid)
    surface = SSVISurface.from_parameters(params)
    iv = surface(0.625, 0.0)
    assert np.isfinite(iv)
    assert surface.iv_min <= float(iv) <= surface.iv_max


def test_ssvi_matches_slice_theta() -> None:
    params = SSVIParameters(
        rho=-0.35,
        eta=0.25,
        gamma=0.4,
        slices=(
            SSVISlice(pd.Timestamp("2026-07-01", tz="UTC"), 0.5, 0.08),
            SSVISlice(pd.Timestamp("2026-10-01", tz="UTC"), 0.75, 0.10),
        ),
    )
    surface = SSVISurface.from_parameters(params)
    w = float(surface.total_variance(0.5, 0.0))
    assert w == pytest.approx(0.08, rel=1e-3)
