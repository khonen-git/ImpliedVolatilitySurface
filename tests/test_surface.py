"""Tests for implied volatility surface construction."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ivsurface.data.pipeline import prepare_options_chain
from ivsurface.surface.grid import SurfaceConfig, build_surface_grid
from ivsurface.surface.interpolator import IVSurfaceInterpolator, interpolation_error
from ivsurface.surface.smile import atm_iv_by_expiry, constant_vol_curve, smiles_by_expiry


def _surface_df() -> pd.DataFrame:
    expiry_short = pd.Timestamp("2026-04-01", tz="UTC")
    expiry_long = pd.Timestamp("2026-10-01", tz="UTC")
    fetched_at = datetime(2026, 1, 1, tzinfo=UTC)
    return pd.DataFrame(
        [
            {
                "ticker": "SPY",
                "underlying_price": 100.0,
                "expiry": expiry_short,
                "t_years": 0.25,
                "option_type": "call",
                "strike": 105.0,
                "forward": 100.5,
                "log_moneyness": np.log(105.0 / 100.5),
                "iv_mid": 0.22,
                "fetched_at": fetched_at,
            },
            {
                "ticker": "SPY",
                "underlying_price": 100.0,
                "expiry": expiry_short,
                "t_years": 0.25,
                "option_type": "put",
                "strike": 95.0,
                "forward": 100.5,
                "log_moneyness": np.log(95.0 / 100.5),
                "iv_mid": 0.24,
                "fetched_at": fetched_at,
            },
            {
                "ticker": "SPY",
                "underlying_price": 100.0,
                "expiry": expiry_short,
                "t_years": 0.25,
                "option_type": "call",
                "strike": 95.0,
                "forward": 100.5,
                "log_moneyness": np.log(95.0 / 100.5),
                "iv_mid": 0.30,
                "fetched_at": fetched_at,
            },
            {
                "ticker": "SPY",
                "underlying_price": 100.0,
                "expiry": expiry_long,
                "t_years": 0.75,
                "option_type": "put",
                "strike": 95.0,
                "forward": 101.0,
                "log_moneyness": np.log(95.0 / 101.0),
                "iv_mid": 0.20,
                "fetched_at": fetched_at,
            },
            {
                "ticker": "SPY",
                "underlying_price": 100.0,
                "expiry": expiry_long,
                "t_years": 0.75,
                "option_type": "call",
                "strike": 105.0,
                "forward": 101.0,
                "log_moneyness": np.log(105.0 / 101.0),
                "iv_mid": 0.18,
                "fetched_at": fetched_at,
            },
        ]
    )


def test_build_surface_grid_otm_filter() -> None:
    grid = build_surface_grid(_surface_df())
    assert len(grid) == 4
    assert set(grid["option_type"]) == {"call", "put"}
    assert ((grid["option_type"] == "call") & (grid["strike"] >= 100.5)).any()
    assert ((grid["option_type"] == "put") & (grid["strike"] <= 100.5)).any()
    assert not ((grid["option_type"] == "call") & (grid["strike"] < 100.5)).any()


def test_build_surface_grid_without_otm() -> None:
    grid = build_surface_grid(_surface_df(), SurfaceConfig(otm_only=False))
    assert len(grid) == 5


def test_smiles_by_expiry() -> None:
    grid = build_surface_grid(_surface_df())
    smiles = smiles_by_expiry(grid)
    assert len(smiles) == 2
    assert sum(len(v) for v in smiles.values()) == len(grid)


def test_atm_iv_by_expiry() -> None:
    grid = build_surface_grid(_surface_df())
    atm = atm_iv_by_expiry(grid)
    assert len(atm) == 2
    assert (atm["iv"] > 0).all()


def test_constant_vol_curve() -> None:
    grid = build_surface_grid(_surface_df())
    ref = constant_vol_curve(grid, sigma=0.25)
    assert len(ref) == len(grid)
    assert (ref["iv"] == 0.25).all()


def test_interpolator_exact_on_grid() -> None:
    grid = build_surface_grid(_surface_df())
    interpolator = IVSurfaceInterpolator.from_dataframe(grid)
    iv = interpolator(grid["t_years"].to_numpy(), grid["log_moneyness"].to_numpy())
    np.testing.assert_allclose(iv, grid["iv"].to_numpy(), rtol=0, atol=1e-10)


def test_interpolator_smooth_function() -> None:
    t = np.array([0.25, 0.5, 0.75, 1.0])
    k = np.array([-0.2, 0.0, 0.2])
    tt, kk = np.meshgrid(t, k, indexing="ij")
    iv_values = 0.15 + 0.05 * tt + 0.10 * kk**2
    rows = []
    expiry = pd.Timestamp("2026-01-01", tz="UTC")
    for idx in range(tt.size):
        rows.append(
            {
                "t_years": float(tt.ravel()[idx]),
                "log_moneyness": float(kk.ravel()[idx]),
                "iv": float(iv_values.ravel()[idx]),
                "expiry": expiry + pd.Timedelta(days=int(365 * tt.ravel()[idx])),
                "option_type": "call",
                "strike": 100.0,
            }
        )
    grid = pd.DataFrame(rows)
    interpolator = IVSurfaceInterpolator.from_dataframe(grid)
    test_t = np.array([0.3, 0.6, 0.9])
    test_k = np.array([-0.1, 0.05, 0.15])
    expected = 0.15 + 0.05 * test_t + 0.10 * test_k**2
    actual = interpolator(test_t, test_k)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.02)


def test_interpolation_error_columns() -> None:
    grid = build_surface_grid(_surface_df())
    interpolator = IVSurfaceInterpolator.from_dataframe(grid)
    errors = interpolation_error(grid, interpolator)
    assert {"iv_market", "iv_interp", "error"} <= set(errors.columns)
    assert len(errors) == len(grid)
    np.testing.assert_allclose(errors["error"], 0.0, atol=1e-10)


@pytest.mark.integration
def test_surface_pipeline_spy() -> None:
    df, _ = prepare_options_chain("SPY", max_expiries=4, save=False)
    grid = build_surface_grid(df)
    assert not grid.empty
    interpolator = IVSurfaceInterpolator.from_dataframe(grid)
    errors = interpolation_error(grid, interpolator)
    rmse = float(np.sqrt(np.mean(errors["error"] ** 2)))
    assert np.isfinite(rmse)
