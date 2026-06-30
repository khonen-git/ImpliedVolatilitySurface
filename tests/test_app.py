"""Tests for Streamlit app helpers."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ivsurface.models.svi import SVIParameters, raw_svi_implied_vol_array
from ivsurface.surface.ssvi_surface import SSVISurface
from ivsurface.viz.helpers import (
    contract_row,
    list_cache_files,
    run_full_pipeline,
    run_heston_pipeline,
    run_pipeline,
    run_svi_pipeline,
    slice_market_context,
)


def _synthetic_clean_df() -> pd.DataFrame:
    fetched_at = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for expiry_str, t_years in [("2026-07-01", 0.5), ("2026-10-01", 0.75)]:
        expiry = pd.Timestamp(expiry_str, tz="UTC")
        params = SVIParameters(a=0.04, b=0.1, rho=-0.35, m=0.0, sigma=0.12, t_years=t_years)
        for k in np.linspace(0.05, 0.45, 6):
            forward = 100.5
            strike = forward * np.exp(k)
            iv = float(raw_svi_implied_vol_array(np.array([k]), params)[0])
            rows.append(
                {
                    "ticker": "SPY",
                    "underlying_price": 100.0,
                    "expiry": expiry,
                    "t_years": t_years,
                    "option_type": "call",
                    "strike": float(strike),
                    "bid": iv * 10,
                    "ask": iv * 10 + 0.1,
                    "last": iv * 10,
                    "volume": 100.0,
                    "open_interest": 100.0,
                    "implied_volatility": iv,
                    "fetched_at": fetched_at,
                    "risk_free_rate": 0.05,
                    "dividend_yield": 0.01,
                    "quote_source": "mid",
                    "mid_price": iv * 10,
                    "forward": forward,
                    "log_moneyness": k,
                    "spread_pct": 0.01,
                    "iv_mid": iv,
                }
            )
    return pd.DataFrame(rows)


def test_list_cache_files(tmp_path: Path) -> None:
    (tmp_path / "SPY_clean_20260101_120000.parquet").write_text("")
    (tmp_path / "SPY_clean_20260102_120000.parquet").write_text("")
    (tmp_path / "QQQ_clean_20260102_120000.parquet").write_text("")

    files = list_cache_files("SPY", tmp_path)
    assert len(files) == 2
    assert files[0].name == "SPY_clean_20260102_120000.parquet"


def test_run_pipeline_synthetic() -> None:
    df = _synthetic_clean_df()
    result = run_pipeline(df)
    assert not result.grid.empty
    assert result.calibrations is not None
    assert len(result.calibrations) >= 1
    assert result.metrics is not None
    assert not result.metrics.empty
    assert result.svi_surface is not None
    assert isinstance(result.svi_surface, SSVISurface)
    assert result.ssvi_params is not None
    assert result.metrics_ssvi is not None
    assert not result.metrics_ssvi.empty
    assert result.heston_params is None
    assert result.metrics_heston is None


def test_run_svi_pipeline_synthetic() -> None:
    df = _synthetic_clean_df()
    result = run_svi_pipeline(df)
    assert result.stats.get("svi_calibrated") is True
    assert result.stats.get("ssvi_calibrated") is True
    assert result.stats.get("heston_calibrated") is False


def test_run_heston_pipeline_synthetic() -> None:
    df = _synthetic_clean_df()
    result = run_heston_pipeline(df, heston_min_t_years=1 / 365)
    assert result.calibrations is None
    assert result.svi_surface is None
    assert result.heston_params is not None
    assert result.stats.get("heston_calibrated") is True
    assert result.stats.get("svi_calibrated") is False


def test_run_full_pipeline_synthetic() -> None:
    df = _synthetic_clean_df()
    result = run_full_pipeline(df, heston_min_t_years=1 / 365)
    assert result.calibrations is not None
    assert result.heston_params is not None
    assert result.stats.get("svi_calibrated") is True
    assert result.stats.get("heston_calibrated") is True


def test_run_full_pipeline_heston_only() -> None:
    df = _synthetic_clean_df()
    result = run_full_pipeline(df, run_svi=False, run_heston=True, heston_min_t_years=1 / 365)
    assert result.calibrations is None
    assert result.heston_params is not None


def test_slice_market_context() -> None:
    df = _synthetic_clean_df()
    expiry = pd.Timestamp(df["expiry"].iloc[0])
    ctx = slice_market_context(df, expiry)
    assert ctx["S"] == 100.0
    assert ctx["forward"] == 100.5


def test_contract_row() -> None:
    df = _synthetic_clean_df()
    row = df.iloc[0]
    found = contract_row(
        df,
        pd.Timestamp(row["expiry"]),
        str(row["option_type"]),
        float(row["strike"]),
    )
    assert float(found["strike"]) == float(row["strike"])
