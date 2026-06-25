"""Pure helpers for the Streamlit IV surface application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ivsurface.data.fetcher import DEFAULT_CACHE_DIR, load_options_chain
from ivsurface.data.pipeline import prepare_options_chain
from ivsurface.models.svi import (
    SVIParameters,
    calibrate_svi_surface,
    fit_metrics_surface,
)
from ivsurface.surface.grid import build_surface_grid
from ivsurface.surface.interpolator import IVSurfaceInterpolator


@dataclass(frozen=True)
class PipelineResult:
    df: pd.DataFrame
    grid: pd.DataFrame
    interpolator: IVSurfaceInterpolator
    calibrations: dict[pd.Timestamp, SVIParameters]
    metrics: pd.DataFrame
    stats: dict[str, object]


def list_cache_files(
    ticker: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[Path]:
    """Return cached clean parquet files for a ticker, newest first."""
    pattern = f"{ticker.upper()}_clean_*.parquet"
    files = sorted(cache_dir.glob(pattern), reverse=True)
    return files


def run_pipeline(df: pd.DataFrame, stats: dict[str, object] | None = None) -> PipelineResult:
    """Build surface grid, SVI calibrations, and interpolator from a clean chain."""
    if df.empty:
        msg = "Cannot run pipeline on empty DataFrame"
        raise ValueError(msg)

    grid = build_surface_grid(df)
    if grid.empty:
        msg = "Surface grid is empty after filtering"
        raise ValueError(msg)

    calibrations = calibrate_svi_surface(grid)
    metrics = fit_metrics_surface(grid, calibrations)
    interpolator = IVSurfaceInterpolator.from_dataframe(grid)

    pipeline_stats: dict[str, object] = {
        "final_rows": len(df),
        "surface_points": len(grid),
        "expiries": int(grid["expiry"].nunique()),
        "svi_slices": len(calibrations),
    }
    if stats:
        pipeline_stats.update(stats)

    return PipelineResult(
        df=df,
        grid=grid,
        interpolator=interpolator,
        calibrations=calibrations,
        metrics=metrics,
        stats=pipeline_stats,
    )


def contract_row(
    df: pd.DataFrame,
    expiry: pd.Timestamp,
    option_type: str,
    strike: float,
) -> pd.Series:
    """Return the matching option row for Greeks calculation."""
    expiry_ts = pd.Timestamp(expiry)
    matches = df[
        (pd.to_datetime(df["expiry"]) == expiry_ts)
        & (df["option_type"] == option_type)
        & (df["strike"] == strike)
    ]
    if matches.empty:
        msg = f"No contract found for expiry={expiry}, type={option_type}, strike={strike}"
        raise ValueError(msg)
    return matches.iloc[0]


def fetch_clean_chain(
    ticker: str,
    *,
    max_expiries: int = 6,
    source: str = "live",
    cache_path: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load a clean options chain from yfinance or parquet cache."""
    if source == "cache":
        if not cache_path:
            msg = "cache_path is required when source is cache"
            raise ValueError(msg)
        df = load_options_chain(cache_path)
        stats: dict[str, object] = {
            "ticker": ticker.upper(),
            "source": "cache",
            "cache_path": cache_path,
            "final_rows": len(df),
            "expiries": int(df["expiry"].nunique()) if not df.empty else 0,
        }
        if not df.empty and "fetched_at" in df.columns:
            stats["fetched_at"] = str(df["fetched_at"].iloc[0])
        if not df.empty and "underlying_price" in df.columns:
            stats["spot"] = float(df["underlying_price"].iloc[0])
        if not df.empty and "risk_free_rate" in df.columns:
            stats["risk_free_rate"] = float(df["risk_free_rate"].iloc[0])
        if not df.empty and "dividend_yield" in df.columns:
            stats["dividend_yield"] = float(df["dividend_yield"].iloc[0])
        return df, stats

    df, stats = prepare_options_chain(
        ticker,
        max_expiries=max_expiries,
        save=False,
    )
    stats = dict(stats)
    stats["source"] = "live"
    return df, stats
