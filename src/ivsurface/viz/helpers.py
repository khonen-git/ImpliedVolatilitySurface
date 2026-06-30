"""Pure helpers for the Streamlit IV surface application."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from ivsurface.data.fetcher import DEFAULT_CACHE_DIR, load_options_chain
from ivsurface.data.pipeline import prepare_options_chain
from ivsurface.data.rates import ExpiryMode, FetchConfig
from ivsurface.models.heston import (
    DEFAULT_MIN_T_YEARS,
    HestonParameters,
    calibrate_heston,
    fit_metrics_heston,
)
from ivsurface.models.ssvi import (
    SSVIParameters,
    calibrate_ssvi_surface,
)
from ivsurface.models.ssvi import (
    fit_metrics_surface as fit_metrics_ssvi_surface,
)
from ivsurface.models.svi import (
    CalibrationError,
    SVIParameters,
    calibrate_svi_surface,
    fit_metrics_surface,
)
from ivsurface.surface.grid import build_surface_grid
from ivsurface.surface.ssvi_surface import SSVISurface


@dataclass(frozen=True)
class PipelineResult:
    df: pd.DataFrame
    grid: pd.DataFrame
    stats: dict[str, object]
    calibrations: dict[pd.Timestamp, SVIParameters] | None = None
    metrics: pd.DataFrame | None = None
    svi_surface: SSVISurface | None = None
    ssvi_params: SSVIParameters | None = None
    metrics_ssvi: pd.DataFrame | None = None
    heston_params: HestonParameters | None = None
    metrics_heston: pd.DataFrame | None = None

    @property
    def metrics_svi(self) -> pd.DataFrame | None:
        """Raw SVI fit metrics by expiry."""
        return self.metrics


def list_cache_files(
    ticker: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[Path]:
    """Return cached clean parquet files for a ticker, newest first."""
    pattern = f"{ticker.upper()}_clean_*.parquet"
    files = sorted(cache_dir.glob(pattern), reverse=True)
    return files


def slice_market_context(df: pd.DataFrame, expiry: pd.Timestamp) -> dict[str, float]:
    """Return spot, rates, and forward for one expiry slice."""
    expiry_ts = pd.Timestamp(expiry)
    subset = df[pd.to_datetime(df["expiry"]) == expiry_ts]
    if subset.empty:
        msg = f"No market data found for expiry {expiry}"
        raise ValueError(msg)
    row = subset.iloc[0]
    return {
        "S": float(row["underlying_price"]),
        "r": float(row["risk_free_rate"]),
        "q": float(row["dividend_yield"]),
        "forward": float(row["forward"]),
    }


def _build_grid(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        msg = "Cannot run pipeline on empty DataFrame"
        raise ValueError(msg)
    grid = build_surface_grid(df)
    if grid.empty:
        msg = "Surface grid is empty after filtering"
        raise ValueError(msg)
    return grid


def _base_stats(df: pd.DataFrame, grid: pd.DataFrame) -> dict[str, object]:
    return {
        "final_rows": len(df),
        "surface_points": len(grid),
        "expiries": int(grid["expiry"].nunique()),
        "svi_calibrated": False,
        "heston_calibrated": False,
    }


def _merge_stats(
    pipeline_stats: dict[str, object],
    stats: dict[str, object] | None,
) -> dict[str, object]:
    merged = dict(pipeline_stats)
    if stats:
        merged.update(stats)
    return merged


def _merge_pipeline_results(
    svi_result: PipelineResult,
    heston_result: PipelineResult,
) -> PipelineResult:
    merged_stats = {**svi_result.stats, **heston_result.stats}
    merged_stats["svi_calibrated"] = svi_result.stats.get("svi_calibrated", False)
    merged_stats["heston_calibrated"] = heston_result.stats.get("heston_calibrated", False)
    if "heston_error" in heston_result.stats:
        merged_stats["heston_error"] = heston_result.stats["heston_error"]
    elif "heston_error" in merged_stats and heston_result.stats.get("heston_calibrated"):
        merged_stats.pop("heston_error", None)
    return replace(
        svi_result,
        stats=merged_stats,
        heston_params=heston_result.heston_params,
        metrics_heston=heston_result.metrics_heston,
    )


def run_svi_pipeline(
    df: pd.DataFrame,
    stats: dict[str, object] | None = None,
    *,
    grid: pd.DataFrame | None = None,
) -> PipelineResult:
    """Build the surface grid, SSVI surface, and raw SVI slice fits for comparison."""
    surface_grid = grid if grid is not None else _build_grid(df)
    ssvi_params = calibrate_ssvi_surface(surface_grid)
    metrics_ssvi = fit_metrics_ssvi_surface(surface_grid, ssvi_params)
    svi_surface = SSVISurface.from_parameters(ssvi_params)
    calibrations = calibrate_svi_surface(surface_grid)
    metrics = fit_metrics_surface(surface_grid, calibrations)

    pipeline_stats = _base_stats(df, surface_grid)
    pipeline_stats["svi_slices"] = len(calibrations)
    pipeline_stats["ssvi_slices"] = len(ssvi_params.slices)
    pipeline_stats["svi_calibrated"] = True
    pipeline_stats["ssvi_calibrated"] = True

    return PipelineResult(
        df=df,
        grid=surface_grid,
        stats=_merge_stats(pipeline_stats, stats),
        calibrations=calibrations,
        metrics=metrics,
        svi_surface=svi_surface,
        ssvi_params=ssvi_params,
        metrics_ssvi=metrics_ssvi,
    )


def run_heston_pipeline(
    df: pd.DataFrame,
    stats: dict[str, object] | None = None,
    *,
    grid: pd.DataFrame | None = None,
    heston_max_expiries: int = 4,
    heston_max_quotes: int | None = 120,
    heston_min_t_years: float = DEFAULT_MIN_T_YEARS,
    svi_calibrations: dict[pd.Timestamp, SVIParameters] | None = None,
    heston_use_svi_guess: bool = False,
) -> PipelineResult:
    """Calibrate Heston globally from market prices (no SVI required)."""
    surface_grid = grid if grid is not None else _build_grid(df)
    pipeline_stats = _base_stats(df, surface_grid)

    heston_params: HestonParameters | None = None
    metrics_heston: pd.DataFrame | None = None
    try:
        heston_params = calibrate_heston(
            surface_grid,
            df,
            max_expiries=heston_max_expiries,
            max_quotes=heston_max_quotes,
            min_t_years=heston_min_t_years,
            svi_calibrations=svi_calibrations,
            use_svi_initial_guess=heston_use_svi_guess,
        )
        metrics_heston = fit_metrics_heston(
            surface_grid,
            df,
            heston_params,
            max_expiries=heston_max_expiries,
            min_t_years=heston_min_t_years,
        )
        pipeline_stats["heston_calibrated"] = True
    except CalibrationError as exc:
        pipeline_stats["heston_error"] = str(exc)

    return PipelineResult(
        df=df,
        grid=surface_grid,
        stats=_merge_stats(pipeline_stats, stats),
        heston_params=heston_params,
        metrics_heston=metrics_heston,
    )


def run_full_pipeline(
    df: pd.DataFrame,
    stats: dict[str, object] | None = None,
    *,
    run_svi: bool = True,
    run_heston: bool = True,
    heston_max_expiries: int = 4,
    heston_max_quotes: int | None = 120,
    heston_min_t_years: float = DEFAULT_MIN_T_YEARS,
    heston_use_svi_guess: bool = True,
) -> PipelineResult:
    """Compose independent SVI and/or Heston pipelines on a clean chain."""
    if not run_svi and not run_heston:
        msg = "At least one of run_svi or run_heston must be True"
        raise ValueError(msg)

    if run_svi and run_heston:
        svi_result = run_svi_pipeline(df, stats=stats)
        heston_result = run_heston_pipeline(
            df,
            stats=None,
            grid=svi_result.grid,
            heston_max_expiries=heston_max_expiries,
            heston_max_quotes=heston_max_quotes,
            heston_min_t_years=heston_min_t_years,
            svi_calibrations=svi_result.calibrations,
            heston_use_svi_guess=heston_use_svi_guess,
        )
        return _merge_pipeline_results(svi_result, heston_result)

    if run_svi:
        return run_svi_pipeline(df, stats=stats)

    return run_heston_pipeline(
        df,
        stats=stats,
        heston_max_expiries=heston_max_expiries,
        heston_max_quotes=heston_max_quotes,
        heston_min_t_years=heston_min_t_years,
    )


def run_pipeline(
    df: pd.DataFrame,
    stats: dict[str, object] | None = None,
) -> PipelineResult:
    """Backward-compatible alias for the SVI-only pipeline."""
    return run_svi_pipeline(df, stats=stats)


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
    expiry_mode: ExpiryMode = "short",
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
        fetch_config=FetchConfig(max_expiries=max_expiries, expiry_mode=expiry_mode),
        save=False,
    )
    stats = dict(stats)
    stats["source"] = "live"
    return df, stats
