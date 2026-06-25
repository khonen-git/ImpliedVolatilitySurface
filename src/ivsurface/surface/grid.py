"""Build implied volatility surface grids from cleaned options data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SurfaceConfig:
    iv_column: str = "iv_mid"
    otm_only: bool = True
    option_types: tuple[str, ...] = ("call", "put")


def build_surface_grid(
    df: pd.DataFrame,
    config: SurfaceConfig | None = None,
) -> pd.DataFrame:
    """Build a normalized IV surface grid from a cleaned options chain."""
    cfg = config or SurfaceConfig()
    required = {"t_years", "log_moneyness", cfg.iv_column, "expiry", "option_type", "strike"}
    missing = required - set(df.columns)
    if missing:
        msg = f"Missing required columns: {sorted(missing)}"
        raise ValueError(msg)

    grid = df.copy()
    grid = grid[grid["option_type"].isin(cfg.option_types)]
    grid = grid[grid[cfg.iv_column].notna()]

    if cfg.otm_only:
        if "forward" not in grid.columns:
            msg = "OTM filtering requires a 'forward' column"
            raise ValueError(msg)
        otm_call = (grid["option_type"] == "call") & (grid["strike"] >= grid["forward"])
        otm_put = (grid["option_type"] == "put") & (grid["strike"] <= grid["forward"])
        grid = grid[otm_call | otm_put]

    grid = grid.rename(columns={cfg.iv_column: "iv"})
    grid = grid.drop_duplicates(subset=["expiry", "strike", "option_type"])
    grid = grid.sort_values(["t_years", "log_moneyness"]).reset_index(drop=True)

    return grid[
        [
            "t_years",
            "log_moneyness",
            "iv",
            "expiry",
            "option_type",
            "strike",
        ]
    ]
