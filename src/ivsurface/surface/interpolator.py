"""Two-dimensional implied volatility surface interpolation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


@dataclass
class IVSurfaceInterpolator:
    """Interpolator over (t_years, log_moneyness) implied volatility points."""

    _linear: LinearNDInterpolator
    _nearest: NearestNDInterpolator
    iv_min: float = 0.01
    iv_max: float = 3.0

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        iv_min: float = 0.01,
        iv_max: float = 3.0,
    ) -> IVSurfaceInterpolator:
        """Build an interpolator from a surface grid DataFrame."""
        required = {"t_years", "log_moneyness", "iv"}
        missing = required - set(df.columns)
        if missing:
            msg = f"Missing required columns: {sorted(missing)}"
            raise ValueError(msg)
        if df.empty:
            msg = "Cannot build interpolator from empty DataFrame"
            raise ValueError(msg)

        points = df[["t_years", "log_moneyness"]].to_numpy(dtype=float)
        values = df["iv"].to_numpy(dtype=float)
        return cls(
            _linear=LinearNDInterpolator(points, values),
            _nearest=NearestNDInterpolator(points, values),
            iv_min=iv_min,
            iv_max=iv_max,
        )

    def __call__(
        self,
        t_years: float | np.ndarray,
        log_moneyness: float | np.ndarray,
    ) -> np.ndarray:
        """Evaluate implied volatility at (T, k) points."""
        t_arr = np.asarray(t_years, dtype=float)
        k_arr = np.asarray(log_moneyness, dtype=float)
        query = np.column_stack([t_arr.ravel(), k_arr.ravel()])
        values = self._linear(query)
        nan_mask = np.isnan(values)
        if np.any(nan_mask):
            values[nan_mask] = self._nearest(query[nan_mask])
        values = np.clip(values, self.iv_min, self.iv_max)
        return values.reshape(t_arr.shape)

    def evaluate_grid(self, t_grid: np.ndarray, k_grid: np.ndarray) -> np.ndarray:
        """Evaluate implied volatility on a 2D meshgrid."""
        tt, kk = np.meshgrid(t_grid, k_grid, indexing="ij")
        return self(tt, kk)


def interpolation_error(df: pd.DataFrame, interpolator: IVSurfaceInterpolator) -> pd.DataFrame:
    """Compare market IV with interpolated values on each grid point."""
    iv_interp = interpolator(df["t_years"].to_numpy(), df["log_moneyness"].to_numpy())
    result = df.copy()
    result["iv_market"] = result["iv"]
    result["iv_interp"] = iv_interp
    result["error"] = result["iv_market"] - result["iv_interp"]
    return result
