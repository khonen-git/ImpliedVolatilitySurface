"""SVI-based implied volatility surface evaluator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ivsurface.models.svi import SVIParameters, raw_svi_implied_vol, raw_svi_total_variance


@dataclass(frozen=True)
class SVISurface:
    """Evaluate implied volatility on (T, log_moneyness) from SVI slice calibrations."""

    calibrations: dict[pd.Timestamp, SVIParameters]
    iv_min: float = 0.01
    iv_max: float = 3.0

    def __post_init__(self) -> None:
        if not self.calibrations:
            msg = "SVISurface requires at least one calibrated expiry"
            raise ValueError(msg)

    @classmethod
    def from_calibrations(
        cls,
        calibrations: dict[pd.Timestamp, SVIParameters],
        *,
        iv_min: float = 0.01,
        iv_max: float = 3.0,
    ) -> SVISurface:
        """Build a surface from per-expiry SVI parameters."""
        return cls(calibrations=calibrations, iv_min=iv_min, iv_max=iv_max)

    @property
    def slices(self) -> list[SVIParameters]:
        """Return calibrated slices sorted by maturity."""
        return sorted(self.calibrations.values(), key=lambda params: params.t_years)

    @property
    def t_nodes(self) -> np.ndarray:
        """Maturity grid used for calendar interpolation."""
        return np.array([params.t_years for params in self.slices], dtype=float)

    def total_variance(
        self,
        t_years: float | np.ndarray,
        log_moneyness: float | np.ndarray,
    ) -> np.ndarray:
        """Return total implied variance w(T, k) with linear calendar interpolation."""
        t_arr = np.asarray(t_years, dtype=float)
        k_arr = np.asarray(log_moneyness, dtype=float)
        t_b, k_b = np.broadcast_arrays(t_arr, k_arr)
        flat_t = t_b.ravel()
        flat_k = k_b.ravel()

        slices = self.slices
        t_nodes = self.t_nodes
        w_values = np.empty(flat_t.shape[0], dtype=float)
        for idx, (t_val, k_val) in enumerate(zip(flat_t, flat_k, strict=True)):
            w_values[idx] = self._interpolate_total_variance(
                float(t_val),
                float(k_val),
                slices,
                t_nodes,
            )
        return w_values.reshape(t_b.shape)

    def __call__(
        self,
        t_years: float | np.ndarray,
        log_moneyness: float | np.ndarray,
    ) -> np.ndarray:
        """Evaluate implied volatility sigma(T, k)."""
        t_arr = np.asarray(t_years, dtype=float)
        if np.any(t_arr <= 0):
            msg = "t_years must be strictly positive"
            raise ValueError(msg)
        w = self.total_variance(t_arr, log_moneyness)
        iv = np.sqrt(np.maximum(w, 0.0) / t_arr)
        return np.clip(iv, self.iv_min, self.iv_max)

    def evaluate_grid(self, t_grid: np.ndarray, k_grid: np.ndarray) -> np.ndarray:
        """Evaluate implied volatility on a 2D meshgrid."""
        tt, kk = np.meshgrid(t_grid, k_grid, indexing="ij")
        return self(tt, kk)

    def _interpolate_total_variance(
        self,
        t_years: float,
        log_moneyness: float,
        slices: list[SVIParameters],
        t_nodes: np.ndarray,
    ) -> float:
        if t_years <= t_nodes[0]:
            return float(raw_svi_total_variance(log_moneyness, slices[0]))
        if t_years >= t_nodes[-1]:
            return float(raw_svi_total_variance(log_moneyness, slices[-1]))

        idx = int(np.searchsorted(t_nodes, t_years, side="right"))
        params_lo = slices[idx - 1]
        params_hi = slices[idx]
        t_lo = params_lo.t_years
        t_hi = params_hi.t_years
        w_lo = float(raw_svi_total_variance(log_moneyness, params_lo))
        w_hi = float(raw_svi_total_variance(log_moneyness, params_hi))
        weight = (t_years - t_lo) / (t_hi - t_lo)
        return (1.0 - weight) * w_lo + weight * w_hi

    def iv_at_expiry(
        self,
        expiry: pd.Timestamp,
        log_moneyness: float | np.ndarray,
    ) -> np.ndarray:
        """Evaluate the calibrated SVI slice for one expiry."""
        params = self.calibrations.get(pd.Timestamp(expiry))
        if params is None:
            msg = f"No SVI calibration found for expiry {expiry}"
            raise KeyError(msg)
        return raw_svi_implied_vol(log_moneyness, params.t_years, params)


def svi_surface_error(grid: pd.DataFrame, surface: SVISurface) -> pd.DataFrame:
    """Compare market IV with the SVI surface on each grid point."""
    iv_model = surface(grid["t_years"].to_numpy(), grid["log_moneyness"].to_numpy())
    result = grid.copy()
    result["iv_market"] = result["iv"]
    result["iv_svi_surface"] = iv_model
    result["error"] = result["iv_market"] - result["iv_svi_surface"]
    return result
