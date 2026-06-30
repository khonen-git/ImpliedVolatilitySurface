"""SSVI-based implied volatility surface evaluator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ivsurface.models.ssvi import SSVIParameters, ssvi_implied_vol, ssvi_total_variance


@dataclass(frozen=True)
class SSVISurface:
    """Evaluate implied volatility on (T, k) from global SSVI parameters."""

    params: SSVIParameters
    iv_min: float = 0.01
    iv_max: float = 3.0

    @classmethod
    def from_parameters(
        cls,
        params: SSVIParameters,
        *,
        iv_min: float = 0.01,
        iv_max: float = 3.0,
    ) -> SSVISurface:
        """Build a surface from calibrated SSVI parameters."""
        return cls(params=params, iv_min=iv_min, iv_max=iv_max)

    @property
    def slices(self) -> list:
        return self.params.sorted_slices

    @property
    def t_nodes(self) -> np.ndarray:
        return np.array([item.t_years for item in self.slices], dtype=float)

    def _theta_at(self, t_years: float) -> float:
        slices = self.slices
        t_nodes = self.t_nodes
        thetas = np.array([item.theta for item in slices], dtype=float)
        if t_years <= t_nodes[0]:
            return float(thetas[0])
        if t_years >= t_nodes[-1]:
            return float(thetas[-1])
        idx = int(np.searchsorted(t_nodes, t_years, side="right"))
        t_lo, t_hi = float(t_nodes[idx - 1]), float(t_nodes[idx])
        theta_lo, theta_hi = float(thetas[idx - 1]), float(thetas[idx])
        weight = (t_years - t_lo) / (t_hi - t_lo)
        return (1.0 - weight) * theta_lo + weight * theta_hi

    def total_variance(
        self,
        t_years: float | np.ndarray,
        log_moneyness: float | np.ndarray,
    ) -> np.ndarray:
        """Return total implied variance w(T, k) from SSVI with linear theta interpolation."""
        t_arr = np.asarray(t_years, dtype=float)
        k_arr = np.asarray(log_moneyness, dtype=float)
        t_b, k_b = np.broadcast_arrays(t_arr, k_arr)
        flat_t = t_b.ravel()
        flat_k = k_b.ravel()
        w_values = np.empty(flat_t.shape[0], dtype=float)
        for idx, (t_val, k_val) in enumerate(zip(flat_t, flat_k, strict=True)):
            theta = self._theta_at(float(t_val))
            w_values[idx] = float(
                ssvi_total_variance(
                    float(k_val),
                    theta,
                    self.params.rho,
                    self.params.eta,
                    self.params.gamma,
                )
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

    def iv_at_expiry(
        self,
        expiry: pd.Timestamp,
        log_moneyness: float | np.ndarray,
    ) -> np.ndarray:
        """Evaluate the SSVI slice for one calibrated expiry."""
        expiry_ts = pd.Timestamp(expiry)
        slice_meta = next((item for item in self.slices if item.expiry == expiry_ts), None)
        if slice_meta is None:
            msg = f"No SSVI slice found for expiry {expiry}"
            raise KeyError(msg)
        return ssvi_implied_vol(
            log_moneyness,
            slice_meta.t_years,
            slice_meta.theta,
            self.params.rho,
            self.params.eta,
            self.params.gamma,
        )


def ssvi_surface_error(grid: pd.DataFrame, surface: SSVISurface) -> pd.DataFrame:
    """Compare market IV with the SSVI surface on each grid point."""
    iv_model = surface(grid["t_years"].to_numpy(), grid["log_moneyness"].to_numpy())
    result = grid.copy()
    result["iv_market"] = result["iv"]
    result["iv_ssvi_surface"] = iv_model
    result["error"] = result["iv_market"] - result["iv_ssvi_surface"]
    return result
