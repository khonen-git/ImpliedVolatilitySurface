"""Surface SVI (SSVI) global parametrization and calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ivsurface.models.svi import MIN_SLICE_POINTS, PENALTY_WEIGHT, CalibrationError

MIN_THETA = 1e-8
MIN_SLICES = 2


@dataclass(frozen=True)
class SSVISlice:
    expiry: pd.Timestamp
    t_years: float
    theta: float


@dataclass(frozen=True)
class SSVIParameters:
    rho: float
    eta: float
    gamma: float
    slices: tuple[SSVISlice, ...]

    @property
    def sorted_slices(self) -> list[SSVISlice]:
        return sorted(self.slices, key=lambda item: item.t_years)


def phi(theta: float, eta: float, gamma: float) -> float:
    """SSVI skew function phi(theta) (Gatheral-Jacquier)."""
    theta_eff = max(theta, MIN_THETA)
    return eta / (theta_eff**gamma * (1.0 + theta_eff) ** (1.0 - gamma))


def ssvi_total_variance(
    log_moneyness: float | np.ndarray,
    theta: float,
    rho: float,
    eta: float,
    gamma: float,
) -> np.ndarray:
    """Return total variance w(k, theta) under the SSVI formula."""
    k_arr = np.asarray(log_moneyness, dtype=float)
    theta_eff = max(float(theta), MIN_THETA)
    rho = float(np.clip(rho, -0.999, 0.999))
    ph = phi(theta_eff, eta, gamma)
    root = np.sqrt((ph * k_arr + rho) ** 2 + (1.0 - rho**2))
    return theta_eff / 2.0 * (1.0 + rho * ph * k_arr + root)


def ssvi_implied_vol(
    log_moneyness: float | np.ndarray,
    t_years: float,
    theta: float,
    rho: float,
    eta: float,
    gamma: float,
) -> np.ndarray:
    """Convert SSVI total variance to implied volatility."""
    if t_years <= 0:
        msg = "t_years must be positive"
        raise ValueError(msg)
    w = ssvi_total_variance(log_moneyness, theta, rho, eta, gamma)
    return np.sqrt(np.maximum(w, 0.0) / t_years)


def _butterfly_gap(
    log_moneyness: float | np.ndarray,
    theta: float,
    rho: float,
    eta: float,
    gamma: float,
) -> float:
    """Return positive mass where the Gatheral butterfly condition is violated."""
    k_arr = np.asarray(log_moneyness, dtype=float)
    w = ssvi_total_variance(k_arr, theta, rho, eta, gamma)
    dk = 1e-5
    w_plus = ssvi_total_variance(k_arr + dk, theta, rho, eta, gamma)
    w_minus = ssvi_total_variance(k_arr - dk, theta, rho, eta, gamma)
    dw = (w_plus - w_minus) / (2.0 * dk)
    ratio = k_arr * dw / (2.0 * np.maximum(w, MIN_THETA))
    term1 = (1.0 - ratio) ** 2
    term2 = (dw**2 / 4.0) * (1.0 / np.maximum(w, MIN_THETA) + 0.25)
    g = term1 - term2 + dw / 2.0
    return float(np.sum(np.maximum(-g, 0.0)))


def validation_errors(params: SSVIParameters) -> list[str]:
    """Return human-readable SSVI validation errors."""
    errors: list[str] = []
    if abs(params.rho) >= 1:
        errors.append("rho must satisfy |rho| < 1")
    if params.eta <= 0:
        errors.append("eta must be strictly positive")
    if params.gamma <= 0 or params.gamma > 0.5:
        errors.append("gamma must lie in (0, 0.5]")
    if len(params.slices) < MIN_SLICES:
        errors.append(f"at least {MIN_SLICES} slices are required")
    for item in params.slices:
        if item.theta <= 0:
            errors.append(f"theta must be positive for expiry {item.expiry}")
    return errors


def is_valid_ssvi(params: SSVIParameters) -> bool:
    """Return True if SSVI parameters satisfy basic constraints."""
    return not validation_errors(params)


def _atm_theta(log_moneyness: np.ndarray, iv: np.ndarray, t_years: float) -> float:
    atm_idx = int(np.argmin(np.abs(log_moneyness)))
    iv_atm = float(iv[atm_idx])
    return max(iv_atm**2 * t_years, MIN_THETA)


def _prepare_slices(grid: pd.DataFrame) -> list[SSVISlice]:
    slices: list[SSVISlice] = []
    for expiry, group in grid.groupby("expiry", sort=True):
        if len(group) < MIN_SLICE_POINTS:
            continue
        t_years = float(group["t_years"].iloc[0])
        theta = _atm_theta(
            group["log_moneyness"].to_numpy(),
            group["iv"].to_numpy(),
            t_years,
        )
        slices.append(SSVISlice(expiry=pd.Timestamp(expiry), t_years=t_years, theta=theta))
    if len(slices) < MIN_SLICES:
        msg = f"Need at least {MIN_SLICES} expiries with enough points for SSVI calibration"
        raise CalibrationError(msg)
    return slices


def _slice_lookup(
    slices: list[SSVISlice],
    t_years: float,
) -> tuple[float, float, float]:
    """Interpolate ATM total variance theta linearly in maturity."""
    t_nodes = np.array([item.t_years for item in slices], dtype=float)
    thetas = np.array([item.theta for item in slices], dtype=float)
    if t_years <= t_nodes[0]:
        return float(t_nodes[0]), float(thetas[0]), 0.0
    if t_years >= t_nodes[-1]:
        return float(t_nodes[-1]), float(thetas[-1]), 0.0
    idx = int(np.searchsorted(t_nodes, t_years, side="right"))
    t_lo, t_hi = float(t_nodes[idx - 1]), float(t_nodes[idx])
    theta_lo, theta_hi = float(thetas[idx - 1]), float(thetas[idx])
    weight = (t_years - t_lo) / (t_hi - t_lo)
    theta = (1.0 - weight) * theta_lo + weight * theta_hi
    return t_years, theta, weight


def _loss(
    x: np.ndarray,
    grid: pd.DataFrame,
    slices: list[SSVISlice],
    weights: np.ndarray,
) -> float:
    rho, eta, gamma = x
    rho = float(np.clip(rho, -0.999, 0.999))
    eta = float(max(eta, 1e-6))
    gamma = float(np.clip(gamma, 1e-4, 0.5))

    slice_by_expiry = {item.expiry: item for item in slices}
    residuals: list[float] = []
    butterfly_penalty = 0.0

    for expiry, group in grid.groupby("expiry", sort=False):
        slice_meta = slice_by_expiry.get(pd.Timestamp(expiry))
        if slice_meta is None:
            continue
        k = group["log_moneyness"].to_numpy(dtype=float)
        market_w = group["iv"].to_numpy(dtype=float) ** 2 * slice_meta.t_years
        model_w = ssvi_total_variance(k, slice_meta.theta, rho, eta, gamma)
        group_weights = weights[group.index.to_numpy()]
        residuals.extend(group_weights * (model_w - market_w) ** 2)
        butterfly_penalty += _butterfly_gap(k, slice_meta.theta, rho, eta, gamma)

    loss = float(np.sum(residuals))
    loss += PENALTY_WEIGHT * butterfly_penalty**2
    return loss


def calibrate_ssvi_surface(
    grid: pd.DataFrame,
    *,
    min_points: int = MIN_SLICE_POINTS,
) -> SSVIParameters:
    """Calibrate global SSVI parameters on a surface grid."""
    del min_points
    required = {"log_moneyness", "iv", "t_years", "expiry"}
    missing = required - set(grid.columns)
    if missing:
        msg = f"Missing required columns: {sorted(missing)}"
        raise ValueError(msg)

    slices = _prepare_slices(grid)
    weights = np.ones(len(grid), dtype=float)

    starts = [
        np.array([-0.4, 0.3, 0.4], dtype=float),
        np.array([-0.6, 0.5, 0.3], dtype=float),
        np.array([-0.2, 0.2, 0.5], dtype=float),
    ]

    best_result = None
    best_loss = np.inf
    for start in starts:
        result = minimize(
            _loss,
            start,
            args=(grid, slices, weights),
            method="L-BFGS-B",
            bounds=[(-0.999, 0.999), (1e-4, 2.0), (1e-4, 0.5)],
            options={"maxfun": 10000, "maxiter": 500},
        )
        if np.isfinite(result.fun) and result.fun < best_loss:
            best_loss = float(result.fun)
            best_result = result

    if best_result is None or not np.isfinite(best_loss):
        msg = "SSVI calibration failed for all starting points"
        raise CalibrationError(msg)

    rho, eta, gamma = best_result.x
    params = SSVIParameters(
        rho=float(rho),
        eta=float(max(eta, 1e-4)),
        gamma=float(np.clip(gamma, 1e-4, 0.5)),
        slices=tuple(slices),
    )
    if not is_valid_ssvi(params):
        msg = f"Calibrated SSVI parameters are invalid: {validation_errors(params)}"
        raise CalibrationError(msg)
    return params


def fit_metrics(
    log_moneyness: np.ndarray,
    iv_market: np.ndarray,
    t_years: float,
    theta: float,
    params: SSVIParameters,
) -> dict[str, float]:
    """Compute fit quality metrics for one SSVI slice."""
    k = np.asarray(log_moneyness, dtype=float)
    iv_m = np.asarray(iv_market, dtype=float)
    iv_model = ssvi_implied_vol(k, t_years, theta, params.rho, params.eta, params.gamma)
    w_market = iv_m**2 * t_years
    w_model = ssvi_total_variance(k, theta, params.rho, params.eta, params.gamma)
    errors_iv = iv_model - iv_m
    errors_w = w_model - w_market
    return {
        "rmse_iv": float(np.sqrt(np.mean(errors_iv**2))),
        "max_error_iv": float(np.max(np.abs(errors_iv))),
        "rmse_w": float(np.sqrt(np.mean(errors_w**2))),
    }


def fit_metrics_surface(
    grid: pd.DataFrame,
    params: SSVIParameters,
) -> pd.DataFrame:
    """Compute fit metrics for all SSVI slices."""
    rows: list[dict[str, object]] = []
    slice_by_expiry = {item.expiry: item for item in params.slices}
    for expiry, group in grid.groupby("expiry", sort=True):
        slice_meta = slice_by_expiry.get(pd.Timestamp(expiry))
        if slice_meta is None:
            continue
        metrics = fit_metrics(
            group["log_moneyness"].to_numpy(),
            group["iv"].to_numpy(),
            slice_meta.t_years,
            slice_meta.theta,
            params,
        )
        rows.append(
            {
                "expiry": pd.Timestamp(expiry),
                "t_years": slice_meta.t_years,
                "theta": slice_meta.theta,
                "rho": params.rho,
                "eta": params.eta,
                "gamma": params.gamma,
                **metrics,
            }
        )
    return pd.DataFrame(rows)
