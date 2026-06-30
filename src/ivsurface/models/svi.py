"""Raw SVI implied volatility parametrization and calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

MIN_SLICE_POINTS = 5
PENALTY_WEIGHT = 1e4
BUTTERFLY_LIMIT = 3.99


class CalibrationError(RuntimeError):
    """Raised when SVI calibration fails."""


@dataclass(frozen=True)
class SVIParameters:
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    t_years: float
    expiry: pd.Timestamp | None = None


def raw_svi_total_variance(
    k: float | np.ndarray,
    params: SVIParameters | tuple[float, float, float, float, float],
) -> np.ndarray:
    """Compute total variance w(k) under raw SVI."""
    if isinstance(params, SVIParameters):
        a, b, rho, m, sigma = params.a, params.b, params.rho, params.m, params.sigma
    else:
        a, b, rho, m, sigma = params

    k_arr = np.asarray(k, dtype=float)
    diff = k_arr - m
    return a + b * (rho * diff + np.sqrt(diff**2 + sigma**2))


def raw_svi_implied_vol(
    k: float | np.ndarray,
    t_years: float,
    params: SVIParameters,
) -> np.ndarray:
    """Convert SVI total variance to implied volatility."""
    if t_years <= 0:
        msg = "t_years must be positive"
        raise ValueError(msg)
    w = raw_svi_total_variance(k, params)
    return np.sqrt(np.maximum(w, 0.0) / t_years)


def raw_svi_implied_vol_array(k: np.ndarray, params: SVIParameters) -> np.ndarray:
    """Vectorized implied volatility from SVI parameters."""
    return raw_svi_implied_vol(k, params.t_years, params)


def validation_errors(params: SVIParameters) -> list[str]:
    """Return human-readable SVI no-arbitrage validation errors."""
    errors: list[str] = []
    if params.b < 0:
        errors.append("b must be non-negative")
    if params.sigma <= 0:
        errors.append("sigma must be strictly positive")
    if abs(params.rho) >= 1:
        errors.append("rho must satisfy |rho| < 1")
    if params.b * (1 + abs(params.rho)) >= 4:
        errors.append("butterfly constraint violated: b*(1+|rho|) must be < 4")
    min_w = params.a + params.b * params.sigma * np.sqrt(max(0.0, 1 - params.rho**2))
    if min_w < -1e-10:
        errors.append("non-negativity constraint violated for total variance")
    return errors


def is_valid_svi(params: SVIParameters) -> bool:
    """Return True if SVI parameters satisfy no-arbitrage checks."""
    return not validation_errors(params)


def _minimum_a(b: float, rho: float, sigma: float) -> float:
    """Lower bound on ``a`` so that total variance stays non-negative."""
    b_eff = max(b, 1e-8)
    sigma_eff = max(sigma, 1e-4)
    rho_eff = float(np.clip(rho, -0.999, 0.999))
    return -b_eff * sigma_eff * np.sqrt(max(0.0, 1.0 - rho_eff**2))


def _initial_guess(log_moneyness: np.ndarray, iv: np.ndarray, t_years: float) -> np.ndarray:
    atm_idx = int(np.argmin(np.abs(log_moneyness)))
    w_atm = float(iv[atm_idx] ** 2 * t_years)
    rho = -0.4
    sigma = 0.1
    b = 0.1
    a = max(w_atm - b * sigma, _minimum_a(b, rho, sigma) + 1e-8)
    m = float(log_moneyness[atm_idx])
    return np.array([a, b, rho, m, sigma], dtype=float)


def _params_from_x(
    x: np.ndarray,
    t_years: float,
    expiry: pd.Timestamp | None = None,
) -> SVIParameters:
    """Project optimizer output onto the SVI no-arbitrage region."""
    a, b, rho, m, sigma = x
    rho = float(np.clip(rho, -0.999, 0.999))
    b = float(max(b, 1e-8))
    b = min(b, BUTTERFLY_LIMIT / (1.0 + abs(rho)) * 0.999)
    sigma = float(max(sigma, 1e-4))
    a = float(max(a, _minimum_a(b, rho, sigma) + 1e-10))
    return SVIParameters(
        a=a,
        b=b,
        rho=rho,
        m=float(m),
        sigma=sigma,
        t_years=float(t_years),
        expiry=expiry,
    )


def _calibration_starts(x0: np.ndarray) -> list[np.ndarray]:
    """Return multiple starting points for slice calibration."""
    return [
        x0,
        x0 * np.array([1.0, 1.0, 1.0, 1.0, 1.2]),
        x0 + np.array([0.02, 0.0, 0.0, 0.0, 0.0]),
        np.array([x0[0], 0.15, -0.55, x0[3], 0.15]),
        np.array([x0[0], 0.08, -0.25, x0[3], 0.08]),
    ]


def _slice_bounds(x0: np.ndarray) -> list[tuple[float | None, float | None]]:
    """Return L-BFGS-B bounds for one SVI slice."""
    min_a = _minimum_a(float(x0[1]), float(x0[2]), float(x0[4])) + 1e-10
    return [
        (min_a, None),
        (1e-8, None),
        (-0.999, 0.999),
        (None, None),
        (1e-4, 2.0),
    ]


def _loss(
    x: np.ndarray,
    log_moneyness: np.ndarray,
    market_w: np.ndarray,
    weights: np.ndarray,
) -> float:
    a, b, rho, m, sigma = x
    params = (a, b, rho, m, max(sigma, 1e-8))
    model_w = raw_svi_total_variance(log_moneyness, params)
    residual = weights * (model_w - market_w) ** 2
    loss = float(np.sum(residual))

    butterfly_excess = max(0.0, b * (1 + abs(rho)) - BUTTERFLY_LIMIT)
    min_w = a + b * max(sigma, 1e-8) * np.sqrt(max(0.0, 1 - rho**2))
    negativity = max(0.0, -min_w)
    loss += PENALTY_WEIGHT * (butterfly_excess**2 + negativity**2)
    return loss


def calibrate_svi_slice(
    log_moneyness: np.ndarray,
    iv: np.ndarray,
    t_years: float,
    *,
    weights: np.ndarray | None = None,
    expiry: pd.Timestamp | None = None,
) -> SVIParameters:
    """Calibrate raw SVI parameters for a single maturity slice."""
    k = np.asarray(log_moneyness, dtype=float)
    iv_arr = np.asarray(iv, dtype=float)
    if len(k) < MIN_SLICE_POINTS:
        msg = f"At least {MIN_SLICE_POINTS} points are required for SVI calibration"
        raise CalibrationError(msg)
    if t_years <= 0:
        msg = "t_years must be positive"
        raise CalibrationError(msg)

    market_w = iv_arr**2 * t_years
    w = np.ones_like(k) if weights is None else np.asarray(weights, dtype=float)
    x0 = _initial_guess(k, iv_arr, t_years)
    bounds = _slice_bounds(x0)

    best_params: SVIParameters | None = None
    best_loss = np.inf
    for start in _calibration_starts(x0):
        result = minimize(
            _loss,
            start,
            args=(k, market_w, w),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxfun": 10000, "maxiter": 500},
        )
        if not np.isfinite(result.fun):
            continue
        params = _params_from_x(result.x, t_years, expiry=expiry)
        if not is_valid_svi(params):
            continue
        if float(result.fun) < best_loss:
            best_loss = float(result.fun)
            best_params = params

    if best_params is None:
        msg = "SVI calibration failed for all starting points"
        raise CalibrationError(msg)
    return best_params


def calibrate_svi_surface(
    grid: pd.DataFrame,
    *,
    min_points: int = MIN_SLICE_POINTS,
) -> dict[pd.Timestamp, SVIParameters]:
    """Calibrate SVI independently for each expiry in a surface grid."""
    required = {"log_moneyness", "iv", "t_years", "expiry"}
    missing = required - set(grid.columns)
    if missing:
        msg = f"Missing required columns: {sorted(missing)}"
        raise ValueError(msg)

    calibrations: dict[pd.Timestamp, SVIParameters] = {}
    for expiry, group in grid.groupby("expiry", sort=True):
        if len(group) < min_points:
            continue
        t_years = float(group["t_years"].iloc[0])
        params = calibrate_svi_slice(
            group["log_moneyness"].to_numpy(),
            group["iv"].to_numpy(),
            t_years,
            expiry=pd.Timestamp(expiry),
        )
        calibrations[pd.Timestamp(expiry)] = params
    if not calibrations:
        msg = "No expiry had enough points for SVI calibration"
        raise CalibrationError(msg)
    return calibrations


def svi_slice_predictions(log_moneyness: np.ndarray, params: SVIParameters) -> np.ndarray:
    """Return model implied volatilities for a log-moneyness array."""
    return raw_svi_implied_vol_array(np.asarray(log_moneyness, dtype=float), params)


def fit_metrics(
    log_moneyness: np.ndarray,
    iv_market: np.ndarray,
    params: SVIParameters,
) -> dict[str, float]:
    """Compute fit quality metrics for one SVI slice."""
    k = np.asarray(log_moneyness, dtype=float)
    iv_m = np.asarray(iv_market, dtype=float)
    iv_model = svi_slice_predictions(k, params)
    w_market = iv_m**2 * params.t_years
    w_model = raw_svi_total_variance(k, params)
    errors_iv = iv_model - iv_m
    errors_w = w_model - w_market
    return {
        "rmse_iv": float(np.sqrt(np.mean(errors_iv**2))),
        "max_error_iv": float(np.max(np.abs(errors_iv))),
        "rmse_w": float(np.sqrt(np.mean(errors_w**2))),
    }


def fit_metrics_surface(
    grid: pd.DataFrame,
    calibrations: dict[pd.Timestamp, SVIParameters],
) -> pd.DataFrame:
    """Compute fit metrics and SVI parameters for all calibrated expiries."""
    rows: list[dict[str, object]] = []
    for expiry, params in sorted(calibrations.items(), key=lambda item: item[0]):
        group = grid[grid["expiry"] == expiry]
        metrics = fit_metrics(
            group["log_moneyness"].to_numpy(),
            group["iv"].to_numpy(),
            params,
        )
        rows.append(
            {
                "expiry": expiry,
                "t_years": params.t_years,
                "a": params.a,
                "b": params.b,
                "rho": params.rho,
                "m": params.m,
                "sigma": params.sigma,
                **metrics,
            }
        )
    return pd.DataFrame(rows)
