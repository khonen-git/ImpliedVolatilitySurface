"""Heston stochastic volatility model with Carr-Madan FFT pricing."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import minimize

from ivsurface.models.svi import CalibrationError, SVIParameters, raw_svi_implied_vol
from ivsurface.pricing.black_scholes import OptionType
from ivsurface.pricing.implied_vol import ImpliedVolError, implied_volatility

PENALTY_WEIGHT = 1e4
DEFAULT_FFT_N = 4096
DEFAULT_FFT_ALPHA = 1.5
DEFAULT_FFT_ETA = 0.25
DEFAULT_MIN_T_YEARS = 7 / 365
DEFAULT_QUAD_UMAX = 250.0
DEFAULT_QUAD_N = 10000
MIN_RELIABLE_IV_PRICE = 1e-4


@dataclass
class _FftGridCache:
    """Reuse Carr-Madan FFT grids across repeated calibration loss evaluations."""

    _store: dict[tuple[float, ...], tuple[np.ndarray, np.ndarray]]

    def __init__(self) -> None:
        self._store = {}

    def grid(
        self,
        S: float,
        T: float,
        r: float,
        q: float,
        params: HestonParameters,
        *,
        N: int = DEFAULT_FFT_N,
        alpha: float = DEFAULT_FFT_ALPHA,
        eta: float = DEFAULT_FFT_ETA,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (
            S,
            T,
            r,
            q,
            params.v0,
            params.kappa,
            params.theta,
            params.sigma_v,
            params.rho,
            float(N),
            alpha,
            eta,
        )
        cached = self._store.get(key)
        if cached is None:
            cached = _carr_madan_fft_grid(S, T, r, q, params, N=N, alpha=alpha, eta=eta)
            self._store[key] = cached
        return cached


@dataclass(frozen=True)
class HestonParameters:
    v0: float
    kappa: float
    theta: float
    sigma_v: float
    rho: float


def validation_errors(params: HestonParameters) -> list[str]:
    """Return human-readable Heston parameter validation errors."""
    errors: list[str] = []
    if params.v0 <= 0:
        errors.append("v0 must be strictly positive")
    if params.theta <= 0:
        errors.append("theta must be strictly positive")
    if params.kappa <= 0:
        errors.append("kappa must be strictly positive")
    if params.sigma_v <= 0:
        errors.append("sigma_v must be strictly positive")
    if abs(params.rho) >= 1:
        errors.append("rho must satisfy |rho| < 1")
    if 2 * params.kappa * params.theta <= params.sigma_v**2:
        errors.append("Feller condition violated: 2*kappa*theta must exceed sigma_v^2")
    return errors


def is_valid_heston(params: HestonParameters) -> bool:
    """Return True if Heston parameters satisfy standard constraints."""
    return not validation_errors(params)


def heston_characteristic_function(
    u: float | np.ndarray,
    T: float,
    params: HestonParameters,
    r: float,
    q: float,
    S: float,
) -> np.ndarray:
    """Characteristic function of log(S_T) under the Heston model (Gatheral)."""
    if T <= 0:
        msg = "T must be positive"
        raise ValueError(msg)

    u_arr = np.asarray(u, dtype=complex)
    iu = 1j * u_arr
    sigma_v = params.sigma_v
    kappa = params.kappa
    theta = params.theta
    rho = params.rho
    v0 = params.v0

    x = rho * sigma_v * iu - kappa
    d = np.sqrt(x**2 + sigma_v**2 * (iu + u_arr**2))
    g = (kappa - rho * sigma_v * iu - d) / (kappa - rho * sigma_v * iu + d)
    exp_dt = np.exp(-d * T)

    a_coef = kappa * theta
    c_term = iu * (np.log(S) + (r - q) * T)
    common = (kappa - rho * sigma_v * iu - d) * T - 2 * np.log((1 - g * exp_dt) / (1 - g))
    c_term += (a_coef / sigma_v**2) * common
    d_term = (
        (kappa - rho * sigma_v * iu - d) / sigma_v**2 * (1 - exp_dt) / (1 - g * exp_dt) * v0
    )
    return np.exp(c_term + d_term)


def _carr_madan_fft_grid(
    S: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    *,
    N: int = DEFAULT_FFT_N,
    alpha: float = DEFAULT_FFT_ALPHA,
    eta: float = DEFAULT_FFT_ETA,
) -> tuple[np.ndarray, np.ndarray]:
    """Return log-strike grid and undiscounted call prices from Carr-Madan FFT."""
    if T <= 0:
        msg = "T must be positive for FFT pricing"
        raise ValueError(msg)

    n = np.arange(N, dtype=float)
    u = eta * n

    cf = heston_characteristic_function(u - (alpha + 1) * 1j, T, params, r, q, S)
    numer = np.exp(-r * T) * cf
    denom = alpha**2 + alpha - u**2 + 1j * (2 * alpha + 1) * u
    psi = numer / denom

    simpson = (3 + (-1) ** n) / 3.0
    simpson[0] = 1.0 / 3.0

    b = np.pi / eta
    fft_input = simpson * psi * np.exp(1j * b * u) * eta
    fft_vals = np.real(np.fft.fft(fft_input))

    lam = 2 * np.pi / (N * eta)
    log_strikes = -b + lam * n
    call_prices = np.exp(-alpha * log_strikes) / np.pi * fft_vals
    return log_strikes, np.maximum(call_prices, 0.0)


def carr_madan_call_single(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    *,
    alpha: float = DEFAULT_FFT_ALPHA,
    umax: float = DEFAULT_QUAD_UMAX,
    n: int = DEFAULT_QUAD_N,
) -> float:
    """Price one European call via direct Carr-Madan integration (robust on OTM wings)."""
    if T <= 0:
        msg = "T must be positive"
        raise ValueError(msg)

    log_k = np.log(K)
    u = np.linspace(1e-6, umax, n)
    du = u[1] - u[0]
    cf = heston_characteristic_function(u - (alpha + 1) * 1j, T, params, r, q, S)
    numer = np.exp(-r * T) * cf
    denom = alpha**2 + alpha - u**2 + 1j * (2 * alpha + 1) * u
    psi = numer / denom
    integrand = np.real(np.exp(-1j * u * log_k) * psi)
    integral = du * (integrand[0] / 2 + integrand[1:-1].sum() + integrand[-1] / 2)
    return max(float(np.exp(-alpha * log_k) / np.pi * integral), 0.0)


def _european_call_intrinsic(S: float, K: float, T: float, r: float, q: float) -> float:
    return max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)


def _european_put_intrinsic(S: float, K: float, T: float, r: float, q: float) -> float:
    return max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)


def _heston_call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
) -> float:
    """Price a call using FFT, quadrature, and the intrinsic lower bound."""
    intrinsic = _european_call_intrinsic(S, K, T, r, q)
    fft_price = _carr_madan_call_price_fft(S, K, T, r, q, params)
    quad_price = carr_madan_call_single(S, K, T, r, q, params)
    return max(fft_price, quad_price, intrinsic)


def _heston_put_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
) -> float:
    """Price a put via put-call parity with non-negative projection."""
    call = _heston_call_price(S, K, T, r, q, params)
    parity = call - S * np.exp(-q * T) + K * np.exp(-r * T)
    return max(parity, _european_put_intrinsic(S, K, T, r, q))


def _carr_madan_call_price_fft(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    *,
    N: int = DEFAULT_FFT_N,
    alpha: float = DEFAULT_FFT_ALPHA,
    eta: float = DEFAULT_FFT_ETA,
) -> float:
    """Price one call via FFT grid interpolation."""
    log_strikes, calls = _carr_madan_fft_grid(
        S, T, r, q, params, N=N, alpha=alpha, eta=eta
    )
    positive = calls > 0
    if positive.sum() >= 2:
        valid_log_k = log_strikes[positive]
        valid_calls = calls[positive]
        interpolator = interp1d(
            valid_log_k,
            valid_calls,
            kind="linear",
            bounds_error=False,
            fill_value=(valid_calls[0], valid_calls[-1]),
        )
        return max(float(interpolator(np.log(K))), 0.0)
    return 0.0


def carr_madan_call_price(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    q: float | np.ndarray,
    params: HestonParameters,
    *,
    N: int = DEFAULT_FFT_N,
    alpha: float = DEFAULT_FFT_ALPHA,
    eta: float = DEFAULT_FFT_ETA,
) -> np.ndarray:
    """Price European calls via Carr-Madan FFT with linear interpolation on strikes."""
    S_arr = np.atleast_1d(np.asarray(S, dtype=float))
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    T_arr = np.atleast_1d(np.asarray(T, dtype=float))
    r_arr = np.atleast_1d(np.asarray(r, dtype=float))
    q_arr = np.atleast_1d(np.asarray(q, dtype=float))

    S_b, K_b, T_b, r_b, q_b = np.broadcast_arrays(S_arr, K_arr, T_arr, r_arr, q_arr)
    flat = np.column_stack(
        [S_b.ravel(), K_b.ravel(), T_b.ravel(), r_b.ravel(), q_b.ravel()]
    )

    prices = np.empty(flat.shape[0], dtype=float)
    for idx, (s_val, k_val, t_val, r_val, q_val) in enumerate(flat):
        prices[idx] = _heston_call_price(
            float(s_val),
            float(k_val),
            float(t_val),
            float(r_val),
            float(q_val),
            params,
        )

    result = prices.reshape(S_b.shape)
    if np.isscalar(S) and np.isscalar(K) and np.isscalar(T):
        return np.array(float(result.flat[0]))
    return result


def heston_put_price(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    q: float | np.ndarray,
    params: HestonParameters,
    **kwargs: object,
) -> np.ndarray:
    """Price European puts via put-call parity."""
    calls = carr_madan_call_price(S, K, T, r, q, params, **kwargs)  # type: ignore[arg-type]
    S_arr, K_arr, T_arr, r_arr, q_arr = np.broadcast_arrays(
        np.asarray(S, dtype=float),
        np.asarray(K, dtype=float),
        np.asarray(T, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(q, dtype=float),
    )
    return calls - S_arr * np.exp(-q_arr * T_arr) + K_arr * np.exp(-r_arr * T_arr)


def heston_option_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    option_type: OptionType,
    **kwargs: object,
) -> float:
    """Price a European call or put under Heston."""
    del kwargs
    if option_type == "call":
        return _heston_call_price(S, K, T, r, q, params)
    return _heston_put_price(S, K, T, r, q, params)


def _otm_option_type(strike: float, forward: float) -> OptionType:
    return "call" if strike >= forward else "put"


def heston_implied_vol_slice(
    log_moneyness: np.ndarray,
    t_years: float,
    forward: float,
    r: float,
    q: float,
    params: HestonParameters,
    S: float,
) -> np.ndarray:
    """Return Heston implied volatilities using OTM options (puts for k<0, calls for k>0)."""
    k_arr = np.asarray(log_moneyness, dtype=float)
    strikes = forward * np.exp(k_arr)
    ivs = np.empty_like(k_arr)
    for idx, strike in enumerate(strikes):
        option_type = _otm_option_type(float(strike), forward)
        try:
            price = heston_option_price(S, float(strike), t_years, r, q, params, option_type)
            if price < MIN_RELIABLE_IV_PRICE:
                ivs[idx] = np.nan
                continue
            ivs[idx] = implied_volatility(
                price, S, float(strike), t_years, r, option_type, q
            )
        except (ImpliedVolError, ValueError):
            ivs[idx] = np.nan
    return ivs


def _prepare_calibration_data(
    grid: pd.DataFrame,
    df: pd.DataFrame,
    *,
    max_expiries: int,
    max_quotes: int | None = 120,
    min_t_years: float = DEFAULT_MIN_T_YEARS,
) -> pd.DataFrame:
    required_grid = {"expiry", "strike", "option_type", "t_years", "log_moneyness", "iv"}
    required_df = {
        "expiry",
        "strike",
        "option_type",
        "underlying_price",
        "risk_free_rate",
        "dividend_yield",
        "mid_price",
    }
    missing = required_grid - set(grid.columns)
    if missing:
        msg = f"Missing grid columns: {sorted(missing)}"
        raise ValueError(msg)
    missing = required_df - set(df.columns)
    if missing:
        msg = f"Missing df columns: {sorted(missing)}"
        raise ValueError(msg)

    expiry_meta = (
        grid.groupby("expiry")
        .agg(n=("iv", "count"), t_years=("t_years", "first"))
        .sort_values("t_years", ascending=False)
    )
    eligible = expiry_meta[expiry_meta["t_years"] >= min_t_years]
    if len(eligible) < 2:
        msg = (
            f"Need at least 2 expiries with T >= {min_t_years:.4f} years for Heston calibration. "
            "Use prepare_options_chain(..., max_expiries=12) to fetch longer maturities."
        )
        raise CalibrationError(msg)
    selected = eligible.head(max_expiries).index
    subset = grid[grid["expiry"].isin(selected)].copy()

    merge_cols = ["expiry", "strike", "option_type"]
    extra_cols = ["underlying_price", "risk_free_rate", "dividend_yield", "mid_price"]
    if "spread_pct" in df.columns:
        extra_cols.append("spread_pct")

    merged = subset.merge(df[merge_cols + extra_cols], on=merge_cols, how="inner")
    merged = merged[np.isfinite(merged["mid_price"]) & (merged["mid_price"] > 0)]
    if merged.empty:
        msg = "No overlapping quotes between grid and clean chain for calibration"
        raise CalibrationError(msg)

    if max_quotes is not None and len(merged) > max_quotes:
        per_expiry = max(max_quotes // max(len(selected), 1), 8)
        parts = []
        for _, group in merged.groupby("expiry"):
            n_sample = min(len(group), per_expiry)
            parts.append(
                group.sort_values("log_moneyness")
                .iloc[np.linspace(0, len(group) - 1, n_sample, dtype=int)]
            )
        merged = pd.concat(parts, ignore_index=True)
    return merged.reset_index(drop=True)


def _quote_weights(cal_df: pd.DataFrame) -> np.ndarray:
    """Build normalized quote weights; fall back when spread_pct is missing."""
    if "spread_pct" not in cal_df.columns:
        return np.ones(len(cal_df), dtype=float)

    spread = cal_df["spread_pct"].to_numpy(dtype=float)
    fallback = float(np.nanmedian(spread)) if np.any(np.isfinite(spread)) else 0.05
    spread = np.where(np.isfinite(spread) & (spread > 1e-4), spread, fallback)
    spread = np.clip(spread, 1e-4, None)
    weights = 1.0 / spread
    atm_boost = np.exp(-4.0 * np.abs(cal_df["log_moneyness"].to_numpy(dtype=float)))
    weights *= atm_boost
    return weights / np.mean(weights)


def _interpolated_call_prices(
    S: float,
    T: float,
    r: float,
    q: float,
    strikes: np.ndarray,
    params: HestonParameters,
    *,
    fft_cache: _FftGridCache | None = None,
) -> np.ndarray:
    """Price calls for many strikes with one FFT and selective quadrature fallback."""
    if fft_cache is None:
        log_strikes, calls = _carr_madan_fft_grid(S, T, r, q, params)
    else:
        log_strikes, calls = fft_cache.grid(S, T, r, q, params)
    positive = calls > 0
    if positive.sum() >= 2:
        valid_log_k = log_strikes[positive]
        valid_calls = calls[positive]
        interpolator = interp1d(
            valid_log_k,
            valid_calls,
            kind="linear",
            bounds_error=False,
            fill_value=(valid_calls[0], valid_calls[-1]),
        )
        fft_prices = interpolator(np.log(strikes))
    else:
        fft_prices = np.zeros_like(strikes, dtype=float)

    prices = np.empty_like(strikes, dtype=float)
    for idx, strike in enumerate(strikes):
        intrinsic = _european_call_intrinsic(S, float(strike), T, r, q)
        fft_price = float(fft_prices[idx])
        if fft_price >= max(intrinsic, MIN_RELIABLE_IV_PRICE):
            prices[idx] = max(fft_price, intrinsic)
        else:
            quad_price = carr_madan_call_single(S, float(strike), T, r, q, params)
            prices[idx] = max(fft_price, quad_price, intrinsic)
    return prices


def _interpolated_option_prices(
    S: float,
    T: float,
    r: float,
    q: float,
    strikes: np.ndarray,
    option_types: np.ndarray,
    params: HestonParameters,
    *,
    fft_cache: _FftGridCache | None = None,
) -> np.ndarray:
    """Price calls and puts for a slice sharing one FFT grid."""
    calls = _interpolated_call_prices(S, T, r, q, strikes, params, fft_cache=fft_cache)
    puts = calls - S * np.exp(-q * T) + strikes * np.exp(-r * T)
    return np.where(option_types == "call", calls, puts)


def _initial_guess(cal_df: pd.DataFrame) -> np.ndarray:
    atm_idx = int(np.argmin(np.abs(cal_df["log_moneyness"].to_numpy())))
    iv_atm = float(cal_df["iv"].iloc[atm_idx])
    var = max(iv_atm**2, 1e-4)
    return np.array([var, 2.0, var, 0.3, -0.7], dtype=float)


def _initial_guess_from_svi(
    cal_df: pd.DataFrame,
    svi_calibrations: dict[pd.Timestamp, SVIParameters],
) -> np.ndarray | None:
    """Build a Heston starting point from raw SVI ATM vol and skew."""
    matched: list[SVIParameters] = []
    for expiry in cal_df["expiry"].unique():
        key = pd.Timestamp(expiry)
        params = svi_calibrations.get(key)
        if params is not None:
            matched.append(params)
    if not matched:
        return None

    atm_ivs = [float(raw_svi_implied_vol(0.0, item.t_years, item)) for item in matched]
    iv_atm = float(np.median(atm_ivs))
    rho = float(np.median([item.rho for item in matched]))
    var = max(iv_atm**2, 1e-4)

    median_t = float(cal_df["t_years"].median())
    ref = matched[int(np.argmin([abs(item.t_years - median_t) for item in matched]))]
    dk = 0.01
    iv_up = float(raw_svi_implied_vol(dk, ref.t_years, ref))
    iv_dn = float(raw_svi_implied_vol(-dk, ref.t_years, ref))
    skew = (iv_up - iv_dn) / (2 * dk)
    sigma_v = float(np.clip(abs(skew) * 2.0, 0.1, 0.8))
    return np.array([var, 2.0, var, sigma_v, rho], dtype=float)


def _params_from_x(x: np.ndarray) -> HestonParameters:
    v0, kappa, theta, sigma_v, rho = x
    return _enforce_feller(
        HestonParameters(
            v0=float(max(v0, 1e-6)),
            kappa=float(max(kappa, 1e-6)),
            theta=float(max(theta, 1e-6)),
            sigma_v=float(max(sigma_v, 1e-6)),
            rho=float(np.clip(rho, -0.999, 0.999)),
        )
    )


def _enforce_feller(params: HestonParameters, *, margin: float = 0.999) -> HestonParameters:
    """Project sigma_v onto the Feller region if needed."""
    max_sigma = np.sqrt(max(2 * params.kappa * params.theta * margin, 1e-8))
    if params.sigma_v <= max_sigma:
        return params
    return HestonParameters(
        v0=params.v0,
        kappa=params.kappa,
        theta=params.theta,
        sigma_v=float(max_sigma),
        rho=params.rho,
    )


def _calibration_loss(
    x: np.ndarray,
    *,
    cal_df: pd.DataFrame,
    weights: np.ndarray,
    fft_cache: _FftGridCache | None = None,
) -> float:
    params = _params_from_x(x)
    residuals: list[float] = []

    group_cols = ["underlying_price", "t_years", "risk_free_rate", "dividend_yield"]
    for _, group in cal_df.groupby(group_cols, sort=False):
        S = float(group["underlying_price"].iloc[0])
        T = float(group["t_years"].iloc[0])
        r = float(group["risk_free_rate"].iloc[0])
        q = float(group["dividend_yield"].iloc[0])
        strikes = group["strike"].to_numpy(dtype=float)
        option_types = group["option_type"].to_numpy()
        group_weights = weights[group.index.to_numpy()]
        model_prices = _interpolated_option_prices(
            S, T, r, q, strikes, option_types, params, fft_cache=fft_cache
        )
        market_prices = group["mid_price"].to_numpy(dtype=float)
        residuals.extend(group_weights * (model_prices - market_prices) ** 2)

    loss = float(np.sum(residuals))
    if not np.isfinite(loss):
        return PENALTY_WEIGHT

    feller_gap = max(0.0, params.sigma_v**2 - 2 * params.kappa * params.theta)
    loss += 1e6 * feller_gap**2
    return loss


def calibrate_heston(
    grid: pd.DataFrame,
    df: pd.DataFrame,
    *,
    max_expiries: int = 4,
    max_quotes: int | None = 120,
    min_t_years: float = DEFAULT_MIN_T_YEARS,
    weights: np.ndarray | None = None,
    svi_calibrations: dict[pd.Timestamp, SVIParameters] | None = None,
    use_svi_initial_guess: bool = False,
) -> HestonParameters:
    """Calibrate Heston parameters globally across selected expiries."""
    cal_df = _prepare_calibration_data(
        grid,
        df,
        max_expiries=max_expiries,
        max_quotes=max_quotes,
        min_t_years=min_t_years,
    )
    if weights is None:
        w = _quote_weights(cal_df)
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(cal_df):
            msg = "weights length must match calibration quotes"
            raise ValueError(msg)

    x0 = _initial_guess(cal_df)
    starts = [
        x0,
        x0 * np.array([1.0, 1.0, 1.0, 1.2, 1.0]),
        x0 * np.array([1.2, 0.8, 1.2, 0.8, 1.0]),
        np.array([x0[0], 3.0, x0[2], 0.5, -0.5]),
        np.array([x0[0], 1.5, x0[2], 0.4, -0.8]),
    ]
    if use_svi_initial_guess and svi_calibrations:
        svi_start = _initial_guess_from_svi(cal_df, svi_calibrations)
        if svi_start is not None:
            starts.insert(0, svi_start)

    bounds = [
        (1e-4, 0.25),
        (0.5, 5.0),
        (1e-4, 0.25),
        (0.05, 1.0),
        (-0.95, 0.5),
    ]

    fft_cache = _FftGridCache()
    loss_fn = partial(_calibration_loss, cal_df=cal_df, weights=w, fft_cache=fft_cache)
    unit_loss_fn = partial(
        _calibration_loss,
        cal_df=cal_df,
        weights=np.ones(len(cal_df), dtype=float),
        fft_cache=fft_cache,
    )
    best_result = None
    best_loss = np.inf
    for start in starts:
        result = minimize(
            loss_fn,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxfun": 15000, "maxiter": 500},
        )
        if np.isfinite(result.fun) and result.fun < best_loss:
            best_loss = float(result.fun)
            best_result = result

    if best_result is None or not np.isfinite(best_loss):
        for start in starts[:3]:
            result = minimize(
                unit_loss_fn,
                start,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxfun": 15000, "maxiter": 500},
            )
            if np.isfinite(result.fun) and result.fun < best_loss:
                best_loss = float(result.fun)
                best_result = result

    if best_result is None or not np.isfinite(best_loss):
        msg = "Heston calibration failed for all starting points"
        raise CalibrationError(msg)

    params = _params_from_x(best_result.x)
    if not is_valid_heston(params):
        msg = f"Calibrated Heston parameters are invalid: {validation_errors(params)}"
        raise CalibrationError(msg)
    return params


def fit_metrics_heston(
    grid: pd.DataFrame,
    df: pd.DataFrame,
    params: HestonParameters,
    *,
    max_expiries: int | None = None,
    min_t_years: float = DEFAULT_MIN_T_YEARS,
) -> pd.DataFrame:
    """Compute Heston IV fit metrics by expiry."""
    cal_df = grid.merge(
        df[
            [
                "expiry",
                "strike",
                "option_type",
                "underlying_price",
                "risk_free_rate",
                "dividend_yield",
                "forward",
            ]
        ],
        on=["expiry", "strike", "option_type"],
        how="inner",
    )
    if max_expiries is not None:
        expiry_meta = (
            cal_df.groupby("expiry")
            .agg(t_years=("t_years", "first"))
            .sort_values("t_years", ascending=False)
        )
        eligible = expiry_meta[expiry_meta["t_years"] >= min_t_years]
        if len(eligible) < 2:
            eligible = expiry_meta
        selected = eligible.head(max_expiries).index
        cal_df = cal_df[cal_df["expiry"].isin(selected)]

    rows: list[dict[str, object]] = []
    for expiry, group in cal_df.groupby("expiry", sort=True):
        t_years = float(group["t_years"].iloc[0])
        forward = float(group["forward"].iloc[0])
        S = float(group["underlying_price"].iloc[0])
        r = float(group["risk_free_rate"].iloc[0])
        q = float(group["dividend_yield"].iloc[0])
        k = group["log_moneyness"].to_numpy(dtype=float)
        iv_market = group["iv"].to_numpy(dtype=float)
        iv_model = heston_implied_vol_slice(k, t_years, forward, r, q, params, S)
        valid = np.isfinite(iv_model)
        if not np.any(valid):
            continue
        errors = iv_model[valid] - iv_market[valid]
        rows.append(
            {
                "expiry": pd.Timestamp(expiry),
                "t_years": t_years,
                "rmse_iv": float(np.sqrt(np.mean(errors**2))),
                "max_error_iv": float(np.max(np.abs(errors))),
                "n_points": int(valid.sum()),
            }
        )
    return pd.DataFrame(rows)
