"""Implied volatility inversion for Black-Scholes-Merton options."""

from __future__ import annotations

import numpy as np

from ivsurface.pricing.black_scholes import OptionType, call_price, put_price
from ivsurface.pricing.greeks import vega

SIGMA_MIN = 1e-6
SIGMA_MAX = 5.0
MAX_NEWTON_ITER = 50
NEWTON_TOL = 1e-8
VEGA_EPS = 1e-12
BISECTION_TOL = 1e-8
MAX_BISECTION_ITER = 100


class ImpliedVolError(ValueError):
    """Raised when implied volatility cannot be found for a market price."""


def _intrinsic_value(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: OptionType,
) -> float:
    if option_type == "call":
        if T == 0:
            return max(S - K, 0.0)
        return max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    if T == 0:
        return max(K - S, 0.0)
    return max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)


def _upper_bound(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: OptionType,
) -> float:
    if option_type == "call":
        return S * np.exp(-q * T)
    return K * np.exp(-r * T)


def _price_at_sigma(
    sigma: float,
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: OptionType,
) -> float:
    del market_price
    if option_type == "call":
        return float(call_price(S, K, T, r, sigma, q))
    return float(put_price(S, K, T, r, sigma, q))


def _bisection(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: OptionType,
    lo: float = SIGMA_MIN,
    hi: float = SIGMA_MAX,
) -> float:
    f_lo = _price_at_sigma(lo, market_price, S, K, T, r, q, option_type) - market_price
    f_hi = _price_at_sigma(hi, market_price, S, K, T, r, q, option_type) - market_price

    if f_lo * f_hi > 0:
        msg = (
            f"No implied volatility bracket found for price={market_price:.8f}, "
            f"S={S}, K={K}, T={T}, type={option_type}"
        )
        raise ImpliedVolError(msg)

    for _ in range(MAX_BISECTION_ITER):
        mid = 0.5 * (lo + hi)
        f_mid = _price_at_sigma(mid, market_price, S, K, T, r, q, option_type) - market_price
        if abs(f_mid) < BISECTION_TOL or (hi - lo) < BISECTION_TOL:
            return mid
        if f_lo * f_mid <= 0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid

    return 0.5 * (lo + hi)


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType,
    q: float = 0.0,
    *,
    sigma_init: float = 0.20,
) -> float:
    """Invert Black-Scholes-Merton price to implied volatility."""
    if T <= 0:
        msg = "Implied volatility requires T > 0"
        raise ValueError(msg)
    if S <= 0 or K <= 0:
        msg = "S and K must be strictly positive"
        raise ValueError(msg)

    intrinsic = _intrinsic_value(S, K, T, r, q, option_type)
    upper = _upper_bound(S, K, T, r, q, option_type)

    if market_price < intrinsic - 1e-12:
        msg = f"Market price {market_price:.8f} is below intrinsic value {intrinsic:.8f}"
        raise ImpliedVolError(msg)
    if market_price > upper + 1e-12:
        msg = f"Market price {market_price:.8f} exceeds upper bound {upper:.8f}"
        raise ImpliedVolError(msg)

    if abs(market_price - intrinsic) <= 1e-12:
        return SIGMA_MIN
    if abs(market_price - upper) <= 1e-12:
        return SIGMA_MAX

    sigma = float(np.clip(sigma_init, SIGMA_MIN, SIGMA_MAX))
    newton_failed = False

    for _ in range(MAX_NEWTON_ITER):
        model_price = _price_at_sigma(sigma, market_price, S, K, T, r, q, option_type)
        diff = model_price - market_price
        if abs(diff) < NEWTON_TOL:
            return sigma

        vol_vega = float(vega(S, K, T, r, sigma, q))
        if vol_vega < VEGA_EPS:
            newton_failed = True
            break

        sigma_next = sigma - diff / vol_vega
        if sigma_next <= SIGMA_MIN or sigma_next >= SIGMA_MAX:
            newton_failed = True
            break

        if abs(sigma_next - sigma) < NEWTON_TOL:
            return sigma_next
        sigma = sigma_next

    if not newton_failed:
        newton_failed = True

    return _bisection(market_price, S, K, T, r, q, option_type)


def implied_volatility_array(
    market_price: np.ndarray,
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    option_type: np.ndarray,
    q: np.ndarray | float = 0.0,
    *,
    sigma_init: float | np.ndarray = 0.20,
) -> np.ndarray:
    """Vectorized BSM implied volatility inversion; NaN where inversion fails."""
    mp, s_arr, k_arr, t_arr, r_arr, q_arr = np.broadcast_arrays(
        np.asarray(market_price, dtype=float),
        np.asarray(S, dtype=float),
        np.asarray(K, dtype=float),
        np.asarray(T, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(q, dtype=float)
        if not np.isscalar(q)
        else np.full(np.asarray(market_price, dtype=float).shape, float(q)),
    )
    types = np.asarray(option_type)
    is_call = types == "call"
    is_put = types == "put"
    flat_mp = mp.ravel()
    flat_s = s_arr.ravel()
    flat_k = k_arr.ravel()
    flat_t = t_arr.ravel()
    flat_r = r_arr.ravel()
    flat_q = q_arr.ravel()
    flat_call = np.broadcast_to(is_call, mp.shape).ravel()
    flat_put = np.broadcast_to(is_put, mp.shape).ravel()

    n = flat_mp.size
    iv = np.full(n, np.nan, dtype=float)

    ok = (flat_call | flat_put) & (flat_t > 0) & (flat_s > 0) & (flat_k > 0)
    intrinsic = np.where(
        flat_call,
        np.maximum(flat_s * np.exp(-flat_q * flat_t) - flat_k * np.exp(-flat_r * flat_t), 0.0),
        np.maximum(flat_k * np.exp(-flat_r * flat_t) - flat_s * np.exp(-flat_q * flat_t), 0.0),
    )
    upper = np.where(
        flat_call,
        flat_s * np.exp(-flat_q * flat_t),
        flat_k * np.exp(-flat_r * flat_t),
    )
    ok &= (flat_mp >= intrinsic - 1e-12) & (flat_mp <= upper + 1e-12)

    at_intrinsic = ok & (np.abs(flat_mp - intrinsic) <= 1e-12)
    at_upper = ok & (np.abs(flat_mp - upper) <= 1e-12)
    iv[at_intrinsic] = SIGMA_MIN
    iv[at_upper] = SIGMA_MAX

    work = ok & ~at_intrinsic & ~at_upper
    if not np.any(work):
        return iv.reshape(mp.shape)

    if np.isscalar(sigma_init):
        sigma = np.full(n, float(np.clip(sigma_init, SIGMA_MIN, SIGMA_MAX)))
    else:
        init_arr = np.broadcast_to(np.asarray(sigma_init, dtype=float), mp.shape).ravel()
        sigma = np.clip(init_arr, SIGMA_MIN, SIGMA_MAX)

    active = np.flatnonzero(work)
    for _ in range(MAX_NEWTON_ITER):
        if active.size == 0:
            break
        model = np.where(
            flat_call[active],
            call_price(
                flat_s[active],
                flat_k[active],
                flat_t[active],
                flat_r[active],
                sigma[active],
                flat_q[active],
            ),
            put_price(
                flat_s[active],
                flat_k[active],
                flat_t[active],
                flat_r[active],
                sigma[active],
                flat_q[active],
            ),
        )
        diff = model - flat_mp[active]
        done = np.abs(diff) < NEWTON_TOL
        iv[active[done]] = sigma[active[done]]
        diff = diff[~done]
        active = active[~done]
        if active.size == 0:
            break

        vol_vega = vega(
            flat_s[active],
            flat_k[active],
            flat_t[active],
            flat_r[active],
            sigma[active],
            flat_q[active],
        )
        low_vega = vol_vega < VEGA_EPS
        if np.all(low_vega):
            break
        active = active[~low_vega]
        diff = diff[~low_vega]
        vol_vega = vol_vega[~low_vega]

        sigma_next = sigma[active] - diff / vol_vega
        out_of_bounds = (sigma_next <= SIGMA_MIN) | (sigma_next >= SIGMA_MAX)
        if np.all(out_of_bounds):
            break
        stable = ~out_of_bounds & (np.abs(sigma_next - sigma[active]) < NEWTON_TOL)
        iv[active[stable]] = sigma_next[stable]
        update = ~out_of_bounds & ~stable
        sigma[active[update]] = sigma_next[update]
        active = active[update]

    for idx in np.flatnonzero(work):
        if np.isfinite(iv[idx]):
            continue
        opt: OptionType = "call" if flat_call[idx] else "put"
        try:
            iv[idx] = _bisection(
                float(flat_mp[idx]),
                float(flat_s[idx]),
                float(flat_k[idx]),
                float(flat_t[idx]),
                float(flat_r[idx]),
                float(flat_q[idx]),
                opt,
            )
        except ImpliedVolError:
            continue

    return iv.reshape(mp.shape)
