"""Analytical Greeks for Black-Scholes-Merton European options."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ivsurface.pricing.black_scholes import OptionType, d1_d2


def delta(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    option_type: OptionType,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return option delta."""
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    discount_q = np.exp(-np.asarray(q, dtype=float) * np.asarray(T, dtype=float))
    if option_type == "call":
        return discount_q * norm.cdf(d1)
    return discount_q * (norm.cdf(d1) - 1.0)


def gamma(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return option gamma (same for calls and puts)."""
    S_arr = np.asarray(S, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    d1, _ = d1_d2(S_arr, K, T_arr, r, sigma_arr, q_arr)
    discount_q = np.exp(-q_arr * T_arr)
    return discount_q * norm.pdf(d1) / (S_arr * sigma_arr * np.sqrt(T_arr))


def vega(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return option vega with respect to sigma in decimal units."""
    S_arr = np.asarray(S, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    d1, _ = d1_d2(S_arr, K, T_arr, r, sigma, q_arr)
    discount_q = np.exp(-q_arr * T_arr)
    return S_arr * discount_q * norm.pdf(d1) * np.sqrt(T_arr)


def theta(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    option_type: OptionType,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return option theta (derivative with respect to time in years)."""
    S_arr = np.asarray(S, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    r_arr = np.asarray(r, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    q_arr = np.asarray(q, dtype=float)

    d1, d2 = d1_d2(S_arr, K_arr, T_arr, r_arr, sigma_arr, q_arr)
    discount_q = np.exp(-q_arr * T_arr)
    discount_r = np.exp(-r_arr * T_arr)
    sqrt_t = np.sqrt(T_arr)

    common = -(S_arr * discount_q * norm.pdf(d1) * sigma_arr) / (2.0 * sqrt_t)
    if option_type == "call":
        return (
            common
            + q_arr * S_arr * discount_q * norm.cdf(d1)
            - r_arr * K_arr * discount_r * norm.cdf(d2)
        )
    return (
        common
        - q_arr * S_arr * discount_q * norm.cdf(-d1)
        + r_arr * K_arr * discount_r * norm.cdf(-d2)
    )


def rho(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    option_type: OptionType,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return option rho (derivative with respect to the risk-free rate)."""
    K_arr = np.asarray(K, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    r_arr = np.asarray(r, dtype=float)
    _, d2 = d1_d2(S, K_arr, T_arr, r_arr, sigma, q)
    discount_r = np.exp(-r_arr * T_arr)
    if option_type == "call":
        return K_arr * T_arr * discount_r * norm.cdf(d2)
    return -K_arr * T_arr * discount_r * norm.cdf(-d2)


def greeks(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    option_type: OptionType,
    q: float | np.ndarray = 0.0,
) -> dict[str, np.ndarray]:
    """Return all first-order Greeks for an option."""
    return {
        "delta": delta(S, K, T, r, sigma, option_type, q),
        "gamma": gamma(S, K, T, r, sigma, q),
        "vega": vega(S, K, T, r, sigma, q),
        "theta": theta(S, K, T, r, sigma, option_type, q),
        "rho": rho(S, K, T, r, sigma, option_type, q),
    }
