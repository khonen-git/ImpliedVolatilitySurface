"""Black-Scholes-Merton pricing for European options."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]


def _as_array(value: float | np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _validate_inputs(
    S: float | np.ndarray, K: float | np.ndarray, T: float | np.ndarray, sigma: float | np.ndarray
) -> None:
    for name, arr in (("S", S), ("K", K), ("T", T), ("sigma", sigma)):
        values = _as_array(arr)
        if np.any(values <= 0):
            msg = f"{name} must be strictly positive"
            raise ValueError(msg)


def d1_d2(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return d1 and d2 under Black-Scholes-Merton."""
    S_arr = _as_array(S)
    K_arr = _as_array(K)
    T_arr = _as_array(T)
    r_arr = _as_array(r)
    sigma_arr = _as_array(sigma)
    q_arr = _as_array(q)

    _validate_inputs(S_arr, K_arr, T_arr, sigma_arr)

    sqrt_t = np.sqrt(T_arr)
    d1 = (np.log(S_arr / K_arr) + (r_arr - q_arr + 0.5 * sigma_arr**2) * T_arr) / (
        sigma_arr * sqrt_t
    )
    d2 = d1 - sigma_arr * sqrt_t
    return d1, d2


def forward_price(
    S: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return the forward price F = S * exp((r - q) * T)."""
    S_arr = _as_array(S)
    T_arr = _as_array(T)
    r_arr = _as_array(r)
    q_arr = _as_array(q)
    return S_arr * np.exp((r_arr - q_arr) * T_arr)


def _intrinsic_call(S: np.ndarray, K: np.ndarray) -> np.ndarray:
    return np.maximum(S - K, 0.0)


def _intrinsic_put(S: np.ndarray, K: np.ndarray) -> np.ndarray:
    return np.maximum(K - S, 0.0)


def _forward_discounted_call(
    S: np.ndarray, K: np.ndarray, T: np.ndarray, r: np.ndarray, q: np.ndarray
) -> np.ndarray:
    return np.maximum(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)


def _forward_discounted_put(
    S: np.ndarray, K: np.ndarray, T: np.ndarray, r: np.ndarray, q: np.ndarray
) -> np.ndarray:
    return np.maximum(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)


def call_price(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Price a European call under Black-Scholes-Merton."""
    S_arr = _as_array(S)
    K_arr = _as_array(K)
    T_arr = _as_array(T)
    r_arr = _as_array(r)
    sigma_arr = _as_array(sigma)
    q_arr = _as_array(q)

    result = np.empty_like(S_arr, dtype=float)

    zero_t = T_arr == 0
    zero_sigma = (~zero_t) & (sigma_arr == 0)
    regular = (~zero_t) & (~zero_sigma)

    if np.any(zero_t):
        result[zero_t] = _intrinsic_call(S_arr[zero_t], K_arr[zero_t])
    if np.any(zero_sigma):
        result[zero_sigma] = _forward_discounted_call(
            S_arr[zero_sigma],
            K_arr[zero_sigma],
            T_arr[zero_sigma],
            r_arr[zero_sigma],
            q_arr[zero_sigma],
        )
    if np.any(regular):
        d1, d2 = d1_d2(
            S_arr[regular],
            K_arr[regular],
            T_arr[regular],
            r_arr[regular],
            sigma_arr[regular],
            q_arr[regular],
        )
        result[regular] = S_arr[regular] * np.exp(-q_arr[regular] * T_arr[regular]) * norm.cdf(
            d1
        ) - K_arr[regular] * np.exp(-r_arr[regular] * T_arr[regular]) * norm.cdf(d2)

    return result


def put_price(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Price a European put under Black-Scholes-Merton."""
    S_arr = _as_array(S)
    K_arr = _as_array(K)
    T_arr = _as_array(T)
    r_arr = _as_array(r)
    sigma_arr = _as_array(sigma)
    q_arr = _as_array(q)

    result = np.empty_like(S_arr, dtype=float)

    zero_t = T_arr == 0
    zero_sigma = (~zero_t) & (sigma_arr == 0)
    regular = (~zero_t) & (~zero_sigma)

    if np.any(zero_t):
        result[zero_t] = _intrinsic_put(S_arr[zero_t], K_arr[zero_t])
    if np.any(zero_sigma):
        result[zero_sigma] = _forward_discounted_put(
            S_arr[zero_sigma],
            K_arr[zero_sigma],
            T_arr[zero_sigma],
            r_arr[zero_sigma],
            q_arr[zero_sigma],
        )
    if np.any(regular):
        d1, d2 = d1_d2(
            S_arr[regular],
            K_arr[regular],
            T_arr[regular],
            r_arr[regular],
            sigma_arr[regular],
            q_arr[regular],
        )
        result[regular] = K_arr[regular] * np.exp(-r_arr[regular] * T_arr[regular]) * norm.cdf(
            -d2
        ) - S_arr[regular] * np.exp(-q_arr[regular] * T_arr[regular]) * norm.cdf(-d1)

    return result


def price(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    option_type: OptionType,
    q: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Price a European option by type."""
    if option_type == "call":
        return call_price(S, K, T, r, sigma, q)
    if option_type == "put":
        return put_price(S, K, T, r, sigma, q)
    msg = f"Unsupported option type: {option_type}"
    raise ValueError(msg)
