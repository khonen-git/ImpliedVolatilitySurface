"""Exotic option pricing under Heston (Fourier and Monte Carlo)."""

from __future__ import annotations

import numpy as np

from ivsurface.models.heston import HestonParameters, heston_characteristic_function
from ivsurface.simulation.heston_mc import Scheme, simulate_heston

DEFAULT_FOURIER_UMAX = 150.0
DEFAULT_FOURIER_N = 10_000


def digital_call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    *,
    umax: float = DEFAULT_FOURIER_UMAX,
    n: int = DEFAULT_FOURIER_N,
) -> float:
    """Price a cash-or-nothing digital call via Gil-Pelaez and the Heston CF."""
    if T <= 0:
        msg = "T must be positive"
        raise ValueError(msg)
    if S <= 0 or K <= 0:
        msg = "S and K must be strictly positive"
        raise ValueError(msg)

    u = np.linspace(1e-8, umax, n)
    du = u[1] - u[0]
    log_k = np.log(K)
    cf = heston_characteristic_function(u, T, params, r, q, S)
    integrand = np.real(np.exp(-1j * u * log_k) * cf / (1j * u))
    integral = du * (integrand[0] / 2.0 + integrand[1:-1].sum() + integrand[-1] / 2.0)
    survival_prob = 0.5 + integral / np.pi
    survival_prob = float(np.clip(survival_prob, 0.0, 1.0))
    return float(np.exp(-r * T) * survival_prob)


def _chi_psi_coefficients(
    k: int,
    lower: float,
    upper: float,
    a: float,
    b: float,
) -> tuple[float, float]:
    """Fourier-cosine coefficients for exp(x) and 1 on [lower, upper]."""
    if upper <= lower:
        return 0.0, 0.0

    omega = k * np.pi / (b - a)
    exp_upper = np.exp(upper)
    exp_lower = np.exp(lower)

    if abs(omega) < 1e-12:
        chi = exp_upper - exp_lower
        psi = upper - lower
        return chi, psi

    cos_u = np.cos(omega * (upper - a))
    cos_l = np.cos(omega * (lower - a))
    sin_u = np.sin(omega * (upper - a))
    sin_l = np.sin(omega * (lower - a))
    denom = 1.0 + omega**2

    chi = (
        cos_u * exp_upper
        - cos_l * exp_lower
        + omega * (sin_u * exp_upper - sin_l * exp_lower)
    ) / denom
    psi = (sin_u - sin_l) / omega
    return chi, psi


def _cos_truncation(
    log_spot: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
) -> tuple[float, float]:
    """Choose [a, b] for log-spot using Heston cumulants (Fang & Oosterlee)."""
    v_avg = 0.5 * (params.v0 + params.theta)
    c1 = log_spot + (r - q) * T + (params.rho * params.sigma_v / params.kappa - 0.5 * v_avg) * T
    c2 = (
        v_avg * T
        + params.theta * params.sigma_v**2 * T**2 / (2.0 * params.kappa)
        + params.rho * params.sigma_v * params.v0 * T / params.kappa
    )
    width = 12.0 * np.sqrt(max(c2, 1e-8))
    return c1 - width, c1 + width


def down_out_call_price_fourier(
    S: float,
    K: float,
    barrier: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    *,
    n_terms: int = 256,
) -> float:
    """Price a down-and-out call with the COS method (Fourier-cosine expansion).

    Uses continuous monitoring in log-space on the terminal payoff with the
    Heston characteristic function. For path-accurate discrete monitoring, use
    ``down_out_call_price_mc``.
    """
    if barrier <= 0 or K <= 0 or S <= 0:
        msg = "S, K and barrier must be strictly positive"
        raise ValueError(msg)
    if S <= barrier:
        return 0.0
    if T <= 0:
        return max(S - K, 0.0)

    log_s0 = np.log(S)
    a, b = _cos_truncation(log_s0, T, r, q, params)
    log_barrier = np.log(barrier)
    log_strike = np.log(K)
    lower = max(log_barrier, a)
    payoff_lower = max(log_strike, lower)
    payoff_upper = b

    ks = np.arange(n_terms)
    scale = 2.0 / (b - a)
    vk = np.empty(n_terms, dtype=float)
    for k in ks:
        chi, psi = _chi_psi_coefficients(int(k), payoff_lower, payoff_upper, a, b)
        vk[int(k)] = scale * (chi - K * psi)
    vk[0] *= 0.5

    u_grid = ks * np.pi / (b - a)
    cf = heston_characteristic_function(u_grid, T, params, r, q, S)
    exp_shift = np.exp(-1j * u_grid * a)
    terms = np.real(cf * exp_shift) * vk
    price = np.exp(-r * T) * scale * np.sum(terms)
    return float(max(price, 0.0))


def down_out_call_price_mc(
    S: float,
    K: float,
    barrier: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    *,
    n_paths: int = 50_000,
    n_steps: int = 252,
    scheme: Scheme = "qe",
    seed: int | None = None,
) -> float:
    """Price a down-and-out call with discrete monitoring via Monte Carlo."""
    if S <= barrier:
        return 0.0

    paths = simulate_heston(
        S,
        params,
        T,
        r,
        q,
        n_paths=n_paths,
        n_steps=n_steps,
        scheme=scheme,
        seed=seed,
    )
    alive = np.all(paths.spot >= barrier, axis=0)
    payoff = np.maximum(paths.terminal_spot - K, 0.0) * alive
    return float(np.exp(-r * T) * np.mean(payoff))
