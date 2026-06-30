"""Monte Carlo simulation under the Heston stochastic volatility model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ivsurface.models.heston import HestonParameters
from ivsurface.pricing.black_scholes import OptionType

Scheme = Literal["euler", "qe"]


@dataclass(frozen=True)
class HestonPaths:
    """Simulated spot and variance paths under Heston."""

    times: np.ndarray
    spot: np.ndarray
    variance: np.ndarray

    @property
    def terminal_spot(self) -> np.ndarray:
        return self.spot[-1]


def _qe_variance_step(
    variance: np.ndarray,
    kappa: float,
    theta: float,
    sigma_v: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Andersen (2008) quadratic-exponential scheme for variance."""
    exp_kdt = np.exp(-kappa * dt)
    m = theta + (variance - theta) * exp_kdt
    s2 = (
        variance * sigma_v**2 * exp_kdt / kappa * (1.0 - exp_kdt)
        + theta * sigma_v**2 / (2.0 * kappa) * (1.0 - exp_kdt) ** 2
    )
    psi = s2 / np.maximum(m**2, 1e-14)

    next_var = np.empty_like(variance)
    low = psi <= 1.5
    if np.any(low):
        inv = 1.0 / psi[low]
        b2 = 2.0 * inv - 1.0 + np.sqrt(2.0 * inv * (2.0 * inv - 1.0))
        a = m[low] / (1.0 + b2)
        z = rng.standard_normal(np.sum(low))
        next_var[low] = a * (np.sqrt(b2) + z) ** 2

    high = ~low
    if np.any(high):
        p = (psi[high] - 1.0) / (psi[high] + 1.0)
        beta = (1.0 - p) / np.maximum(m[high], 1e-14)
        u = rng.uniform(size=np.sum(high))
        next_var[high] = np.where(
            u <= p,
            0.0,
            np.log((1.0 - p) / np.maximum(1.0 - u, 1e-14)) / beta,
        )

    return np.maximum(next_var, 0.0)


def simulate_heston(
    S0: float,
    params: HestonParameters,
    T: float,
    r: float,
    q: float,
    *,
    n_paths: int = 10_000,
    n_steps: int = 252,
    scheme: Scheme = "qe",
    seed: int | None = None,
) -> HestonPaths:
    """Simulate Heston spot and variance paths on a uniform time grid."""
    if T <= 0:
        msg = "T must be positive"
        raise ValueError(msg)
    if S0 <= 0:
        msg = "S0 must be strictly positive"
        raise ValueError(msg)
    if n_paths <= 0 or n_steps <= 0:
        msg = "n_paths and n_steps must be positive"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    rho = params.rho
    kappa = params.kappa
    theta = params.theta
    sigma_v = params.sigma_v

    times = np.linspace(0.0, T, n_steps + 1)
    spot = np.empty((n_steps + 1, n_paths), dtype=float)
    variance = np.empty((n_steps + 1, n_paths), dtype=float)
    spot[0] = S0
    variance[0] = max(params.v0, 0.0)

    for step in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        dW1 = z1
        dW2 = rho * z1 + np.sqrt(max(1.0 - rho**2, 0.0)) * z2

        if scheme == "euler":
            sqrt_v = np.sqrt(np.maximum(variance[step], 0.0))
            variance[step + 1] = np.maximum(
                variance[step]
                + kappa * (theta - variance[step]) * dt
                + sigma_v * sqrt_v * dW2 * np.sqrt(dt),
                0.0,
            )
        else:
            variance[step + 1] = _qe_variance_step(
                variance[step],
                kappa,
                theta,
                sigma_v,
                dt,
                rng,
            )

        avg_v = 0.5 * (variance[step] + variance[step + 1])
        sqrt_avg_v = np.sqrt(np.maximum(avg_v, 0.0))
        spot[step + 1] = spot[step] * np.exp(
            (r - q - 0.5 * avg_v) * dt + sqrt_avg_v * dW1 * np.sqrt(dt)
        )

    return HestonPaths(times=times, spot=spot, variance=variance)


def heston_mc_european_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    params: HestonParameters,
    option_type: OptionType,
    *,
    n_paths: int = 20_000,
    n_steps: int = 64,
    scheme: Scheme = "qe",
    seed: int | None = None,
) -> float:
    """Price a European option by Monte Carlo under Heston."""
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
    terminal = paths.terminal_spot
    if option_type == "call":
        payoff = np.maximum(terminal - K, 0.0)
    else:
        payoff = np.maximum(K - terminal, 0.0)
    return float(np.exp(-r * T) * np.mean(payoff))
