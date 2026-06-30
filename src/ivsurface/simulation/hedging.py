"""Discrete delta-hedging backtests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ivsurface.models.heston import HestonParameters, heston_option_price
from ivsurface.pricing.black_scholes import OptionType, call_price, put_price
from ivsurface.pricing.greeks import delta
from ivsurface.simulation.heston_mc import Scheme, simulate_heston

HedgeModel = Literal["bs", "heston"]


@dataclass(frozen=True)
class HedgeBacktestResult:
    """Result of a discrete delta-hedging simulation."""

    times: np.ndarray
    spot: np.ndarray
    deltas: np.ndarray
    cash: np.ndarray
    portfolio_values: np.ndarray
    option_payoff: float
    hedging_error: float


def _option_payoff(
    terminal_spot: float,
    strike: float,
    option_type: OptionType,
) -> float:
    if option_type == "call":
        return max(terminal_spot - strike, 0.0)
    return max(strike - terminal_spot, 0.0)


def _hedge_delta(
    spot: float,
    strike: float,
    time_to_maturity: float,
    r: float,
    q: float,
    option_type: OptionType,
    *,
    hedge_model: HedgeModel,
    sigma: float | None,
    params: HestonParameters | None,
) -> float:
    if time_to_maturity <= 0:
        if option_type == "call":
            return 1.0 if spot > strike else 0.0
        return -1.0 if spot < strike else 0.0

    if hedge_model == "bs":
        if sigma is None:
            msg = "sigma is required for Black-Scholes delta hedging"
            raise ValueError(msg)
        return float(delta(spot, strike, time_to_maturity, r, sigma, option_type, q))

    if params is None:
        msg = "params is required for Heston delta hedging"
        raise ValueError(msg)

    bump = max(spot * 1e-4, 1e-4)
    up = heston_option_price(spot + bump, strike, time_to_maturity, r, q, params, option_type)
    down = heston_option_price(spot - bump, strike, time_to_maturity, r, q, params, option_type)
    return float((up - down) / (2.0 * bump))


def _initial_option_value(
    spot: float,
    strike: float,
    maturity: float,
    r: float,
    q: float,
    option_type: OptionType,
    *,
    hedge_model: HedgeModel,
    sigma: float | None,
    params: HestonParameters | None,
) -> float:
    if hedge_model == "bs":
        if sigma is None:
            msg = "sigma is required for Black-Scholes hedging"
            raise ValueError(msg)
        if option_type == "call":
            return float(call_price(spot, strike, maturity, r, sigma, q))
        return float(put_price(spot, strike, maturity, r, sigma, q))
    if params is None:
        msg = "params is required for Heston hedging"
        raise ValueError(msg)
    return float(heston_option_price(spot, strike, maturity, r, q, params, option_type))


def delta_hedge_backtest(
    S0: float,
    strike: float,
    maturity: float,
    r: float,
    q: float,
    option_type: OptionType,
    *,
    hedge_model: HedgeModel = "bs",
    sigma: float | None = None,
    params: HestonParameters | None = None,
    n_steps: int = 252,
    spot_path: np.ndarray | None = None,
    scheme: Scheme = "qe",
    seed: int | None = None,
) -> HedgeBacktestResult:
    """Run a discrete delta-hedge on one spot path and return the hedging error."""
    if maturity <= 0:
        msg = "maturity must be positive"
        raise ValueError(msg)
    if n_steps <= 0:
        msg = "n_steps must be positive"
        raise ValueError(msg)

    if spot_path is None:
        if params is None:
            msg = "params is required when spot_path is not provided"
            raise ValueError(msg)
        paths = simulate_heston(
            S0,
            params,
            maturity,
            r,
            q,
            n_paths=1,
            n_steps=n_steps,
            scheme=scheme,
            seed=seed,
        )
        spot = paths.spot[:, 0]
        times = paths.times
    else:
        spot = np.asarray(spot_path, dtype=float).ravel()
        if spot.size < 2:
            msg = "spot_path must contain at least two points"
            raise ValueError(msg)
        times = np.linspace(0.0, maturity, spot.size)
        n_steps = spot.size - 1

    dt = maturity / n_steps
    deltas = np.zeros(spot.size, dtype=float)
    cash = np.zeros(spot.size, dtype=float)

    initial_tau = maturity
    option_value = _initial_option_value(
        float(spot[0]),
        strike,
        initial_tau,
        r,
        q,
        option_type,
        hedge_model=hedge_model,
        sigma=sigma,
        params=params,
    )
    deltas[0] = _hedge_delta(
        float(spot[0]),
        strike,
        initial_tau,
        r,
        q,
        option_type,
        hedge_model=hedge_model,
        sigma=sigma,
        params=params,
    )
    cash[0] = option_value - deltas[0] * float(spot[0])

    for idx in range(1, spot.size):
        tau = max(maturity - idx * dt, 0.0)
        new_delta = _hedge_delta(
            float(spot[idx]),
            strike,
            tau,
            r,
            q,
            option_type,
            hedge_model=hedge_model,
            sigma=sigma,
            params=params,
        )
        cash[idx] = cash[idx - 1] * np.exp(r * dt) - (new_delta - deltas[idx - 1]) * float(
            spot[idx]
        )
        deltas[idx] = new_delta

    portfolio_values = cash + deltas * spot
    payoff = _option_payoff(float(spot[-1]), strike, option_type)
    hedging_error = float(portfolio_values[-1] - payoff)

    return HedgeBacktestResult(
        times=times,
        spot=spot,
        deltas=deltas,
        cash=cash,
        portfolio_values=portfolio_values,
        option_payoff=payoff,
        hedging_error=hedging_error,
    )
