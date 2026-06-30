"""Risk-free rate term structure and dividend yield resolution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import yfinance as yf

ExpiryMode = Literal["short", "long", "mixed"]

DEFAULT_SHORT_RATE_TICKER = "^IRX"
DEFAULT_LONG_RATE_TICKER = "^TNX"
DEFAULT_SHORT_RATE_T_YEARS = 0.25
DEFAULT_LONG_RATE_T_YEARS = 10.0
DEFAULT_SPY_DIVIDEND_YIELD = 0.013


def fetch_treasury_yield(ticker: str) -> dict[str, float | str]:
    """Return a Treasury yield proxy from yfinance (percent → decimal)."""
    treasury = yf.Ticker(ticker)
    info = treasury.info

    yield_pct = info.get("regularMarketPrice") or info.get("previousClose")
    if yield_pct is None:
        history = treasury.history(period="5d")
        if history.empty:
            msg = f"No yield data available for {ticker}"
            raise ValueError(msg)
        yield_pct = float(history["Close"].iloc[-1])

    return {
        "ticker": ticker,
        "rate": float(yield_pct) / 100.0,
        "as_of": datetime.now(tz=UTC).isoformat(),
    }


@dataclass(frozen=True)
class FetchConfig:
    """Configuration for market data fetching and input assumptions."""

    max_expiries: int | None = None
    expiry_mode: ExpiryMode = "short"
    dividend_yield_fallback: float | None = None
    use_term_structure: bool = True
    short_rate_ticker: str = DEFAULT_SHORT_RATE_TICKER
    long_rate_ticker: str = DEFAULT_LONG_RATE_TICKER
    short_rate_t_years: float = DEFAULT_SHORT_RATE_T_YEARS
    long_rate_t_years: float = DEFAULT_LONG_RATE_T_YEARS


@dataclass(frozen=True)
class RiskFreeCurve:
    """Simple two-point risk-free rate curve with linear interpolation in maturity."""

    short_ticker: str
    long_ticker: str
    short_t_years: float
    long_t_years: float
    short_rate: float
    long_rate: float
    as_of: str

    @classmethod
    def fetch(
        cls,
        *,
        short_ticker: str = DEFAULT_SHORT_RATE_TICKER,
        long_ticker: str = DEFAULT_LONG_RATE_TICKER,
        short_t_years: float = DEFAULT_SHORT_RATE_T_YEARS,
        long_t_years: float = DEFAULT_LONG_RATE_T_YEARS,
    ) -> RiskFreeCurve:
        """Fetch short and long Treasury yield proxies from yfinance."""
        short = fetch_treasury_yield(short_ticker)
        long = fetch_treasury_yield(long_ticker)
        return cls(
            short_ticker=short_ticker,
            long_ticker=long_ticker,
            short_t_years=short_t_years,
            long_t_years=long_t_years,
            short_rate=float(short["rate"]),
            long_rate=float(long["rate"]),
            as_of=str(short["as_of"]),
        )

    def rate_at(self, t_years: float | np.ndarray) -> np.ndarray:
        """Return the risk-free rate for one or many maturities in years."""
        t_arr = np.asarray(t_years, dtype=float)
        t_lo = min(self.short_t_years, self.long_t_years)
        t_hi = max(self.short_t_years, self.long_t_years)
        r_lo = self.short_rate if self.short_t_years <= self.long_t_years else self.long_rate
        r_hi = self.long_rate if self.short_t_years <= self.long_t_years else self.short_rate
        if t_hi <= t_lo:
            return np.full_like(t_arr, r_lo, dtype=float)
        clipped = np.clip(t_arr, t_lo, t_hi)
        weight = (clipped - t_lo) / (t_hi - t_lo)
        return r_lo + weight * (r_hi - r_lo)

    def flat_rate(self) -> float:
        """Return the short-end rate (legacy flat-rate behaviour)."""
        return self.short_rate

    def to_metadata(self) -> dict[str, object]:
        """Serialize curve assumptions for reporting."""
        return {
            "method": "linear_interpolation",
            "short_ticker": self.short_ticker,
            "long_ticker": self.long_ticker,
            "short_t_years": self.short_t_years,
            "long_t_years": self.long_t_years,
            "short_rate": self.short_rate,
            "long_rate": self.long_rate,
            "as_of": self.as_of,
        }


def resolve_dividend_yield(
    underlying: dict[str, object],
    ticker: str,
    *,
    fallback: float | None = None,
) -> tuple[float, str]:
    """Resolve dividend yield and document the source used."""
    raw = underlying.get("dividend_yield")
    if raw is not None:
        return float(raw), "yfinance"

    if fallback is not None:
        return float(fallback), "configured_fallback"

    if ticker.upper() == "SPY":
        return DEFAULT_SPY_DIVIDEND_YIELD, "spy_default_fallback"

    return 0.0, "zero_fallback"


def select_expiries(
    expiries: list[str],
    max_expiries: int | None,
    mode: ExpiryMode,
) -> list[str]:
    """Select option expiries by term-structure sampling mode."""
    if max_expiries is None or len(expiries) <= max_expiries:
        return list(expiries)

    if mode == "short":
        return expiries[:max_expiries]
    if mode == "long":
        return expiries[-max_expiries:]

    indices = np.linspace(0, len(expiries) - 1, max_expiries, dtype=int)
    return [expiries[int(idx)] for idx in sorted(set(indices.tolist()))]
