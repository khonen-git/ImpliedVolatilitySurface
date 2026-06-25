"""Fetch underlying and options chain data via yfinance."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

DEFAULT_RISK_FREE_TICKER = "^IRX"
DEFAULT_CACHE_DIR = Path("data/cache")


def normalize_dividend_yield(raw: float | None) -> float | None:
    """Normalize yfinance dividend yield to a decimal ratio."""
    if raw is None:
        return None
    if raw > 0.5:
        return raw / 100.0
    return raw


def fetch_underlying(ticker: str) -> dict[str, float | str]:
    """Return spot price and dividend yield for an underlying ticker."""
    stock = yf.Ticker(ticker)
    info = stock.info

    spot = info.get("regularMarketPrice") or info.get("currentPrice")
    if spot is None:
        history = stock.history(period="5d")
        if history.empty:
            msg = f"No price data available for {ticker}"
            raise ValueError(msg)
        spot = float(history["Close"].iloc[-1])

    dividend_yield = info.get("dividendYield")
    if dividend_yield is not None:
        dividend_yield = normalize_dividend_yield(float(dividend_yield))

    return {
        "ticker": ticker.upper(),
        "spot": float(spot),
        "dividend_yield": dividend_yield,
        "currency": info.get("currency", "USD"),
        "as_of": datetime.now(tz=UTC).isoformat(),
    }


def fetch_risk_free_rate(ticker: str = DEFAULT_RISK_FREE_TICKER) -> dict[str, float | str]:
    """Return a risk-free rate proxy from a Treasury yield ticker (percent → decimal)."""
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


def fetch_options_chain(
    ticker: str,
    *,
    max_expiries: int | None = None,
) -> pd.DataFrame:
    """Fetch all available option quotes for a ticker and return a flat DataFrame."""
    stock = yf.Ticker(ticker)
    underlying = fetch_underlying(ticker)
    spot = float(underlying["spot"])

    expiries = stock.options
    if not expiries:
        msg = f"No options expiries found for {ticker}"
        raise ValueError(msg)

    if max_expiries is not None:
        expiries = expiries[:max_expiries]

    rows: list[dict] = []
    fetched_at = datetime.now(tz=UTC)

    for expiry_str in expiries:
        chain = stock.option_chain(expiry_str)
        expiry = pd.Timestamp(expiry_str, tz="UTC")
        t_years = max((expiry - fetched_at).total_seconds() / (365.25 * 24 * 3600), 0.0)

        for option_type, frame in (("call", chain.calls), ("put", chain.puts)):
            for record in frame.to_dict(orient="records"):
                rows.append(
                    {
                        "ticker": ticker.upper(),
                        "underlying_price": spot,
                        "expiry": expiry,
                        "t_years": t_years,
                        "option_type": option_type,
                        "strike": float(record["strike"]),
                        "bid": _optional_float(record.get("bid")),
                        "ask": _optional_float(record.get("ask")),
                        "last": _optional_float(record.get("lastPrice")),
                        "volume": _optional_float(record.get("volume")),
                        "open_interest": _optional_float(record.get("openInterest")),
                        "implied_volatility": _optional_float(record.get("impliedVolatility")),
                        "fetched_at": fetched_at,
                    }
                )

    return pd.DataFrame(rows)


def save_options_chain(
    df: pd.DataFrame,
    ticker: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    label: str | None = None,
) -> Path:
    """Persist an options chain DataFrame to parquet."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    base = label or f"{ticker.upper()}_options"
    path = cache_dir / f"{base}_{timestamp}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_options_chain(path: str | Path) -> pd.DataFrame:
    """Load a cached options chain DataFrame from parquet."""
    return pd.read_parquet(path)


def _optional_float(value: object) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return float(value)
