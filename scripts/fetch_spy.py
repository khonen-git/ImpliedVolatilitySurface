#!/usr/bin/env python3
"""Fetch SPY spot + options chain and print a summary."""

from ivsurface.data.fetcher import (
    fetch_options_chain,
    fetch_risk_free_rate,
    fetch_underlying,
    save_options_chain,
)


def main() -> None:
    ticker = "SPY"

    underlying = fetch_underlying(ticker)
    rate = fetch_risk_free_rate()
    chain = fetch_options_chain(ticker, max_expiries=3)

    path = save_options_chain(chain, ticker)

    print(f"Underlying: {underlying}")
    print(f"Risk-free rate: {rate['rate']:.4f} ({rate['ticker']})")
    print(f"Options rows: {len(chain)}")
    print(f"Expiries: {chain['expiry'].nunique()}")
    print(f"Calls: {(chain['option_type'] == 'call').sum()} | Puts: {(chain['option_type'] == 'put').sum()}")
    print(f"Cached to: {path}")
    print()
    print(chain.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
