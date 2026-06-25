#!/usr/bin/env python3
"""Fetch and prepare a clean SPY options chain."""

from ivsurface.data.pipeline import prepare_options_chain


def main() -> None:
    ticker = "SPY"
    df, stats = prepare_options_chain(ticker, max_expiries=3)

    print(f"Underlying: {stats['underlying']}")
    print(f"Risk-free rate: {stats['risk_free_rate']}")
    print(f"Raw rows: {stats['raw_rows']}")
    print(f"After clean: {stats['clean_output_rows']}")
    print(f"After IV filter: {stats['iv_output_rows']}")
    print(f"Final rows: {stats['final_rows']}")
    print(f"Expiries: {stats['expiries']}")
    print(f"Excluded invalid quotes: {stats['clean_excluded_invalid_quotes']}")
    print(f"Excluded wide spread: {stats['clean_excluded_wide_spread']}")
    print(f"Excluded deep illiquid: {stats['clean_excluded_deep_illiquid']}")
    print(f"Excluded IV error: {stats['iv_excluded_iv_error']}")
    print(f"Excluded IV bounds: {stats['iv_excluded_iv_bounds']}")
    if "cache_path" in stats:
        print(f"Cached to: {stats['cache_path']}")
    print()
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
