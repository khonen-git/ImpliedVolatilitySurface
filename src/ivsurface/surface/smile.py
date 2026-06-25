"""Per-expiry volatility smiles and constant-vol reference curves."""

from __future__ import annotations

import pandas as pd


def smiles_by_expiry(df: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    """Group surface grid rows by expiry."""
    if "expiry" not in df.columns:
        msg = "DataFrame must contain an 'expiry' column"
        raise ValueError(msg)
    return {expiry: group.copy() for expiry, group in df.groupby("expiry", sort=True)}


def atm_iv_by_expiry(df: pd.DataFrame) -> pd.DataFrame:
    """Return ATM forward implied vol for each expiry."""
    rows: list[dict[str, object]] = []
    for expiry, group in df.groupby("expiry", sort=True):
        idx = (group["log_moneyness"].abs()).idxmin()
        row = group.loc[idx]
        rows.append(
            {
                "expiry": expiry,
                "t_years": float(row["t_years"]),
                "log_moneyness": float(row["log_moneyness"]),
                "iv": float(row["iv"]),
                "strike": float(row["strike"]),
            }
        )
    return pd.DataFrame(rows)


def constant_vol_curve(
    df: pd.DataFrame,
    sigma: float | None = None,
) -> pd.DataFrame:
    """Return a flat IV reference curve at constant sigma for each expiry."""
    if sigma is None:
        atm = atm_iv_by_expiry(df)
        sigma_by_expiry = atm.set_index("expiry")["iv"].to_dict()
    else:
        sigma_by_expiry = {expiry: sigma for expiry in df["expiry"].unique()}

    rows: list[dict[str, object]] = []
    for expiry, group in df.groupby("expiry", sort=True):
        ref_sigma = float(sigma_by_expiry[expiry])
        for log_m in group["log_moneyness"]:
            rows.append(
                {
                    "expiry": expiry,
                    "log_moneyness": float(log_m),
                    "iv": ref_sigma,
                }
            )
    return pd.DataFrame(rows)
