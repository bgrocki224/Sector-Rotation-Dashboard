"""
Data quality checks for the live signal
=======================================
Why this exists: the scorer turns any missing factor value into a neutral 0 (an "average"
score). That is harmless for a factor missing for EVERY sector, but if ONE sector has no price
history (a failed download, say) it silently gets an average momentum/trend/seasonality score
and can still be ranked and held. These helpers make that visible, and let the dashboard
optionally leave such sectors out of the ranking.

Nothing here changes how scores are calculated.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

PRICE_FACTORS = ("momentum", "trend", "seasonality")
CORE_FACTORS = PRICE_FACTORS + ("macro_regime",)   # fundamentals/revisions are reported, not required


def price_health(prices: pd.DataFrame, tickers: list[str], reference: str = "SPY",
                 min_rows: int = 260, max_stale_days: int = 4) -> pd.DataFrame:
    """One row per ticker describing its price history: valid rows, first/last valid date, how
    many days behind the reference ticker it is, and how many of the last 60 rows are blank."""
    ref_last = prices[reference].dropna().index[-1] if reference in prices.columns and prices[reference].notna().any() \
        else prices.index[-1]
    rows = {}
    for t in tickers:
        if t not in prices.columns:
            rows[t] = {"valid_rows": 0, "first_date": None, "last_date": None, "days_stale": None,
                       "blank_last_60": 60, "ok": False, "issue": "no price column returned"}
            continue
        s = prices[t].dropna()
        n = len(s)
        stale = (ref_last - s.index[-1]).days if n else None
        blank60 = int(prices[t].iloc[-60:].isna().sum())
        issues = []
        if n == 0:
            issues.append("no price data at all")
        else:
            if n < min_rows:
                issues.append(f"only {n} rows (need {min_rows})")
            if stale is not None and stale > max_stale_days:
                issues.append(f"last price is {stale} days behind {reference}")
            if blank60 > 3:
                issues.append(f"{blank60} of last 60 days blank")
        rows[t] = {"valid_rows": n, "first_date": s.index[0].date() if n else None,
                   "last_date": s.index[-1].date() if n else None, "days_stale": stale,
                   "blank_last_60": blank60, "ok": not issues, "issue": "; ".join(issues)}
    return pd.DataFrame(rows).T


def factor_completeness(factors: pd.DataFrame) -> pd.DataFrame:
    """Per sector: which required factors are missing (NaN) and whether it is complete."""
    out = {}
    for t, row in factors.iterrows():
        missing = [f for f in CORE_FACTORS if f in factors.columns and pd.isna(row[f])]
        out[t] = {"missing_factors": ", ".join(missing), "n_missing": len(missing), "complete": not missing}
    return pd.DataFrame(out).T


def incomplete_sectors(factors: pd.DataFrame) -> list[str]:
    fc = factor_completeness(factors)
    return [t for t in fc.index if not fc.loc[t, "complete"]]


def warnings_for(factors: pd.DataFrame, ph: pd.DataFrame | None = None) -> list[str]:
    """Plain-English warnings for the dashboard, alert script and archive."""
    msgs = []
    fc = factor_completeness(factors)
    for t in fc.index:
        if not fc.loc[t, "complete"]:
            msgs.append(f"{t}: missing {fc.loc[t, 'missing_factors']}. It is being scored as AVERAGE on "
                        "those factors, which can let it rank without real data.")
    if ph is not None:
        for t in ph.index:
            if not ph.loc[t, "ok"]:
                msgs.append(f"{t} price data: {ph.loc[t, 'issue']}.")
    return msgs
