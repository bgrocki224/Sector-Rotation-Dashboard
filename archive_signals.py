"""
Signal archive
==============
Records today's full signal to CSV files so a real, point-in-time history builds up from now on.
Free sources can't give historical forward P/Es or analyst revisions, so the only way to ever
backtest them honestly is to save each day's snapshot as it happens.

Writes (and keeps appending to):
  signal_archive/signals.csv  one row per sector per run: raw factors, contribution of each
                              factor to the score, final score, rank, target weight, data flags
  signal_archive/runs.csv     one row per run: date, overlay exposure, coverage, warnings,
                              factor weights used, SPDR data dates

Running it twice for the same market date replaces that date's rows (no duplicates).
Meant to be run by the GitHub Actions workflow in .github/workflows/archive_signals.yml, which
commits the CSVs back to the repo -- Streamlit Cloud's own disk is wiped on every restart.

    python3 archive_signals.py                # full run
    python3 archive_signals.py --no-extended  # skip the fundamentals/revisions lookups
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import pandas as pd

from sector_rotation_model import SECTOR_UNIVERSE, BENCHMARK, DEFENSIVE_ASSET, CONFIG, DataProvider
from extended_data_provider import YFinanceExtendedProvider
from live_signal import build_live_signal, LiveSignal

ARCHIVE_DIR = Path("signal_archive")


def current_holdings() -> set:
    """Sectors actually held: last rebalance in my_portfolio.json, else last_holdings.json."""
    for path, getter in (("my_portfolio.json", lambda d: sorted(d["rebalances"], key=lambda r: r["date"])[-1]["weights"]),
                         ("last_holdings.json", lambda d: d.get("weights", {}))):
        try:
            return set(getter(json.loads(Path(path).read_text())))
        except Exception:  # noqa: BLE001 - file missing or malformed: try the next source
            continue
    return set()


def live_factor_weights() -> dict:
    try:
        return json.loads(Path("my_portfolio.json").read_text())["model_settings"]["factor_weights"]
    except Exception:  # noqa: BLE001
        return dict(CONFIG["factor_weights"])


def signal_to_frames(sig: LiveSignal, provider, weights: dict) -> tuple[pd.DataFrame, dict]:
    run_date = sig.as_of.date().isoformat()
    is_month_end = (sig.as_of + pd.offsets.BDay(1)).month != sig.as_of.month
    ranks = sig.scores.rank(ascending=False, method="first").astype(int)
    pe_src = {}
    if hasattr(provider, "data_health"):
        try:
            pe_src = provider.data_health()["pe_source"].to_dict()
        except Exception:  # noqa: BLE001
            pe_src = {}
    spdr_asof = getattr(provider, "spdr_as_of", {})
    rows = []
    for t in sig.factors.index:
        row = {"run_date": run_date, "ticker": t, "is_month_end": is_month_end}
        row.update({f"raw_{f}": sig.factors.loc[t, f] for f in sig.factors.columns})
        row.update({f"contrib_{c}": sig.attribution.loc[t, c] for c in sig.attribution.columns if c != "total"})
        row.update({
            "rsi": sig.rsi.get(t), "score": sig.scores.get(t), "rank": ranks.get(t),
            "target_weight_pre_overlay": sig.target_pre_overlay.get(t, 0.0),
            "final_weight": sig.final_weights.get(t, 0.0),
            "fundamentals_source": pe_src.get(t, ""), "spdr_as_of": spdr_asof.get(t, ""),
            "price_ok": bool(sig.price_health.loc[t, "ok"]) if t in sig.price_health.index else None,
            "complete": bool(sig.completeness.loc[t, "complete"]),
        })
        rows.append(row)
    n = len(sig.factors)
    meta = {
        "run_date": run_date, "is_month_end": is_month_end, "equity_exposure": sig.equity_exposure,
        "defensive_weight": sig.final_weights.get(DEFENSIVE_ASSET, 0.0), "n_sectors": n,
        # The base (non-extended) provider returns neutral zeros, not data: count those as 0.
        "n_fundamentals": int(sig.factors["fundamentals"].notna().sum()) if hasattr(provider, "data_health") else 0,
        "n_revisions": int(sig.factors["earnings_revisions"].notna().sum()) if hasattr(provider, "data_health") else 0,
        "n_complete": int(sig.completeness["complete"].sum()),
        "factor_weights": json.dumps(weights), "excluded": ",".join(sig.excluded),
        "warnings": " | ".join(sig.warnings)[:1500],
        "price_repairs": " | ".join(getattr(provider, "price_repairs", []))[:500],
        "fetch_errors": " | ".join(getattr(provider, "fetch_errors", [])[:5])[:800],
    }
    return pd.DataFrame(rows), meta


def append_idempotent(path: Path, new: pd.DataFrame, key: str = "run_date") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old[key].astype(str).isin(new[key].astype(str).unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values([key] + (["rank"] if "rank" in new.columns else [])).to_csv(path, index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-extended", action="store_true")
    ap.add_argument("--start", default="2022-01-01", help="price history start (needs > ~14 months)")
    ap.add_argument("--dir", default=str(ARCHIVE_DIR))
    args = ap.parse_args(argv)

    tickers = list(SECTOR_UNIVERSE) + [BENCHMARK, DEFENSIVE_ASSET]
    provider = (DataProvider if args.no_extended else YFinanceExtendedProvider)(tickers=tickers, start=args.start)
    weights = live_factor_weights()
    sig = build_live_signal(provider, CONFIG, weights, current_holdings())
    signals, meta = signal_to_frames(sig, provider, weights)
    out = Path(args.dir)
    append_idempotent(out / "signals.csv", signals)
    append_idempotent(out / "runs.csv", pd.DataFrame([meta]))
    print(f"Archived {meta['run_date']}: {meta['n_complete']}/{meta['n_sectors']} sectors complete, "
          f"fundamentals {meta['n_fundamentals']}/11, revisions {meta['n_revisions']}/11, "
          f"equity exposure {meta['equity_exposure']:.0%}")
    for w in sig.warnings:
        print("  WARNING:", w, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
