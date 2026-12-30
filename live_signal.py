"""
Live signal builder
===================
One function that turns a loaded data provider into today's full signal: factor values,
per-factor contributions to each sector's score, final ranking, target weights, the
market-level risk overlay and any data-quality warnings. The archive script and the alert
script use it, so they produce identical numbers for identical inputs. (The dashboard will
move onto it in a later step; for now it keeps its own cached copy of this logic.)

Production scoring logic is untouched: this calls the same FactorEngine, CompositeScorer,
apply_overbought_overlay, PortfolioConstructor and RiskOverlay as the backtester.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from sector_rotation_model import (
    SECTOR_UNIVERSE, DEFENSIVE_ASSET, CONFIG, FactorEngine, CompositeScorer,
    PortfolioConstructor, RiskOverlay, apply_overbought_overlay, zscore,
)
import data_quality as dq


@dataclass
class LiveSignal:
    as_of: pd.Timestamp
    factors: pd.DataFrame                  # raw factor values (NaN = missing)
    attribution: pd.DataFrame              # weighted contribution of each factor to each score
    scores: pd.Series                      # final scores (after standardizing and RSI penalty)
    rsi: pd.Series
    target_pre_overlay: dict               # sector weights before the risk overlay
    equity_exposure: float                 # 1.0 = fully invested
    final_weights: dict                    # after overlay, with the defensive sleeve (BIL)
    price_health: pd.DataFrame
    completeness: pd.DataFrame
    excluded: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def build_live_signal(provider, cfg: dict | None = None, weights: dict | None = None,
                      current_holdings: set | None = None, exclude_incomplete: bool = False) -> LiveSignal:
    cfg = dict(cfg or CONFIG)
    weights = weights or cfg["factor_weights"]
    prices, volume = provider.load_prices(), provider.load_volume()
    tickers = [t for t in SECTOR_UNIVERSE if t in prices.columns]
    engine = FactorEngine(prices, volume, provider, cfg)
    as_of = prices.index[-1]
    factors = engine.all_factors(as_of, tickers)

    ph = dq.price_health(prices, tickers)
    warnings = dq.warnings_for(factors, ph)
    excluded = []
    if exclude_incomplete:
        excluded = dq.incomplete_sectors(factors)
        if excluded:
            factors = factors.drop(index=excluded)
            warnings.append("Left out of the ranking because of missing data: " + ", ".join(excluded))
    used = list(factors.index)
    if len(used) < cfg.get("min_sectors_held", 4):
        warnings.append(f"Only {len(used)} sectors have complete data, fewer than the {cfg.get('min_sectors_held', 4)}-sector minimum.")

    scorer = CompositeScorer(weights)
    z = factors.apply(zscore, axis=0)
    contrib = pd.DataFrame({f: z[f] * w for f, w in scorer.weights.items() if f in z.columns})
    raw_composite = contrib.sum(axis=1)
    sd = raw_composite.std()
    if pd.notna(sd) and sd > 0:
        attribution = contrib / sd
        attribution["recentering"] = -raw_composite.mean() / sd
    else:
        attribution = contrib.copy()
        attribution["recentering"] = 0.0
    rsi = engine.rsi(as_of, used)
    scores = scorer.score(factors)
    scores_final = apply_overbought_overlay(scores, rsi, cfg)
    attribution["rsi_penalty"] = (scores_final - scores).reindex(attribution.index)
    attribution["total"] = scores_final.reindex(attribution.index)

    target = PortfolioConstructor(cfg).target_weights(scores_final, set(current_holdings or []))
    exposure = RiskOverlay(cfg).equity_exposure(as_of, prices, used)
    final = {t: w * exposure for t, w in target.items()}
    if exposure < 1.0:
        final[DEFENSIVE_ASSET] = 1.0 - sum(final.values())

    return LiveSignal(as_of=as_of, factors=factors, attribution=attribution.sort_values("total", ascending=False),
                      scores=scores_final, rsi=rsi, target_pre_overlay=target, equity_exposure=float(exposure),
                      final_weights=final, price_health=ph, completeness=dq.factor_completeness(factors),
                      excluded=excluded, warnings=warnings)
