"""Price elasticity of demand for bond inventory and demand-aware quoting.

Model: constant-elasticity demand  Q = A * P ** e  (e < 0 for buyers).
``estimate_elasticity`` fits log Q = log A + e log P by OLS over observed
RFQ/trade prints. ``optimal_offer``/``optimal_bid`` then pick the
profit-maximising quote around the model fair value C (the Lerner rule
P* = C * e / (1 + e)), clamped to a risk band so a noisy fit can never push a
quote far from fair value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ElasticityFit:
    elasticity: float
    intercept: float
    std_error: float
    r_squared: float
    n: int


def estimate_elasticity(prices: Sequence[float], quantities: Sequence[float]) -> ElasticityFit:
    p = np.asarray(prices, dtype=float)
    q = np.asarray(quantities, dtype=float)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("prices and quantities must be 1-D and equal length")
    if len(p) < 3:
        raise ValueError("need at least 3 observations")
    if (p <= 0).any() or (q <= 0).any() or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("prices and quantities must be finite and positive")
    x, y = np.log(p), np.log(q)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 1e-18:
        raise ValueError("no price variation: elasticity is not identifiable")
    slope = float(((x - xm) * (y - ym)).sum()) / sxx
    intercept = ym - slope * xm
    resid = y - (intercept + slope * x)
    n = len(p)
    sse = float((resid ** 2).sum())
    sst = float(((y - ym) ** 2).sum())
    se = math.sqrt(sse / (n - 2) / sxx) if n > 2 else float("nan")
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    return ElasticityFit(slope, intercept, se, r2, n)


def optimal_offer(fair: float, elasticity: float, max_markup_bps: float = 50.0) -> float:
    """Offer price to buyers (demand elasticity e < 0). Never below fair."""
    if fair <= 0:
        raise ValueError("fair value must be positive")
    cap = fair * (1.0 + max_markup_bps * 1e-4)
    if elasticity < -1.0:
        p = fair * elasticity / (1.0 + elasticity)
    else:
        p = cap   # inelastic demand: monopoly price unbounded -> risk band binds
    return min(max(p, fair), cap)


def optimal_bid(fair: float, supply_elasticity: float, max_markdown_bps: float = 50.0) -> float:
    """Bid price to sellers (supply elasticity > 0). Never above fair."""
    if fair <= 0:
        raise ValueError("fair value must be positive")
    floor = fair * (1.0 - max_markdown_bps * 1e-4)
    if supply_elasticity > 0:
        p = fair * supply_elasticity / (1.0 + supply_elasticity)
    else:
        p = floor
    return max(min(p, fair), floor)
