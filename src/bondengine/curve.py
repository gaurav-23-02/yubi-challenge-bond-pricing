"""Zero curve, curve-based pricing, Z-spread and sequential bootstrap.

Curve: continuously-compounded zero rates at pillar times (ACT/365F from the
settlement date), interpolated linearly in log discount factor (equivalently,
piecewise-flat forward rates). Flat-rate extrapolation on both ends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import List, Sequence, Tuple

import numpy as np

from .pricing import CashflowView, PricingError, cashflow_view
from .termsheet import Bond


@dataclass(frozen=True)
class ZeroCurve:
    times: Tuple[float, ...]
    rates: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.times) == 0 or len(self.times) != len(self.rates):
            raise ValueError("curve needs equal, non-empty times and rates")
        if any(t <= 0 for t in self.times):
            raise ValueError("pillar times must be positive")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("pillar times must be strictly increasing")

    def df(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        xs = np.concatenate(([0.0], self.times))
        ys = np.concatenate(([0.0], -np.asarray(self.rates) * np.asarray(self.times)))
        log_df = np.interp(t, xs, ys)
        beyond = t > self.times[-1]
        log_df = np.where(beyond, -self.rates[-1] * t, log_df)
        return np.exp(log_df)


def _pay_times(view: CashflowView) -> np.ndarray:
    return np.array([(d - view.settle).days / 365.0 for d in view.pay_dates])


def dirty_from_curve(view: CashflowView, curve: ZeroCurve, z: float = 0.0) -> float:
    t = _pay_times(view)
    return float(np.sum(np.asarray(view.amounts) * curve.df(t) * np.exp(-z * t)))


def z_spread(view: CashflowView, curve: ZeroCurve, clean: float,
             tol: float = 1e-12) -> float:
    """Constant continuous spread over the curve that reprices the bond (bisection+Newton)."""
    target = clean + view.accrued
    t = _pay_times(view)
    base = np.asarray(view.amounts) * curve.df(t)
    lo, hi = -0.5, 5.0

    def pv(z: float) -> float:
        return float(np.sum(base * np.exp(-z * t)))

    if not (pv(hi) <= target <= pv(lo)):
        raise PricingError(f"{view.bond_id}: z-spread outside [-50%, 500%]")
    z = 0.0
    for _ in range(200):
        disc = base * np.exp(-z * t)
        p = float(disc.sum())
        diff = p - target
        if abs(diff) <= tol * target:
            return z
        if diff > 0:
            lo = z
        else:
            hi = z
        d = -float((t * disc).sum())
        zn = z - diff / d if d else 0.5 * (lo + hi)
        if not (lo < zn < hi):
            zn = 0.5 * (lo + hi)
        z = zn
    raise PricingError(f"{view.bond_id}: z-spread did not converge")


def bootstrap(bonds: Sequence[Bond], clean_prices: Sequence[float], settle: date,
              tol: float = 1e-13) -> ZeroCurve:
    """Sequentially bootstrap one pillar per bond (sorted by maturity).

    Invariant: the returned curve reprices every input bond to within ``tol``
    (relative), because each pillar only affects flows beyond the previous pillar.
    """
    pairs = sorted(zip(bonds, clean_prices), key=lambda bp: bp[0].maturity)
    times: List[float] = []
    rates: List[float] = []
    for bond, clean in pairs:
        view = cashflow_view(bond, settle)
        t_last = (view.pay_dates[-1] - settle).days / 365.0
        if times and t_last <= times[-1]:
            raise PricingError(f"{bond.bond_id}: maturity does not extend the curve")
        target = clean + view.accrued
        lo, hi = -0.2, 1.0

        def price(r: float) -> float:
            return dirty_from_curve(view, ZeroCurve(tuple(times + [t_last]), tuple(rates + [r])))

        if not (price(hi) <= target <= price(lo)):
            raise PricingError(f"{bond.bond_id}: cannot bootstrap pillar in [-20%, 100%]")
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            p = price(mid)
            if abs(p - target) <= tol * target or hi - lo < 1e-16:
                break
            if p > target:
                lo = mid
            else:
                hi = mid
        times.append(t_last)
        rates.append(mid)
    return ZeroCurve(tuple(times), tuple(rates))


def continuous_to_periodic(r: float, f: int) -> float:
    return f * (math.exp(r / f) - 1.0)
