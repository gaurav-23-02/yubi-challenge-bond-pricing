"""Scalar reference pricer (pure Python).

This is the readable, auditable specification of the pricing maths. The NumPy
engine in ``engine.py`` must agree with it to within 1e-9 (enforced by tests).

Yield convention: ICMA/street convention. With f coupons a year and yield y,
    Dirty = sum_k CF_k * (1 + y/f) ** -(w + k)
where w = ICMA fraction of the current period still to run (in periods) and k
counts the coupon dates that follow. Zero-coupon bonds compound annually on the
bond's own day count.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Tuple

from .daycount import DayCount, icma_fraction, year_fraction
from .termsheet import Bond, quasi_coupon_grid

Y_MIN_FACTOR = -0.5     # yields below -50% * f (per period) rejected
Y_MAX = 10.0            # 1000% annual


class PricingError(ValueError):
    pass


@dataclass(frozen=True)
class CashflowView:
    """Settlement-dependent view of the remaining cash flows of one bond."""
    bond_id: str
    settle: date
    comp_freq: int
    accrued: float
    times: Tuple[float, ...]          # discount exponents, in compounding periods
    amounts: Tuple[float, ...]
    pay_dates: Tuple[date, ...]
    ex_dividend: bool


def cashflow_view(bond: Bond, settle: date) -> CashflowView:
    if settle < bond.issue:
        raise PricingError(f"{bond.bond_id}: settlement {settle} before issue {bond.issue}")
    if settle >= bond.maturity:
        raise PricingError(f"{bond.bond_id}: settlement {settle} on/after maturity {bond.maturity}")

    if bond.freq == 0:
        if bond.day_count is DayCount.ACT_ACT_ICMA:
            grid = quasi_coupon_grid(bond.maturity, 1, bond.eom, settle)
            t = icma_fraction(settle, bond.maturity, grid, 1)
        else:
            t = year_fraction(bond.day_count, settle, bond.maturity)
        p = bond.periods[0]
        return CashflowView(bond.bond_id, settle, 1, 0.0, (t,), (bond.redemption_amount,),
                            (p.pay,), False)

    periods = bond.periods
    idx = next(i for i, p in enumerate(periods) if p.start <= settle < p.end)
    cur = periods[idx]
    f = bond.freq
    accrued = bond.face * bond.coupon * bond.accrual(cur.start, settle)
    w = icma_fraction(settle, cur.end, bond.notional_grid, f) * f

    ex_div = False
    if bond.ex_div_days > 0:
        ex_date = bond.calendar.add_business_days(cur.end, -bond.ex_div_days)
        if settle >= ex_date:
            ex_div = True
            accrued -= cur.coupon_amount   # negative accrued: buyer does not get next coupon

    times, amounts, pays = [], [], []
    last = len(periods) - 1
    for k, p in enumerate(periods[idx:]):
        amt = 0.0 if (k == 0 and ex_div) else p.coupon_amount
        if idx + k == last:
            amt += bond.redemption_amount
        if amt == 0.0:
            continue
        times.append(w + k)
        amounts.append(amt)
        pays.append(p.pay)
    return CashflowView(bond.bond_id, settle, f, accrued, tuple(times), tuple(amounts),
                        tuple(pays), ex_div)


def _check_yield(y: float, f: int) -> None:
    if not (Y_MIN_FACTOR * f < y <= Y_MAX):
        raise PricingError(f"yield {y} outside supported domain ({Y_MIN_FACTOR * f}, {Y_MAX}]")


def dirty_price(view: CashflowView, y: float) -> float:
    f = view.comp_freq
    _check_yield(y, f)
    base = 1.0 + y / f
    total = 0.0
    for t, a in zip(view.times, view.amounts):
        total += a * base ** (-t)
    return total


def clean_price(view: CashflowView, y: float) -> float:
    return dirty_price(view, y) - view.accrued


@dataclass(frozen=True)
class Analytics:
    bond_id: str
    ytm: float
    dirty: float
    clean: float
    accrued: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float   # (dP/P)/(dy/y) = -ModDur * y


def analytics(view: CashflowView, y: float) -> Analytics:
    f = view.comp_freq
    _check_yield(y, f)
    base = 1.0 + y / f
    pv_sum = t_sum = c_sum = 0.0
    for t, a in zip(view.times, view.amounts):
        pv = a * base ** (-t)
        pv_sum += pv
        t_sum += t * pv
        c_sum += t * (t + 1.0) * pv
    mac = t_sum / pv_sum / f
    mod = mac / base
    conv = c_sum / pv_sum / (f * f * base * base)
    return Analytics(view.bond_id, y, pv_sum, pv_sum - view.accrued, view.accrued,
                     mac, mod, conv, mod * pv_sum * 1e-4, -mod * y)


def yield_from_clean(view: CashflowView, clean: float, tol: float = 1e-13,
                     max_iter: int = 200) -> float:
    """Safeguarded Newton (falls back to bisection) on the monotone price/yield curve."""
    f = view.comp_freq
    target = clean + view.accrued
    if target <= 0:
        raise PricingError(f"{view.bond_id}: non-positive dirty price {target}")
    lo, hi = Y_MIN_FACTOR * f * 0.999, Y_MAX
    p_lo, p_hi = dirty_price(view, lo), dirty_price(view, hi)
    if not (p_hi <= target <= p_lo):
        raise PricingError(f"{view.bond_id}: price {clean} implies yield outside supported domain")
    y = 0.05
    for _ in range(max_iter):
        base = 1.0 + y / f
        p = dp = 0.0
        for t, a in zip(view.times, view.amounts):
            pv = a * base ** (-t)
            p += pv
            dp -= t * pv / (f * base)
        diff = p - target
        if abs(diff) <= tol * target:
            return y
        if diff > 0:
            lo = y          # price too high -> yield must rise
        else:
            hi = y
        step = diff / dp if dp != 0 else 0.0
        y_new = y - step
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) <= 1e-16:
            return y_new
        y = y_new
    raise PricingError(f"{view.bond_id}: yield solver did not converge")
