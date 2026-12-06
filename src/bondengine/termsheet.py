"""Term sheet model and coupon schedule generation.

The schedule is a pure function of the term sheet (no market data), so it is
computed once and cached; repricing on every market tick never regenerates dates.
"""
from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from typing import List, Optional, Tuple

from .calendar import WEEKENDS_ONLY, BusinessDayConvention, Calendar
from .daycount import DayCount, year_fraction

VALID_FREQUENCIES = (0, 1, 2, 4, 12)


def _is_month_end(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


def add_months(anchor: date, months: int, eom: bool) -> date:
    """Shift ``anchor`` by ``months``; always computed from the anchor (no drift)."""
    total = anchor.year * 12 + (anchor.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    last = _cal.monthrange(y, m)[1]
    if eom and _is_month_end(anchor):
        return date(y, m, last)
    return date(y, m, min(anchor.day, last))


def quasi_coupon_grid(maturity: date, freq: int, eom: bool, cover_from: date) -> List[date]:
    """Ascending regular grid rolled backward from maturity, with grid[0] <= cover_from."""
    step = 12 // freq
    out = [maturity]
    k = 1
    while out[-1] > cover_from:
        out.append(add_months(maturity, -k * step, eom))
        k += 1
    out.reverse()
    return out


@dataclass(frozen=True)
class Period:
    start: date            # unadjusted accrual start
    end: date              # unadjusted accrual end (coupon date)
    pay: date              # business-day adjusted payment date
    accrual_fraction: float
    coupon_amount: float


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue: date
    maturity: date
    coupon: float                      # annual rate as decimal, e.g. 0.045
    freq: int                          # coupons per year; 0 = zero coupon
    day_count: DayCount
    face: float = 100.0
    redemption: float = 100.0          # % of face repaid at maturity
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    eom: bool = True
    ex_div_days: int = 0               # business days before coupon (e.g. 7 for UK gilts)
    first_coupon: Optional[date] = None
    calendar: Calendar = field(default=WEEKENDS_ONLY, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.freq not in VALID_FREQUENCIES:
            raise ValueError(f"{self.bond_id}: frequency must be one of {VALID_FREQUENCIES}")
        if not self.maturity > self.issue:
            raise ValueError(f"{self.bond_id}: maturity must be after issue")
        if self.coupon < 0 or self.coupon > 1:
            raise ValueError(f"{self.bond_id}: coupon must be in [0, 1]")
        if self.freq == 0 and self.coupon != 0:
            raise ValueError(f"{self.bond_id}: zero-coupon bond cannot carry a coupon")
        if self.face <= 0 or self.redemption <= 0:
            raise ValueError(f"{self.bond_id}: face and redemption must be positive")
        if self.ex_div_days < 0:
            raise ValueError(f"{self.bond_id}: ex_div_days must be >= 0")
        if self.first_coupon is not None and not (self.issue < self.first_coupon <= self.maturity):
            raise ValueError(f"{self.bond_id}: first_coupon must lie in (issue, maturity]")

    # ---- schedule (cached; term-sheet only) ----
    @cached_property
    def notional_grid(self) -> Tuple[date, ...]:
        f = self.freq or 1
        return tuple(quasi_coupon_grid(self.maturity, f, self.eom, self.issue))

    @cached_property
    def periods(self) -> Tuple[Period, ...]:
        if self.freq == 0:
            return (Period(self.issue, self.maturity,
                           self.calendar.adjust(self.maturity, self.bdc), 0.0, 0.0),)
        grid = self.notional_grid
        ends = [d for d in grid if d > self.issue]
        if self.first_coupon is not None:
            if self.first_coupon not in grid:
                raise ValueError(f"{self.bond_id}: first_coupon is not on the regular coupon grid")
            ends = [d for d in ends if d >= self.first_coupon]
        starts = [self.issue] + ends[:-1]
        out = []
        for s, e in zip(starts, ends):
            frac = self.accrual(s, e)
            out.append(Period(s, e, self.calendar.adjust(e, self.bdc), frac,
                              self.face * self.coupon * frac))
        return tuple(out)

    def accrual(self, d1: date, d2: date) -> float:
        return year_fraction(self.day_count, d1, d2, self.notional_grid, self.freq or 1)

    @property
    def redemption_amount(self) -> float:
        return self.face * self.redemption / 100.0
