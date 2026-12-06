"""Day-count conventions.

All functions are pure and deterministic: they take ``datetime.date`` objects and
return a year fraction as a Python float. Integer day arithmetic is done exactly;
the only floating-point operation is the final division.

References: ISDA 2006 Definitions s4.16; ICMA Rule 251.
"""
from __future__ import annotations

import calendar as _cal
from datetime import date
from enum import Enum
from typing import Sequence


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360 = "30/360"          # ISDA 30/360 "Bond Basis"
    THIRTY_E_360 = "30E/360"       # Eurobond basis
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, s: str) -> "DayCount":
        key = s.strip().upper().replace(" ", "")
        aliases = {
            "ACT/360": cls.ACT_360, "A360": cls.ACT_360,
            "ACT/365F": cls.ACT_365F, "ACT/365": cls.ACT_365F, "A365F": cls.ACT_365F,
            "30/360": cls.THIRTY_360, "30/360BB": cls.THIRTY_360, "BONDBASIS": cls.THIRTY_360,
            "30E/360": cls.THIRTY_E_360, "EUROBOND": cls.THIRTY_E_360,
            "ACT/ACT-ISDA": cls.ACT_ACT_ISDA, "ACT/ACTISDA": cls.ACT_ACT_ISDA,
            "ACT/ACT-ICMA": cls.ACT_ACT_ICMA, "ACT/ACT": cls.ACT_ACT_ICMA,
            "ACT/ACTICMA": cls.ACT_ACT_ICMA, "ACT/ACT-ISMA": cls.ACT_ACT_ICMA,
        }
        if key not in aliases:
            raise ValueError(f"Unknown day count convention: {s!r}")
        return aliases[key]


def _days(d1: date, d2: date) -> int:
    return (d2 - d1).days


def thirty_360_bond_basis(d1: date, d2: date) -> float:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    return (360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)) / 360.0


def thirty_e_360(d1: date, d2: date) -> float:
    dd1 = min(d1.day, 30)
    dd2 = min(d2.day, 30)
    return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)) / 360.0


def act_act_isda(d1: date, d2: date) -> float:
    if d2 < d1:
        return -act_act_isda(d2, d1)
    if d1.year == d2.year:
        return _days(d1, d2) / (366.0 if _cal.isleap(d1.year) else 365.0)
    # split across calendar-year boundaries
    end_y1 = date(d1.year + 1, 1, 1)
    start_y2 = date(d2.year, 1, 1)
    frac = _days(d1, end_y1) / (366.0 if _cal.isleap(d1.year) else 365.0)
    frac += float(d2.year - d1.year - 1)
    frac += _days(start_y2, d2) / (366.0 if _cal.isleap(d2.year) else 365.0)
    return frac


def icma_fraction(d1: date, d2: date, notional: Sequence[date], freq: int) -> float:
    """ACT/ACT ICMA year fraction between d1 and d2.

    ``notional`` is the ascending grid of (quasi-)coupon dates that covers
    [d1, d2]. Each notional period contributes overlap_days / (freq * period_days),
    so a regular full period is exactly 1/freq and short/long stubs are handled
    uniformly (ICMA Rule 251).
    """
    if d2 < d1:
        return -icma_fraction(d2, d1, notional, freq)
    if d1 == d2:
        return 0.0
    if not notional or notional[0] > d1 or notional[-1] < d2:
        raise ValueError("notional grid does not cover the accrual interval")
    total = 0.0
    for a, b in zip(notional[:-1], notional[1:]):
        lo = max(a, d1)
        hi = min(b, d2)
        if hi > lo:
            total += _days(lo, hi) / (freq * _days(a, b))
    return total


def year_fraction(dc: DayCount, d1: date, d2: date,
                  notional: Sequence[date] | None = None, freq: int | None = None) -> float:
    if dc is DayCount.ACT_360:
        return _days(d1, d2) / 360.0
    if dc is DayCount.ACT_365F:
        return _days(d1, d2) / 365.0
    if dc is DayCount.THIRTY_360:
        return thirty_360_bond_basis(d1, d2)
    if dc is DayCount.THIRTY_E_360:
        return thirty_e_360(d1, d2)
    if dc is DayCount.ACT_ACT_ISDA:
        return act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if notional is None or not freq:
            raise ValueError("ACT/ACT-ICMA needs a notional coupon grid and frequency")
        return icma_fraction(d1, d2, notional, freq)
    raise ValueError(f"Unsupported day count {dc}")
