"""Day-count conventions against published ISDA / ICMA worked examples."""
from datetime import date

import pytest

from bondengine.daycount import (DayCount, act_act_isda, icma_fraction, thirty_360_bond_basis,
                                 thirty_e_360, year_fraction)
from bondengine.termsheet import quasi_coupon_grid


def test_act_act_isda_example():
    # ISDA "EMU and Market Conventions" example: 1-Nov-2003 -> 1-May-2004
    assert act_act_isda(date(2003, 11, 1), date(2004, 5, 1)) == pytest.approx(
        61 / 365 + 121 / 366, abs=1e-15)


def test_act_act_icma_regular_period_is_exactly_one_over_f():
    grid = [date(2003, 11, 1), date(2004, 5, 1)]
    assert icma_fraction(date(2003, 11, 1), date(2004, 5, 1), grid, 2) == 0.5


def test_act_act_icma_short_first_stub():
    # ISDA example: 1-Feb-1999 -> 1-Jul-1999, annual, reference period 1-Jul-1998 -> 1-Jul-1999
    grid = quasi_coupon_grid(date(1999, 7, 1), 1, False, date(1999, 2, 1))
    assert icma_fraction(date(1999, 2, 1), date(1999, 7, 1), grid, 1) == pytest.approx(150 / 365)


def test_act_act_icma_long_first_stub():
    # ISDA example: 15-Aug-2002 -> 15-Jul-2003, semi-annual: 153/(2*184) + 181/(2*181)
    grid = quasi_coupon_grid(date(2003, 7, 15), 2, False, date(2002, 8, 15))
    got = icma_fraction(date(2002, 8, 15), date(2003, 7, 15), grid, 2)
    assert got == pytest.approx(153 / 368 + 0.5, abs=1e-15)


@pytest.mark.parametrize("d1,d2,bb,eb", [
    (date(2007, 1, 15), date(2007, 1, 30), 15, 15),
    (date(2007, 1, 15), date(2007, 2, 15), 30, 30),
    (date(2007, 2, 28), date(2007, 3, 31), 33, 32),   # D2=31 kept in bond basis since D1<30
    (date(2007, 1, 31), date(2007, 3, 31), 60, 60),
    (date(2006, 8, 31), date(2007, 2, 28), 178, 178),
    (date(2007, 3, 30), date(2007, 3, 31), 0, 0),
])
def test_thirty_360_variants(d1, d2, bb, eb):
    assert thirty_360_bond_basis(d1, d2) * 360 == pytest.approx(bb)
    assert thirty_e_360(d1, d2) * 360 == pytest.approx(eb)


def test_act_fixed():
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction(DayCount.ACT_360, d1, d2) == 366 / 360
    assert year_fraction(DayCount.ACT_365F, d1, d2) == 366 / 365
    assert year_fraction(DayCount.ACT_ACT_ISDA, d1, d2) == 1.0


def test_additivity_isda():
    a, b, c = date(2023, 3, 10), date(2024, 2, 29), date(2026, 7, 4)
    assert act_act_isda(a, b) + act_act_isda(b, c) == pytest.approx(act_act_isda(a, c), abs=1e-14)


def test_icma_requires_grid():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 1), date(2024, 6, 1))


def test_parse_aliases_and_rejects_unknown():
    assert DayCount.parse("act/act") is DayCount.ACT_ACT_ICMA
    assert DayCount.parse("30/360") is DayCount.THIRTY_360
    with pytest.raises(ValueError):
        DayCount.parse("BUS/252")
