from datetime import date

import pytest

from bondengine.calendar import BusinessDayConvention as BDC, Calendar
from bondengine.daycount import DayCount
from bondengine.termsheet import Bond, add_months


def bond(**kw):
    base = dict(bond_id="T", issue=date(2020, 1, 15), maturity=date(2025, 1, 15), coupon=0.05,
                freq=2, day_count=DayCount.ACT_ACT_ICMA)
    base.update(kw)
    return Bond(**base)


def test_add_months_eom_and_no_drift():
    assert add_months(date(2024, 1, 31), 1, eom=False) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 1, eom=True) == date(2024, 3, 31)
    assert add_months(date(2024, 2, 29), 1, eom=False) == date(2024, 3, 29)
    # always from the anchor: Aug-31 rolled back 6 months twice stays on the 31st
    assert add_months(date(2025, 8, 31), -12, eom=False) == date(2024, 8, 31)


def test_regular_schedule_contiguous_and_complete():
    b = bond()
    ps = b.periods
    assert len(ps) == 10
    assert ps[0].start == b.issue and ps[-1].end == b.maturity
    for p, q in zip(ps, ps[1:]):
        assert p.end == q.start
    assert all(p.accrual_fraction == 0.5 for p in ps)
    assert all(p.coupon_amount == 2.5 for p in ps)


def test_short_front_stub():
    b = bond(issue=date(2020, 3, 1))
    first = b.periods[0]
    assert first.start == date(2020, 3, 1) and first.end == date(2020, 7, 15)
    assert 0 < first.accrual_fraction < 0.5


def test_long_front_stub_with_first_coupon():
    b = bond(issue=date(2020, 3, 1), first_coupon=date(2021, 1, 15))
    first = b.periods[0]
    assert first.end == date(2021, 1, 15)
    assert 0.5 < first.accrual_fraction < 1.0


def test_first_coupon_off_grid_rejected():
    with pytest.raises(ValueError):
        _ = bond(first_coupon=date(2020, 8, 1)).periods


def test_eom_bond_stays_on_month_end():
    b = bond(issue=date(2020, 2, 29), maturity=date(2023, 8, 31), freq=2, eom=True)
    assert all(p.end.day in (28, 29, 31) for p in b.periods)
    assert date(2023, 2, 28) in [p.end for p in b.periods]


def test_payment_dates_adjusted_accrual_unadjusted():
    # 15-Jun-2024 is a Saturday
    b = bond(issue=date(2023, 12, 15), maturity=date(2024, 12, 15), bdc=BDC.FOLLOWING)
    p = b.periods[0]
    assert p.end == date(2024, 6, 15) and p.pay == date(2024, 6, 17)


def test_modified_following_does_not_cross_month():
    cal = Calendar()
    assert cal.adjust(date(2024, 8, 31), BDC.MODIFIED_FOLLOWING) == date(2024, 8, 30)
    assert cal.adjust(date(2024, 8, 31), BDC.FOLLOWING) == date(2024, 9, 2)
    assert cal.adjust(date(2024, 9, 1), BDC.PRECEDING) == date(2024, 8, 30)


def test_holiday_calendar_business_days():
    cal = Calendar.from_holidays("X", [date(2024, 12, 25), date(2024, 12, 26)])
    assert cal.add_business_days(date(2024, 12, 24), 1) == date(2024, 12, 27)
    assert cal.add_business_days(date(2024, 12, 27), -1) == date(2024, 12, 24)


@pytest.mark.parametrize("kw", [
    dict(freq=3), dict(maturity=date(2019, 1, 1)), dict(coupon=-0.01),
    dict(freq=0), dict(face=0), dict(ex_div_days=-1),
])
def test_invalid_term_sheets_rejected(kw):
    with pytest.raises(ValueError):
        bond(**kw)


def test_zero_coupon_schedule():
    b = bond(freq=0, coupon=0.0)
    assert len(b.periods) == 1 and b.periods[0].coupon_amount == 0.0
