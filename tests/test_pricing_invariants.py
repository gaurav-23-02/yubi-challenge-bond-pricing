"""Core financial invariants of the scalar reference pricer.

Property tests use a seeded generator over randomly drawn term sheets and
yields (out-of-sample relative to the demo data: different seed).
"""
from datetime import date, timedelta

import numpy as np
import pytest

from bondengine.daycount import DayCount
from bondengine.io import load_bonds, write_bonds
from bondengine.pricing import (PricingError, analytics, cashflow_view, clean_price, dirty_price,
                                yield_from_clean)
from bondengine.synthetic import random_bond_rows
from bondengine.termsheet import Bond

SETTLE = date(2026, 12, 8)


def bond(**kw):
    base = dict(bond_id="T", issue=date(2020, 1, 15), maturity=date(2030, 1, 15), coupon=0.05,
                freq=2, day_count=DayCount.ACT_ACT_ICMA)
    base.update(kw)
    return Bond(**base)


@pytest.fixture(scope="module")
def random_bonds(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "b.csv"
    write_bonds(p, random_bond_rows(400, SETTLE, seed=2024))
    bonds, errs = load_bonds(p)
    assert not errs
    return bonds


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("dc", [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360, DayCount.THIRTY_E_360])
def test_par_bond_prices_at_par_on_coupon_date(freq, dc):
    b = bond(freq=freq, day_count=dc, issue=date(2020, 1, 15), maturity=date(2035, 1, 15))
    v = cashflow_view(b, date(2026, 1, 15))
    assert v.accrued == 0.0
    assert clean_price(v, 0.05) == pytest.approx(100.0, abs=1e-10)


def test_zero_coupon_closed_form():
    b = bond(freq=0, coupon=0.0, day_count=DayCount.ACT_365F, maturity=date(2031, 12, 8))
    v = cashflow_view(b, SETTLE)
    t = (date(2031, 12, 8) - SETTLE).days / 365
    assert dirty_price(v, 0.04) == pytest.approx(100 / 1.04 ** t, rel=1e-14)


def test_dirty_equals_clean_plus_accrued(random_bonds):
    for b in random_bonds[:100]:
        v = cashflow_view(b, SETTLE)
        assert dirty_price(v, 0.03) == pytest.approx(clean_price(v, 0.03) + v.accrued, abs=1e-12)


def test_price_yield_roundtrip_property(random_bonds):
    rng = np.random.default_rng(7)
    worst = 0.0
    for b in random_bonds:
        v = cashflow_view(b, SETTLE)
        y = float(rng.uniform(-0.02, 0.25))
        y2 = yield_from_clean(v, clean_price(v, y))
        worst = max(worst, abs(y2 - y))
    assert worst < 1e-10


def test_price_strictly_decreasing_and_convex_in_yield(random_bonds):
    ys = np.linspace(-0.03, 0.3, 34)
    for b in random_bonds[:150]:
        v = cashflow_view(b, SETTLE)
        p = np.array([dirty_price(v, float(y)) for y in ys])
        assert (np.diff(p) < 0).all()
        assert (p[:-2] + p[2:] - 2 * p[1:-1] > -1e-9).all()


def test_duration_and_convexity_match_finite_differences(random_bonds):
    h = 1e-5
    for b in random_bonds[:150]:
        v = cashflow_view(b, SETTLE)
        y = 0.045
        an = analytics(v, y)
        up, dn, mid = dirty_price(v, y + h), dirty_price(v, y - h), dirty_price(v, y)
        fd_mod = -(up - dn) / (2 * h) / mid
        fd_conv = (up + dn - 2 * mid) / (h * h) / mid
        assert an.modified_duration == pytest.approx(fd_mod, rel=1e-6)
        assert an.convexity == pytest.approx(fd_conv, rel=1e-3)
        assert an.dv01 == pytest.approx((dn - up) / 2 / h * 1e-4, rel=1e-6)
        # Macaulay duration never exceeds time to the final cash flow (bond's own time basis)
        assert 0 < an.macaulay_duration <= max(v.times) / v.comp_freq + 1e-12


def test_accrued_resets_on_coupon_date_and_grows_linearly_within_period():
    b = bond(day_count=DayCount.THIRTY_360)
    assert cashflow_view(b, date(2027, 1, 15)).accrued == 0.0
    a1 = cashflow_view(b, date(2027, 2, 15)).accrued
    a2 = cashflow_view(b, date(2027, 3, 15)).accrued
    assert a1 == pytest.approx(100 * 0.05 * 30 / 360)
    assert a2 == pytest.approx(2 * a1)


def test_dirty_price_continuous_across_coupon_date_except_coupon():
    b = bond()
    before = cashflow_view(b, date(2027, 1, 14))
    on = cashflow_view(b, date(2027, 1, 15))
    # dirty drops by ~ the coupon paid (2.5); clean price is (near-)continuous
    assert dirty_price(before, 0.05) - dirty_price(on, 0.05) == pytest.approx(2.5, abs=0.05)
    assert clean_price(before, 0.05) == pytest.approx(clean_price(on, 0.05), abs=0.01)


def test_ex_dividend_negative_accrued_and_continuous_clean():
    b = bond(ex_div_days=7)       # gilt-style
    cum = cashflow_view(b, date(2027, 1, 5))    # before ex-date (ex = 6-Jan-2027)
    ex = cashflow_view(b, date(2027, 1, 6))
    assert not cum.ex_dividend and ex.ex_dividend
    assert ex.accrued < 0
    assert len(ex.amounts) == len(cum.amounts) - 1
    assert clean_price(cum, 0.05) == pytest.approx(clean_price(ex, 0.05), abs=0.01)


def test_ex_dividend_on_final_period_keeps_redemption():
    b = bond(ex_div_days=7)
    v = cashflow_view(b, date(2030, 1, 10))
    assert v.ex_dividend and v.amounts == (100.0,)


@pytest.mark.parametrize("settle", [date(2019, 12, 31), date(2030, 1, 15), date(2031, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(PricingError):
        cashflow_view(bond(), settle)


def test_settle_on_issue_and_day_before_maturity():
    b = bond()
    assert cashflow_view(b, b.issue).accrued == 0.0
    v = cashflow_view(b, b.maturity - timedelta(days=1))
    assert len(v.amounts) == 1 and v.amounts[0] == pytest.approx(102.5)


@pytest.mark.parametrize("y", [-0.049, -0.01, 0.0, 0.5, 2.0, 9.99])
def test_extreme_but_valid_yields_roundtrip(y):
    v = cashflow_view(bond(), SETTLE)
    assert yield_from_clean(v, clean_price(v, y)) == pytest.approx(y, abs=1e-9)


@pytest.mark.parametrize("y", [-1.5, -1.0, 10.5, float("nan")])
def test_yield_outside_domain_rejected(y):
    with pytest.raises(PricingError):
        dirty_price(cashflow_view(bond(), SETTLE), y)


@pytest.mark.parametrize("clean", [-5.0, 0.0, 1e9])
def test_impossible_prices_rejected(clean):
    with pytest.raises(PricingError):
        yield_from_clean(cashflow_view(bond(), SETTLE), clean)


def test_zero_yield_price_is_sum_of_flows(random_bonds):
    for b in random_bonds[:100]:
        v = cashflow_view(b, SETTLE)
        assert dirty_price(v, 0.0) == pytest.approx(sum(v.amounts), rel=1e-14)
