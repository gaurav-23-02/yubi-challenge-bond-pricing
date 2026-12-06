from datetime import date

import numpy as np
import pytest

from bondengine.curve import ZeroCurve, bootstrap, dirty_from_curve, z_spread
from bondengine.daycount import DayCount
from bondengine.demand import estimate_elasticity, optimal_bid, optimal_offer
from bondengine.pricing import cashflow_view, PricingError
from bondengine.termsheet import Bond, add_months
from bondengine.calendar import BusinessDayConvention as BDC

SETTLE = date(2026, 12, 8)


def gov(yrs, c):
    return Bond(f"G{yrs}", date(2026, 12, 7), add_months(SETTLE, 12 * yrs, False), c, 1,
                DayCount.ACT_ACT_ICMA, bdc=BDC.UNADJUSTED)


def test_curve_interpolation_and_extrapolation():
    c = ZeroCurve((1.0, 5.0), (0.03, 0.05))
    assert c.df(0.5) == pytest.approx(np.exp(-0.03 * 0.5))
    assert c.df(1.0) == pytest.approx(np.exp(-0.03))
    assert c.df(10.0) == pytest.approx(np.exp(-0.5))
    ts = np.linspace(0, 30, 300)
    assert (np.diff(c.df(ts)) < 0).all()


@pytest.mark.parametrize("bad", [((), ()), ((1.0, 1.0), (0.1, 0.1)), ((0.0,), (0.1,)),
                                 ((1.0,), (0.1, 0.2))])
def test_curve_validation(bad):
    with pytest.raises(ValueError):
        ZeroCurve(*bad)


def test_bootstrap_reprices_every_input_bond():
    bonds = [gov(y, c) for y, c in [(1, .03), (2, .032), (5, .035), (10, .04), (30, .045)]]
    prices = [99.5, 99.0, 98.0, 97.0, 95.0]
    curve = bootstrap(bonds, prices, SETTLE)
    for b, p in zip(bonds, prices):
        v = cashflow_view(b, SETTLE)
        assert dirty_from_curve(v, curve) == pytest.approx(p + v.accrued, rel=1e-12)


def test_bootstrap_rejects_non_extending_maturities():
    with pytest.raises(PricingError):
        bootstrap([gov(5, .03), gov(5, .04)], [100, 101], SETTLE)


def test_z_spread_roundtrip_and_sign():
    curve = ZeroCurve((1.0, 10.0), (0.03, 0.04))
    v = cashflow_view(gov(7, 0.05), SETTLE)
    for z in (-0.005, 0.0, 0.0123, 0.2):
        clean = dirty_from_curve(v, curve, z) - v.accrued
        assert z_spread(v, curve, clean) == pytest.approx(z, abs=1e-11)
    on_curve = dirty_from_curve(v, curve) - v.accrued
    assert z_spread(v, curve, on_curve - 1.0) > 0


def test_elasticity_recovered_exactly_from_noiseless_data():
    p = np.linspace(95, 105, 20)
    fit = estimate_elasticity(p, 1e6 * (p / 100) ** -2.5)
    assert fit.elasticity == pytest.approx(-2.5, abs=1e-12) and fit.r_squared == pytest.approx(1)


def test_elasticity_stderr_shrinks_with_sample_size():
    rng = np.random.default_rng(0)

    def se(n):
        p = 100 * (1 + rng.normal(0, 0.01, n))
        return estimate_elasticity(p, (p / 100) ** -3 * np.exp(rng.normal(0, 0.02, n))).std_error
    assert se(2000) < se(50)


@pytest.mark.parametrize("p,q", [([1, 2], [1, 2]), ([1, 1, 1], [1, 2, 3]), ([1, -2, 3], [1, 2, 3]),
                                 ([1, 2, 3], [1, 0, 3])])
def test_elasticity_bad_inputs(p, q):
    with pytest.raises(ValueError):
        estimate_elasticity(p, q)


def test_lerner_rule_and_risk_band():
    assert optimal_offer(100, -201) == pytest.approx(100 * 201 / 200)   # 50bp markup, inside band
    assert optimal_offer(100, -0.5) == pytest.approx(100.5)              # inelastic -> band
    for e in np.linspace(-50, -1.01, 30):
        assert 100 <= optimal_offer(100, e) <= 100.5
    for e in np.linspace(0.01, 50, 30):
        assert 99.5 <= optimal_bid(100, e) <= 100
    assert optimal_bid(100, 199) == pytest.approx(99.5)
