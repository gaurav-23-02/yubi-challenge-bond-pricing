"""Vectorised engine == scalar reference; determinism; batch-composition invariance."""
import hashlib
from datetime import date

import numpy as np
import pytest

from bondengine.engine import BondBook
from bondengine.io import load_bonds, write_bonds
from bondengine.pricing import PricingError, analytics, cashflow_view
from bondengine.synthetic import random_bond_rows

SETTLE = date(2026, 12, 8)


@pytest.fixture(scope="module")
def bonds(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "b.csv"
    write_bonds(p, random_bond_rows(1500, SETTLE, seed=99))
    return load_bonds(p)[0]


@pytest.fixture(scope="module")
def ylds(bonds):
    return np.random.default_rng(3).uniform(-0.01, 0.15, len(bonds))


def test_numerical_parity_with_scalar_reference(bonds, ylds):
    book = BondBook.build(bonds, SETTLE)
    res = book.analytics(ylds)
    for i, b in enumerate(bonds):
        ref = analytics(cashflow_view(b, SETTLE), float(ylds[i]))
        for k in ("dirty", "clean", "accrued", "macaulay_duration", "modified_duration",
                  "convexity", "dv01"):
            assert res[k][i] == pytest.approx(getattr(ref, k), rel=1e-11, abs=1e-11), (b.bond_id, k)


def test_vector_yield_roundtrip(bonds, ylds):
    book = BondBook.build(bonds, SETTLE)
    y = book.yields(book.clean(ylds))
    assert np.isfinite(y).all()
    assert np.max(np.abs(y - ylds)) < 1e-10


def test_bitwise_determinism_across_runs(bonds, ylds):
    def run():
        book = BondBook.build(bonds, SETTLE)
        r = book.analytics(ylds)
        return hashlib.sha256(b"".join(r[k].tobytes() for k in sorted(r))).hexdigest()
    assert run() == run()


def test_batch_order_and_composition_invariance(bonds, ylds):
    full = BondBook.build(bonds, SETTLE).dirty(ylds)
    perm = np.random.default_rng(5).permutation(len(bonds))
    shuffled = BondBook.build([bonds[i] for i in perm], SETTLE).dirty(ylds[perm])
    assert np.array_equal(shuffled, full[perm])            # bitwise, not approx
    single = BondBook.build([bonds[17]], SETTLE).dirty(ylds[17:18])
    assert single[0] == full[17]


def test_subset_matches_full(bonds, ylds):
    book = BondBook.build(bonds, SETTLE)
    mask = np.arange(len(book)) % 3 == 0
    assert np.array_equal(book.subset(mask).dirty(ylds[mask]), book.dirty(ylds)[mask])


def test_unpriceable_quotes_yield_nan_not_garbage(bonds):
    book = BondBook.build(bonds[:10], SETTLE)
    clean = np.array([-1.0, 0.0, np.inf, np.nan] + [90.0] * 6)
    y = book.yields(clean)
    assert np.isnan(y[:4]).all() and np.isfinite(y[4:]).all()


def test_out_of_domain_yield_rejected(bonds):
    book = BondBook.build(bonds[:5], SETTLE)
    with pytest.raises(PricingError):
        book.dirty(np.array([0.01, 0.02, -5.0, 0.03, 0.04]))


def test_matured_bonds_reported_not_priced(bonds):
    late = date(2080, 1, 1)
    book = BondBook.build(bonds[:50], late)
    assert len(book) + len(book.errors) == 50
    assert all("maturity" in e for e in book.errors.values())


def test_empty_book():
    book = BondBook.build([], SETTLE)
    assert len(book) == 0 and book.dirty(np.zeros(0)).shape == (0,)
