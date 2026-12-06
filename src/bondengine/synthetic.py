"""Seeded synthetic data generator (sample + out-of-sample + stress workloads).

Nothing in the engine reads this module: it only produces CSV inputs, so the
pricing code cannot be tuned to the data.
"""
from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path
from typing import List

import numpy as np

from .daycount import DayCount
from .io import write_bonds
from .termsheet import add_months

DAY_COUNTS = [d.value for d in DayCount]
FREQS = [1, 2, 4, 12, 0]
FREQ_P = [0.25, 0.45, 0.15, 0.05, 0.10]


def nelson_siegel(t: float, b0=0.042, b1=-0.012, b2=0.01, tau=2.5) -> float:
    if t <= 0:
        return b0 + b1
    x = t / tau
    g = (1 - math.exp(-x)) / x
    return b0 + b1 * g + b2 * (g - math.exp(-x))


def random_bond_rows(n: int, settle: date, seed: int, prefix: str = "B") -> List[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        freq = int(rng.choice(FREQS, p=FREQ_P))
        age_days = int(rng.integers(0, 15 * 365))
        issue = settle - timedelta(days=age_days)
        tenor_m = int(rng.integers(6, 50 * 12))
        maturity = add_months(issue, tenor_m, eom=False)
        if maturity <= settle + timedelta(days=3):
            maturity = add_months(settle, int(rng.integers(3, 30 * 12)), eom=False)
        coupon = 0.0 if freq == 0 else round(float(rng.integers(0, 81)) / 8 / 100, 6)
        rows.append({
            "bond_id": f"{prefix}{i:06d}",
            "issue": issue.isoformat(),
            "maturity": maturity.isoformat(),
            "coupon": coupon,
            "freq": freq,
            "day_count": str(rng.choice(DAY_COUNTS)),
            "face": 100,
            "redemption": 100,
            "bdc": str(rng.choice(["MF", "F", "P", "UNADJUSTED"])),
            "eom": int(rng.integers(0, 2)),
            "ex_div_days": int(rng.choice([0, 0, 0, 7])),
            "first_coupon": "",
        })
    return rows


def benchmark_rows(settle: date) -> List[dict]:
    """Annual-coupon government-style bonds used to bootstrap the curve."""
    rows = []
    for k, yrs in enumerate([1, 2, 3, 5, 7, 10, 15, 20, 30]):
        mat = add_months(settle, 12 * yrs, eom=False)
        c = round(nelson_siegel(yrs) * 8 * 100) / 8 / 100
        rows.append({"bond_id": f"GOV{yrs:02d}Y", "issue": (settle - timedelta(days=1)).isoformat(),
                     "maturity": mat.isoformat(), "coupon": c, "freq": 1,
                     "day_count": "ACT/ACT-ICMA", "face": 100, "redemption": 100,
                     "bdc": "UNADJUSTED", "eom": 0, "ex_div_days": 0, "first_coupon": ""})
    return rows


def write_dataset(out: Path, n: int, settle: date, seed: int) -> None:
    """Writes bonds.csv, market.csv, trades.csv, benchmarks.csv, benchmark_prices.csv."""
    from .engine import BondBook
    from .io import load_bonds

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    write_bonds(out / "bonds.csv", random_bond_rows(n, settle, seed))
    bonds, _ = load_bonds(out / "bonds.csv")
    book = BondBook.build(bonds, settle)
    # "true" yields: curve + credit spread; half quoted as yield, half as clean price
    mats = {b.bond_id: (b.maturity - settle).days / 365.0 for b in bonds}
    y_true = np.array([nelson_siegel(mats[i]) for i in book.ids]) + rng.uniform(0.0, 0.03, len(book))
    clean = book.clean(y_true)
    with open(out / "market.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "quote_type", "value"])
        for i, bid in enumerate(book.ids):
            if i % 2 == 0:
                w.writerow([bid, "YIELD", f"{y_true[i]:.10f}"])
            else:
                w.writerow([bid, "CLEAN", f"{clean[i]:.10f}"])
    # trade prints for 5% of bonds: constant-elasticity demand with noise
    with open(out / "trades.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "price", "quantity"])
        for i in range(0, len(book), 20):
            e = rng.uniform(-6.0, -0.5)
            p0 = float(clean[i] + book.accrued[i])
            for _ in range(25):
                p = p0 * (1 + rng.normal(0, 0.004))
                q = 1e6 * (p / p0) ** e * math.exp(rng.normal(0, 0.02))
                w.writerow([book.ids[i], f"{p:.8f}", f"{q:.2f}"])
    # government benchmarks priced off the Nelson-Siegel curve (par-ish)
    write_bonds(out / "benchmarks.csv", benchmark_rows(settle))
    gov, _ = load_bonds(out / "benchmarks.csv")
    gb = BondBook.build(gov, settle)
    gy = np.array([nelson_siegel((b.maturity - settle).days / 365.0) for b in gov])
    with open(out / "benchmark_prices.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "quote_type", "value"])
        for bid, c in zip(gb.ids, gb.clean(gy)):
            w.writerow([bid, "CLEAN", f"{c:.10f}"])
