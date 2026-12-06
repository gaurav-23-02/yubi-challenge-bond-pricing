"""Command-line entry point.

    python -m bondengine demo                 # generate -> price -> benchmark (end-to-end)
    python -m bondengine generate --out data  # seeded sample data
    python -m bondengine price --data data --out out
    python -m bondengine bench --n 10000
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import __version__
from .curve import bootstrap, z_spread
from .demand import estimate_elasticity, optimal_bid, optimal_offer
from .engine import BondBook
from .io import load_bonds, load_market, load_trades
from .pricing import PricingError, cashflow_view, yield_from_clean, dirty_price
from .synthetic import random_bond_rows, write_dataset
from .io import write_bonds

DEFAULT_SETTLE = "2026-12-08"
OUT_FIELDS = ["bond_id", "quote_type", "quote", "ytm", "clean", "dirty", "accrued",
              "macaulay_duration", "modified_duration", "convexity", "dv01",
              "yield_elasticity", "z_spread_bps", "ex_dividend"]


def cmd_generate(a) -> None:
    write_dataset(Path(a.out), a.n, date.fromisoformat(a.settle), a.seed)
    print(f"generated {a.n} bonds into {a.out}/ (seed={a.seed}, settle={a.settle})")


def cmd_price(a) -> dict:
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    settle = date.fromisoformat(a.settle)
    t0 = time.perf_counter()

    bonds, errors = load_bonds(data / "bonds.csv")
    quotes, qerr = load_market(data / "market.csv")
    errors.update(qerr)
    priced = [b for b in bonds if b.bond_id in quotes]
    for b in bonds:
        if b.bond_id not in quotes and b.bond_id not in errors:
            errors[b.bond_id] = "no market quote"
    book = BondBook.build(priced, settle)
    errors.update(book.errors)

    q = [quotes[i] for i in book.ids]
    is_yield = np.array([x.quote_type == "YIELD" for x in q])
    vals = np.array([x.value for x in q])
    y = np.where(is_yield, vals, np.nan)
    if (~is_yield).any():
        y[~is_yield] = book_yields_subset(book, ~is_yield, vals[~is_yield])
    good = np.isfinite(y) & (y > -0.5 * book.F) & (y <= 10.0)
    for i in np.flatnonzero(~good):
        errors[book.ids[i]] = f"quote {vals[i]} implies no yield in supported domain"
    y_safe = np.where(good, y, 0.05)
    res = book.analytics(y_safe)

    # curve from government benchmarks -> z-spreads
    zs = np.full(len(book), np.nan)
    curve = None
    if (data / "benchmarks.csv").exists():
        gov, _ = load_bonds(data / "benchmarks.csv")
        gq, _ = load_market(data / "benchmark_prices.csv")
        curve = bootstrap(gov, [gq[b.bond_id].value for b in gov], settle)
        by_id = {b.bond_id: b for b in priced}
        for i in np.flatnonzero(good):
            try:
                zs[i] = z_spread(cashflow_view(by_id[book.ids[i]], settle), curve,
                                 float(res["clean"][i])) * 1e4
            except PricingError as exc:
                errors[book.ids[i]] = str(exc)
        with open(out / "curve.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time_years", "zero_rate_cc"])
            for t, r in zip(curve.times, curve.rates):
                w.writerow([f"{t:.6f}", f"{r:.12f}"])

    with open(out / "prices.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(OUT_FIELDS)
        for i in np.flatnonzero(good):
            w.writerow([book.ids[i], q[i].quote_type, repr(float(vals[i]))] +
                       [repr(float(res[k][i])) for k in OUT_FIELDS[3:12]] +
                       [repr(float(zs[i])), bool(book.ex_div[i])])

    # demand elasticity -> quotes
    n_quotes = 0
    if (data / "trades.csv").exists():
        idx = {b: i for i, b in enumerate(book.ids)}
        with open(out / "quotes.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["bond_id", "fair_dirty", "elasticity", "std_error", "r2", "n",
                        "bid_dirty", "offer_dirty"])
            for bid, (ps, qs) in sorted(load_trades(data / "trades.csv").items()):
                if bid not in idx or not good[idx[bid]]:
                    continue
                try:
                    fit = estimate_elasticity(ps, qs)
                except ValueError as exc:
                    errors[bid] = f"elasticity: {exc}"
                    continue
                fair = float(res["dirty"][idx[bid]])
                w.writerow([bid, repr(fair), repr(fit.elasticity), repr(fit.std_error),
                            repr(fit.r_squared), fit.n,
                            repr(optimal_bid(fair, -fit.elasticity)),
                            repr(optimal_offer(fair, fit.elasticity))])
                n_quotes += 1

    with open(out / "errors.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "error"])
        for k in sorted(errors):
            w.writerow([k, errors[k]])

    digest = hashlib.sha256((out / "prices.csv").read_bytes()).hexdigest()
    summary = {
        "settle": a.settle, "bonds_loaded": len(bonds), "bonds_priced": int(good.sum()),
        "rejected": len(errors), "demand_quotes": n_quotes,
        "curve_pillars": len(curve.times) if curve else 0,
        "elapsed_s": round(time.perf_counter() - t0, 3), "prices_sha256": digest,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def book_yields_subset(book: BondBook, mask: np.ndarray, clean: np.ndarray) -> np.ndarray:
    return book.subset(mask).yields(clean)


def _pct(xs, p) -> float:
    return float(np.percentile(np.asarray(xs) * 1e3, p))


def cmd_bench(a) -> dict:
    from .io import load_bonds as _lb
    settle = date.fromisoformat(a.settle)
    tmp = Path(a.out)
    tmp.mkdir(parents=True, exist_ok=True)
    write_bonds(tmp / "bench_bonds.csv", random_bond_rows(a.n, settle, a.seed, prefix="X"))
    bonds, _ = _lb(tmp / "bench_bonds.csv")

    t0 = time.perf_counter()
    book = BondBook.build(bonds, settle)
    build_s = time.perf_counter() - t0
    rng = np.random.default_rng(a.seed)
    ticks = [rng.uniform(0.0, 0.08, len(book)) for _ in range(a.ticks)]

    price_lat = []
    for y in ticks:
        t = time.perf_counter()
        book.dirty(y)
        price_lat.append(time.perf_counter() - t)
    an_lat = []
    for y in ticks[:20]:
        t = time.perf_counter()
        book.analytics(y)
        an_lat.append(time.perf_counter() - t)
    cleans = [book.clean(y) for y in ticks[:10]]
    ytm_lat, max_err = [], 0.0
    for y, c in zip(ticks[:10], cleans):
        t = time.perf_counter()
        ys = book.yields(c)
        ytm_lat.append(time.perf_counter() - t)
        max_err = max(max_err, float(np.nanmax(np.abs(ys - y))))

    # scalar pure-Python reference on a sample, for speedup
    m = min(1000, len(book))
    views = [cashflow_view(b, settle) for b in bonds[:m] if b.bond_id not in book.errors][:m]
    t = time.perf_counter()
    for v, yy in zip(views, ticks[0]):
        dirty_price(v, float(yy))
    scalar_s = (time.perf_counter() - t) / len(views)
    t = time.perf_counter()
    for v, yy in zip(views[:200], cleans[0]):
        try:
            yield_from_clean(v, float(yy))
        except PricingError:
            pass
    scalar_y = (time.perf_counter() - t) / min(200, len(views))

    n = len(book)
    p50 = float(np.median(price_lat))
    res = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "platform": platform.platform()},
        "params": {"n_bonds": n, "total_cashflows": int(len(book.t)), "ticks": a.ticks,
                   "seed": a.seed, "settle": a.settle},
        "schedule_build_s": round(build_s, 4),
        "price_tick_ms": {"p50": _pct(price_lat, 50), "p95": _pct(price_lat, 95),
                          "p99": _pct(price_lat, 99)},
        "price_throughput_bonds_per_s": round(n / p50),
        "analytics_tick_ms_p50": _pct(an_lat, 50),
        "yield_solve_batch_ms": {"p50": _pct(ytm_lat, 50), "max": _pct(ytm_lat, 100)},
        "yield_roundtrip_max_abs_error": max_err,
        "scalar_price_us_per_bond": round(scalar_s * 1e6, 2),
        "scalar_yield_us_per_bond": round(scalar_y * 1e6, 2),
        "vector_price_us_per_bond": round(p50 / n * 1e6, 4),
        "speedup_price_vs_scalar": round(scalar_s / (p50 / n), 1),
        "speedup_yield_vs_scalar": round(scalar_y / (float(np.median(ytm_lat)) / n), 1),
    }
    (tmp / "benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


def cmd_demo(a) -> None:
    print(f"bondengine {__version__} - end-to-end demo")
    a.out_data = a.data
    write_dataset(Path(a.data), a.n, date.fromisoformat(a.settle), a.seed)
    print(f"[1/3] generated {a.n} bonds (seed={a.seed})")
    print("[2/3] pricing")
    cmd_price(a)
    print("[3/3] benchmark")
    a.n = a.bench_n
    cmd_bench(a)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bondengine")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, n_default):
        sp.add_argument("--settle", default=DEFAULT_SETTLE)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--n", type=int, default=n_default)

    g = sub.add_parser("generate"); common(g, 5000); g.add_argument("--out", default="data")
    pr = sub.add_parser("price"); pr.add_argument("--data", default="data")
    pr.add_argument("--out", default="out"); pr.add_argument("--settle", default=DEFAULT_SETTLE)
    b = sub.add_parser("bench"); common(b, 10000); b.add_argument("--out", default="out")
    b.add_argument("--ticks", type=int, default=200)
    d = sub.add_parser("demo"); common(d, 5000)
    d.add_argument("--data", default="data"); d.add_argument("--out", default="out")
    d.add_argument("--bench-n", type=int, default=10000); d.add_argument("--ticks", type=int, default=200)

    a = p.parse_args(argv)
    {"generate": cmd_generate, "price": cmd_price, "bench": cmd_bench, "demo": cmd_demo}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
