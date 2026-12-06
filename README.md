# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

A deterministic, vectorised fixed-income pricing engine. It works from term sheets: it generates the coupon schedule and applies the day-count, business-day, stub and ex-dividend conventions. It then converts between clean price, dirty price and yield, and computes risk analytics, curve bootstrapping, Z-spreads and demand-elasticity-aware quoting.

## Run it (one command)

```bash
make run            # docker build (runs full test suite) + end-to-end demo
```

Without Docker (Python 3.11+, `pip install -r requirements.lock`):

```bash
make local          # tests + demo
make test           # 95 tests: unit, edge-case, property, parity, determinism
make bench          # benchmark only (10,000 bonds)
```

The demo runs in about 10 s on a laptop-class CPU, well inside the 3-minute limit. It does the following:

1. **Generate** seeded sample data in `data/`: 5,000 random term sheets, a mix of yield and price quotes, trade prints and 9 government benchmarks.
2. **Price** them, writing to `out/`:
   * `prices.csv` (YTM, clean/dirty/accrued, Macaulay/modified duration, convexity, DV01, yield elasticity, Z-spread)
   * `curve.csv` (bootstrapped zero curve)
   * `quotes.csv` (demand-aware bid/offer)
   * `errors.csv` (every rejected input, with its reason)
   * `summary.json` (including a SHA-256 of the outputs, for determinism checks)
3. **Benchmark**: writes `out/benchmark.json` (latency percentiles, throughput, speed-up over the scalar reference).

Use your own data with `python -m bondengine price --data <dir> --out <dir> --settle YYYY-MM-DD`.

## Execution flow

```
bonds.csv ──► io.load_bonds ──► Bond (validated term sheet)
                                   │  cached: notional grid, periods, accrual fractions
                                   ▼
settle date ──────────────► pricing.cashflow_view   (scalar reference; ex-div, stubs, accrued)
                                   ▼
                            engine.BondBook.build   (pack all bonds into flat CSR arrays)
market.csv ──► quotes ──►   BondBook.yields / analytics   (one NumPy pass per tick)
benchmarks ──► curve.bootstrap ──► curve.z_spread
trades.csv ──► demand.estimate_elasticity ──► optimal_bid / optimal_offer
```

## Layout

| Path | Purpose |
|---|---|
| `src/bondengine/daycount.py` | ACT/360, ACT/365F, 30/360 Bond Basis, 30E/360, ACT/ACT-ISDA, ACT/ACT-ICMA (with stubs) |
| `src/bondengine/calendar.py` | Business-day calendars; Following, Modified Following, Preceding, Unadjusted |
| `src/bondengine/termsheet.py` | Term sheet validation and coupon schedule (backward roll, EOM, short and long first stubs) |
| `src/bondengine/pricing.py` | Scalar reference pricer: the readable specification of the maths |
| `src/bondengine/engine.py` | Vectorised batch engine (CSR layout, safeguarded Newton yield solver) |
| `src/bondengine/curve.py` | Zero curve, curve pricing, Z-spread, sequential bootstrap |
| `src/bondengine/demand.py` | Price-elasticity-of-demand estimation and Lerner-rule quoting |
| `src/bondengine/io.py`, `cli.py`, `synthetic.py` | CSV I/O, CLI, seeded data generator |
| `tests/` | Invariant suite (see SUBMISSION.md §5) |

## Input formats

* `bonds.csv`: `bond_id,issue,maturity,coupon,freq,day_count,face,redemption,bdc,eom,ex_div_days,first_coupon`
  * `coupon` is a decimal (0.045 = 4.5%).
  * `freq` is 0 (zero coupon), 1, 2, 4 or 12.
  * `ex_div_days` is in business days.
* `market.csv`: `bond_id,quote_type,value`. `quote_type` is `YIELD` or `CLEAN`. If a bond has more than one row, the last valid row wins. If the last row is invalid, the bond is rejected rather than priced off a stale quote.
* `trades.csv`: `bond_id,price,quantity`
* `benchmarks.csv` + `benchmark_prices.csv`: same schemas, used for the curve bootstrap.
