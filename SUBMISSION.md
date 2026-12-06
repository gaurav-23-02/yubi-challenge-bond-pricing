# Submission Header: Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
The engine prices thousands of bonds from their term sheets, deterministically and fast. It applies each bond's real conventions (day count, business-day roll, stubs, end-of-month, ex-dividend) and converts both ways between price and yield. It also outputs risk, Z-spread against a curve, and client-demand price elasticity for quoting.

## 2. Solution Approach
1. The user supplies term sheets, yield or clean-price quotes, trade prints and benchmark bonds.
2. Every row is validated. Rejects go to `errors.csv` with a reason, and an invalid tick never falls back to a stale quote.
3. Schedules are built once. Each tick is a single vectorised pass.
4. Outputs: price, yield, analytics, curve, Z-spread, demand-aware bid/offer, and an output SHA-256.

**Trade-offs:**
* float64, not Decimal: the pricing maths needs pow and log, and float64 is still bit-reproducible (§5).
* Python for date logic, NumPy for the hot path.
* ICMA street convention throughout; money-market treatment of the final period is out of scope.

## 3. User Interface
A CLI (`python -m bondengine demo|price|bench|generate`) that reads CSV and writes CSV/JSON, ready for batch pipelines.

## 4. System Architecture & Technical Approach
**Pricing:** Dirty = Σ CFₖ(1+y/f)^-(w+k), where w is the ICMA fraction of the current period still to run, so stubs are exact. Accrued uses the bond's own day count. Ex-dividend gives negative accrued and drops the next coupon. Duration, convexity, DV01 and yield elasticity (−D·y) are closed-form.

**Curve:** log-linear discount factors, bootstrapped one pillar per benchmark.

**Demand:** log-log OLS gives the elasticity e. The quote is P* = C·e/(1+e) (Lerner rule), clamped to ±50 bp.

**Data layout:** all cash flows sit in one flat CSR layout (`t`, `a`, `row`, `offsets`). A tick computes `exp(−t·log1p(y/f)[row])` and then `np.add.reduceat`. There's no padding, so cost tracks the real cash flows.

**Yield solver:** vectorised Newton, safeguarded by a per-bond bisection bracket. Price is strictly monotonic in yield, so it always converges, or returns NaN if no yield exists in (−50%·f, 1000%].

## 5. Invariants & Edge Conditions
95 tests, including property tests on seeds separate from the demo data:
* **Parity:** the vector engine matches the scalar reference to 1e-11 on every analytic (1,500 bonds).
* **Determinism:** bitwise-identical across runs, and bitwise-invariant to batch order and composition.
* **Day counts:** match ISDA/ICMA worked examples, including short and long stubs.
* **Identities:**
  * Par bonds price at 100 on coupon dates; dirty = clean + accrued.
  * Price is strictly decreasing and convex in yield.
  * Duration and convexity match finite differences.
  * Macaulay duration ≤ time to the last cash flow.
  * Yield round-trips to <1e-10.
* **Edges:**
  * Settlement on issue, the day before maturity, after maturity, or before issue.
  * Ex-dividend in the final period.
  * End-of-month February; weekend and holiday rolls.
  * Negative and extreme yields; impossible prices (≤0, ∞, NaN).
  * Duplicate IDs, unknown conventions, off-grid first coupon.
* **Curve:** the bootstrap reprices its inputs to 1e-12; Z-spreads round-trip.

## 6. Empirical Benchmarks
**Environment:** Python 3.13, NumPy 2.5.3, x86-64 Linux, single thread. 10,000 random bonds (seed 42), 485,012 cash flows, 200 yield ticks between 0% and 8%.

| Metric | Result |
|---|---|
| Price tick, 10k bonds | p50 1.8 ms, p99 3.4 ms (≈5.6 M prices/s) |
| Full analytics tick | 3.5 ms p50 |
| Yield solve, 10k bonds | 38 ms p50; max error 4.8e-12 |
| vs scalar reference | 17.9× price, 8.3× yield |
| Schedule build (one-off) | 3.4 s |

These are regenerated in `out/benchmark.json` on every run.

## 7. Trade-Offs & Scalability
* **Trade-offs:**
  * Pre-built views cost O(cash flows) memory but make ticks loop-free.
  * The CSR book must be rebuilt when term sheets change.
* **At 10× (100k bonds):**
  * A tick takes about 20 ms, using about 120 MB.
  * The bottleneck is the Python schedule build (~35 s).
* **Remediation:**
  * Cache views per (bond, settle) and rebuild only bonds crossing a coupon or ex-dividend date.
  * Use a process pool, or Rust/Numba, for the build.
  * Shard by bond ID; output stays identical because results don't depend on batch composition.
  * Compact the solver to unconverged rows.

## 8. AI Assistance Audit Log
**Tool used:** Claude (Anthropic), for scaffolding, maths review and tests. All output was reviewed and executed.

1. **Performance regression.** The first engine padded bonds into a dense N×M matrix (M = 592) and used `pow`. The benchmark showed it running at 0.8× scalar speed, because about 92% of the work was padding.
   *Fix:* CSR, `reduceat`, `exp`/`log1p`, giving 17.9×.
2. **Stale-quote bug.** An invalid latest tick was logged, but the bond was still priced from its earlier quote. The malformed-input end-to-end test caught it.
   *Fix:* a rejected tick now invalidates the bond.
3. **Wrong invariant.** A test bounded Macaulay duration by ACT/365 years to maturity, which legitimately fails for ACT/360 zero-coupon bonds.
   *Fix:* the bound is now time to the last cash flow, in the bond's own convention.
