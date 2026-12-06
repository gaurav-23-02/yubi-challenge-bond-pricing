"""Vectorised, deterministic batch pricing engine.

Design
------
* Term-sheet work (schedules, accrual fractions, ex-div logic) is done once per
  (bond, settlement date) in ``BondBook.build``.
* Cash flows of all bonds are packed into one flat, ragged (CSR) layout:
  ``t`` (discount exponents), ``a`` (amounts), ``row`` (owning bond) and
  ``offsets`` (first flow of each bond). A 50y monthly bond and a 1y annual
  bond cost exactly their own number of flows - no padding.
* A market tick is pure array arithmetic:
      disc = exp(-t * log1p(y/f)[row]);  P = add.reduceat(a * disc, offsets)
  ``exp``/``log1p`` replace ``pow`` (2-3x cheaper and more accurate near y=0).
* Determinism: no randomness and no threads; ``reduceat`` sums each bond's
  flows sequentially in a fixed order, so a bond's price does not depend on
  what else is in the batch or on batch ordering (verified by tests).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Sequence

import numpy as np

from .pricing import Y_MAX, Y_MIN_FACTOR, PricingError, cashflow_view
from .termsheet import Bond


@dataclass
class BondBook:
    ids: List[str]
    settle: date
    t: np.ndarray         # (K,) exponents in compounding periods, all bonds concatenated
    a: np.ndarray         # (K,) amounts
    row: np.ndarray       # (K,) owning bond index
    offsets: np.ndarray   # (N,) start of each bond's flows in t/a
    F: np.ndarray         # (N,) compounding frequency
    accrued: np.ndarray   # (N,)
    ex_div: np.ndarray    # (N,) bool
    errors: Dict[str, str]

    @classmethod
    def build(cls, bonds: Sequence[Bond], settle: date) -> "BondBook":
        views, errors = [], {}
        for b in bonds:
            try:
                views.append(cashflow_view(b, settle))
            except (PricingError, ValueError) as exc:
                errors[b.bond_id] = str(exc)
        counts = np.array([len(v.times) for v in views], dtype=np.int64)
        offsets = np.zeros(len(views), dtype=np.int64)
        if len(views):
            offsets[1:] = np.cumsum(counts)[:-1]
        t = np.fromiter((x for v in views for x in v.times), dtype=float, count=int(counts.sum()))
        a = np.fromiter((x for v in views for x in v.amounts), dtype=float, count=int(counts.sum()))
        return cls(
            ids=[v.bond_id for v in views], settle=settle, t=t, a=a,
            row=np.repeat(np.arange(len(views)), counts), offsets=offsets,
            F=np.array([v.comp_freq for v in views], dtype=float),
            accrued=np.array([v.accrued for v in views], dtype=float),
            ex_div=np.array([v.ex_dividend for v in views], dtype=bool),
            errors=errors,
        )

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, mask: np.ndarray) -> "BondBook":
        keep = np.flatnonzero(mask)
        counts = np.diff(np.append(self.offsets, len(self.t)))[keep]
        flow_mask = mask[self.row]
        offsets = np.zeros(len(keep), dtype=np.int64)
        if len(keep):
            offsets[1:] = np.cumsum(counts)[:-1]
        return BondBook([self.ids[i] for i in keep], self.settle, self.t[flow_mask],
                        self.a[flow_mask], np.repeat(np.arange(len(keep)), counts), offsets,
                        self.F[keep], self.accrued[keep], self.ex_div[keep], {})

    # ------------------------------------------------------------------ helpers
    def _check(self, y: np.ndarray) -> None:
        bad = ~((y > Y_MIN_FACTOR * self.F) & (y <= Y_MAX))
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise PricingError(f"{self.ids[i]}: yield {y[i]} outside supported domain")

    def _sum(self, x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x, self.offsets) if len(self) else np.zeros(0)

    def _pv(self, y: np.ndarray) -> np.ndarray:
        lb = np.log1p(y / self.F)                 # log(1 + y/f) per bond
        return self.a * np.exp(-self.t * lb[self.row])

    # ------------------------------------------------------------------ prices
    def dirty(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        self._check(y)
        return self._sum(self._pv(y))

    def clean(self, y: np.ndarray) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def analytics(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        y = np.asarray(y, dtype=float)
        self._check(y)
        base = 1.0 + y / self.F
        pv = self._pv(y)
        tpv = self.t * pv
        p = self._sum(pv)
        mac = self._sum(tpv) / p / self.F
        mod = mac / base
        conv = self._sum(tpv * (self.t + 1.0)) / p / (self.F * self.F * base * base)
        return {
            "ytm": y, "dirty": p, "clean": p - self.accrued, "accrued": self.accrued,
            "macaulay_duration": mac, "modified_duration": mod, "convexity": conv,
            "dv01": mod * p * 1e-4, "yield_elasticity": -mod * y,
        }

    # ------------------------------------------------------------------ yields
    def yields(self, clean: np.ndarray, tol: float = 1e-13, max_iter: int = 200) -> np.ndarray:
        """Vectorised safeguarded Newton with a per-bond bisection bracket.

        Price is strictly decreasing in yield (all flows > 0), so the bracket
        [lo, hi] always contains the root and every iterate stays inside the
        supported domain. Returns NaN where no yield exists in the domain.
        """
        target = np.asarray(clean, dtype=float) + self.accrued
        lo = Y_MIN_FACTOR * self.F * 0.999
        hi = np.full(len(self), Y_MAX)
        ok = (target > 0) & (self.dirty(hi) <= target) & (target <= self.dirty(lo))
        y = np.where(ok, 0.05, 0.0)
        active = ok.copy()
        for _ in range(max_iter):
            if not active.any():
                break
            base = 1.0 + y / self.F
            pv = self._pv(y)
            p = self._sum(pv)
            dp = -self._sum(self.t * pv) / (self.F * base)
            diff = p - target
            done = np.abs(diff) <= tol * target
            lo = np.where(active & (diff > 0), y, lo)
            hi = np.where(active & (diff <= 0), y, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                y_new = y - diff / dp
            bad = ~((y_new > lo) & (y_new < hi)) | ~np.isfinite(y_new)
            y_new = np.where(bad, 0.5 * (lo + hi), y_new)
            stalled = np.abs(y_new - y) <= 1e-16
            upd = active & ~done
            y = np.where(upd, y_new, y)
            active &= ~(done | stalled)
        out = np.where(ok & ~active, y, np.nan)
        return out
