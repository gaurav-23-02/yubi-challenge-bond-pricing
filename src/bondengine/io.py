"""CSV loaders with strict validation. Bad rows are reported, never silently dropped."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

from .calendar import BusinessDayConvention
from .daycount import DayCount
from .termsheet import Bond

BOND_COLUMNS = ["bond_id", "issue", "maturity", "coupon", "freq", "day_count", "face",
                "redemption", "bdc", "eom", "ex_div_days", "first_coupon"]


def _date(s: str) -> date:
    return date.fromisoformat(s.strip())


def _bool(s: str) -> bool:
    v = s.strip().lower()
    if v in ("1", "true", "y", "yes"):
        return True
    if v in ("0", "false", "n", "no", ""):
        return False
    raise ValueError(f"bad boolean {s!r}")


def load_bonds(path: Path) -> Tuple[List[Bond], Dict[str, str]]:
    bonds, errors, seen = [], {}, set()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            bid = (row.get("bond_id") or "").strip() or f"<row {len(bonds) + len(errors) + 1}>"
            try:
                if bid in seen:
                    raise ValueError("duplicate bond_id")
                fc = (row.get("first_coupon") or "").strip()
                bonds.append(Bond(
                    bond_id=bid,
                    issue=_date(row["issue"]),
                    maturity=_date(row["maturity"]),
                    coupon=float(row["coupon"]),
                    freq=int(row["freq"]),
                    day_count=DayCount.parse(row["day_count"]),
                    face=float(row.get("face") or 100),
                    redemption=float(row.get("redemption") or 100),
                    bdc=BusinessDayConvention.parse(row.get("bdc") or "MF"),
                    eom=_bool(row.get("eom") or "1"),
                    ex_div_days=int(row.get("ex_div_days") or 0),
                    first_coupon=_date(fc) if fc else None,
                ))
                seen.add(bid)
            except (KeyError, ValueError) as exc:
                errors[bid] = f"term sheet rejected: {exc}"
    return bonds, errors


def write_bonds(path: Path, rows: List[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BOND_COLUMNS)
        w.writeheader()
        w.writerows(rows)


@dataclass(frozen=True)
class Quote:
    bond_id: str
    quote_type: str   # "YIELD" or "CLEAN"
    value: float


def load_market(path: Path) -> Tuple[Dict[str, Quote], Dict[str, str]]:
    quotes, errors = {}, {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            bid = row["bond_id"].strip()
            try:
                qt = row["quote_type"].strip().upper()
                if qt not in ("YIELD", "CLEAN"):
                    raise ValueError(f"quote_type must be YIELD or CLEAN, got {qt!r}")
                v = float(row["value"])
                if v != v:
                    raise ValueError("NaN quote")
                quotes[bid] = Quote(bid, qt, v)   # last quote wins (latest tick)
                errors.pop(bid, None)
            except (KeyError, ValueError) as exc:
                # a rejected latest tick must invalidate the bond: never fall back to a stale quote
                quotes.pop(bid, None)
                errors[bid] = f"market data rejected: {exc}"
    return quotes, errors


def load_trades(path: Path) -> Dict[str, Tuple[List[float], List[float]]]:
    out: Dict[str, Tuple[List[float], List[float]]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            p, q = out.setdefault(row["bond_id"].strip(), ([], []))
            p.append(float(row["price"]))
            q.append(float(row["quantity"]))
    return out
