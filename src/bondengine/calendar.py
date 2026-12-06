"""Business-day calendars and adjustment conventions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import FrozenSet, Iterable


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "F"
    MODIFIED_FOLLOWING = "MF"
    PRECEDING = "P"

    @classmethod
    def parse(cls, s: str) -> "BusinessDayConvention":
        key = s.strip().upper()
        aliases = {
            "UNADJUSTED": cls.UNADJUSTED, "NONE": cls.UNADJUSTED, "U": cls.UNADJUSTED,
            "F": cls.FOLLOWING, "FOLLOWING": cls.FOLLOWING,
            "MF": cls.MODIFIED_FOLLOWING, "MODIFIEDFOLLOWING": cls.MODIFIED_FOLLOWING,
            "MODIFIED_FOLLOWING": cls.MODIFIED_FOLLOWING,
            "P": cls.PRECEDING, "PRECEDING": cls.PRECEDING,
        }
        if key not in aliases:
            raise ValueError(f"Unknown business day convention: {s!r}")
        return aliases[key]


@dataclass(frozen=True)
class Calendar:
    """Weekend + explicit holiday calendar. Immutable, hashable, thread-safe."""
    name: str = "WEEKENDS"
    holidays: FrozenSet[date] = field(default_factory=frozenset)
    weekend: FrozenSet[int] = frozenset({5, 6})  # Sat, Sun

    @classmethod
    def from_holidays(cls, name: str, holidays: Iterable[date]) -> "Calendar":
        return cls(name=name, holidays=frozenset(holidays))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            f = self._roll(d, 1)
            return f if f.month == d.month else self._roll(d, -1)
        raise ValueError(bdc)

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        cur = d
        while remaining:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def _roll(self, d: date, step: int) -> date:
        cur = d
        while not self.is_business_day(cur):
            cur += timedelta(days=step)
        return cur


WEEKENDS_ONLY = Calendar()
