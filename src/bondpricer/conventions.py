"""Day-count conventions for accrual and discounting year-fraction math.

Each convention implements the ISDA-documented algorithm for turning a pair
of calendar dates into a year fraction. These are the building blocks that
every other module (schedule, pricing, risk) depends on, so correctness here
is load-bearing for the whole engine.
"""

from __future__ import annotations

from calendar import isleap, monthrange
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360 = "30/360"          # US (NASD) Bond Basis
    ACT_360 = "ACT/360"            # Money market
    ACT_365F = "ACT/365F"          # Fixed 365
    ACT_ACT_ISDA = "ACT/ACT.ISDA"  # Calendar-year split
    ACT_ACT_ICMA = "ACT/ACT.ICMA"  # Coupon-period based (needs period bounds)


def year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction between ``start`` and ``end`` under ``convention``.

    ``period_start``/``period_end``/``frequency`` are only required for
    ACT/ACT.ICMA, where the fraction is defined relative to the coupon
    period that ``start``..``end`` falls inside of.
    """
    if end < start:
        return -year_fraction(
            end, start, convention,
            period_start=period_end, period_end=period_start, frequency=frequency,
        )
    if start == end:
        return 0.0

    if convention is DayCount.THIRTY_360:
        # US (NASD) Bond Basis rule set
        y1, m1, dd1 = start.year, start.month, start.day
        y2, m2, dd2 = end.year, end.month, end.day
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
        return ((y2 - y1) * 360 + (m2 - m1) * 30 + (dd2 - dd1)) / 360.0

    if convention is DayCount.ACT_360:
        return (end - start).days / 360.0

    if convention is DayCount.ACT_365F:
        return (end - start).days / 365.0

    if convention is DayCount.ACT_ACT_ISDA:
        total = 0.0
        cur = start
        while cur < end:
            year_end = date(cur.year + 1, 1, 1)
            year_len = 366.0 if isleap(cur.year) else 365.0
            if end <= year_end:
                total += (end - cur).days / year_len
                break
            total += (year_end - cur).days / year_len
            cur = year_end
        return total

    if convention is DayCount.ACT_ACT_ICMA:
        if period_start is None or period_end is None or frequency is None:
            raise ValueError("ACT/ACT.ICMA requires period_start, period_end and frequency")
        period_days = (period_end - period_start).days
        if period_days <= 0:
            raise ValueError("period_end must be after period_start")
        return (end - start).days / (frequency * period_days)

    raise ValueError(f"Unsupported day count convention: {convention}")


def is_month_end(d: date) -> bool:
    return d.day == monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, preserve_month_end: bool) -> date:
    """Shift ``d`` by ``months`` (may be negative), rolling to month-end
    when the original date is a month-end (EOM convention)."""
    month_index = d.month - 1 + months
    year = d.year + month_index // 12
    month = month_index % 12 + 1
    last_day = monthrange(year, month)[1]
    if preserve_month_end:
        day = last_day
    else:
        day = min(d.day, last_day)
    return date(year, month, day)
