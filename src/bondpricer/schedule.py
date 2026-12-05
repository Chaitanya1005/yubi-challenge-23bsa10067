"""Term-sheet model and cash-flow schedule generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .conventions import DayCount, add_months, is_month_end

VALID_FREQUENCIES = (1, 2, 4, 12)


@dataclass(frozen=True)
class Bond:
    """A fixed-rate bond term sheet.

    ``coupon_rate`` is the annual coupon rate as a decimal (0.05 == 5%).
    ``frequency`` is coupon payments per year.
    """

    bond_id: str
    face_value: float
    coupon_rate: float
    frequency: int
    issue_date: date
    maturity_date: date
    day_count: DayCount

    def __post_init__(self) -> None:
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {self.frequency}")
        if self.face_value <= 0:
            raise ValueError("face_value must be positive")
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate must be non-negative")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")

    @property
    def coupon_amount(self) -> float:
        return self.face_value * self.coupon_rate / self.frequency


@dataclass(frozen=True)
class CashflowPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool


def generate_schedule(bond: Bond) -> list[CashflowPeriod]:
    """Build the coupon schedule by rolling backward from maturity.

    Rolling backward from maturity (rather than forward from issue) is the
    market-standard convention: it guarantees the *last* period is always a
    full, regular period and pushes any irregularity (a stub) to the front
    of the bond's life, which is where real term sheets put it.
    """
    months_step = 12 // bond.frequency
    eom = is_month_end(bond.maturity_date)

    dates: list[date] = [bond.maturity_date]
    cursor = bond.maturity_date
    while True:
        cursor = add_months(cursor, -months_step, eom)
        if cursor <= bond.issue_date:
            break
        dates.append(cursor)
    dates.append(bond.issue_date)
    dates.reverse()  # dates[0] == issue_date, dates[-1] == maturity_date

    periods: list[CashflowPeriod] = []
    for i in range(len(dates) - 1):
        start, end = dates[i], dates[i + 1]
        # A period is a stub if it is not a "clean" multiple of the regular
        # step width measured backward from maturity -- in practice this is
        # only ever the first period, since we rolled backward from maturity.
        is_stub = i == 0 and start != add_months(end, -months_step, eom)
        periods.append(CashflowPeriod(start, end, end, is_stub))
    return periods


def period_containing(schedule: list[CashflowPeriod], settlement: date) -> int:
    """Index of the period whose (accrual_start, accrual_end] brackets
    ``settlement``. Returns the first period with payment_date > settlement,
    i.e. the next coupon still to be received."""
    for idx, period in enumerate(schedule):
        if period.payment_date > settlement:
            return idx
    raise ValueError("settlement date is on or after the bond's maturity date")
