"""CSV loading for term sheets and market data.

Every loader accepts either a filesystem path (``str``) or an already-open
text buffer (e.g. a ``io.StringIO`` from an uploaded file in the UI) --
the parsing logic itself is written once and shared by both call sites.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
from typing import IO, Union

import numpy as np

from .conventions import DayCount
from .curve import ZeroCurve
from .schedule import Bond

PathOrBuffer = Union[str, IO[str]]


def _parse_date(value: str) -> date:
    return datetime.strptime(value.strip(), "%Y-%m-%d").date()


def _rows(source: PathOrBuffer):
    if hasattr(source, "read"):
        yield from csv.DictReader(source)
    else:
        with open(source, newline="") as f:
            yield from csv.DictReader(f)


def load_bonds(source: PathOrBuffer) -> list[Bond]:
    return [
        Bond(
            bond_id=row["bond_id"],
            face_value=float(row["face_value"]),
            coupon_rate=float(row["coupon_rate"]),
            frequency=int(row["frequency"]),
            issue_date=_parse_date(row["issue_date"]),
            maturity_date=_parse_date(row["maturity_date"]),
            day_count=DayCount(row["day_count"]),
        )
        for row in _rows(source)
    ]


def load_settlement_prices(source: PathOrBuffer) -> dict[str, tuple[date, float]]:
    """Load ``bond_id -> (settlement_date, market_clean_price)`` pairs."""
    return {
        row["bond_id"]: (_parse_date(row["settlement_date"]), float(row["market_clean_price"]))
        for row in _rows(source)
    }


def load_curve(source: PathOrBuffer) -> ZeroCurve:
    tenors, rates = [], []
    for row in _rows(source):
        tenors.append(float(row["tenor_years"]))
        rates.append(float(row["zero_rate"]))
    return ZeroCurve(np.array(tenors), np.array(rates))
