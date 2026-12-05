"""CSV loading for term sheets and market data."""

from __future__ import annotations

import csv
from datetime import date, datetime

import numpy as np

from .conventions import DayCount
from .curve import ZeroCurve
from .schedule import Bond


def _parse_date(value: str) -> date:
    return datetime.strptime(value.strip(), "%Y-%m-%d").date()


def load_bonds(path: str) -> list[Bond]:
    bonds: list[Bond] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bonds.append(
                Bond(
                    bond_id=row["bond_id"],
                    face_value=float(row["face_value"]),
                    coupon_rate=float(row["coupon_rate"]),
                    frequency=int(row["frequency"]),
                    issue_date=_parse_date(row["issue_date"]),
                    maturity_date=_parse_date(row["maturity_date"]),
                    day_count=DayCount(row["day_count"]),
                )
            )
    return bonds


def load_settlement_prices(path: str) -> dict[str, tuple[date, float]]:
    """Load ``bond_id -> (settlement_date, market_clean_price)`` pairs."""
    out: dict[str, tuple[date, float]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out[row["bond_id"]] = (_parse_date(row["settlement_date"]), float(row["market_clean_price"]))
    return out


def load_curve(path: str) -> ZeroCurve:
    tenors, rates = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tenors.append(float(row["tenor_years"]))
            rates.append(float(row["zero_rate"]))
    return ZeroCurve(np.array(tenors), np.array(rates))
