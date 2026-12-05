import csv
import os
from datetime import date

import pytest

from bondpricer.conventions import DayCount
from bondpricer.io import load_bonds, load_curve, load_settlement_prices


def test_load_bonds_round_trips_fields(tmp_path):
    path = tmp_path / "bonds.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "face_value", "coupon_rate", "frequency", "issue_date", "maturity_date", "day_count"])
        writer.writerow(["B1", "100.0", "0.05", "2", "2024-01-01", "2029-01-01", "30/360"])

    bonds = load_bonds(str(path))
    assert len(bonds) == 1
    b = bonds[0]
    assert b.bond_id == "B1"
    assert b.face_value == 100.0
    assert b.coupon_rate == 0.05
    assert b.frequency == 2
    assert b.issue_date == date(2024, 1, 1)
    assert b.maturity_date == date(2029, 1, 1)
    assert b.day_count == DayCount.THIRTY_360


def test_load_settlement_prices(tmp_path):
    path = tmp_path / "prices.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "settlement_date", "market_clean_price"])
        writer.writerow(["B1", "2026-06-01", "98.25"])

    prices = load_settlement_prices(str(path))
    assert prices["B1"] == (date(2026, 6, 1), 98.25)


def test_load_curve(tmp_path):
    path = tmp_path / "curve.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tenor_years", "zero_rate"])
        writer.writerow(["1", "0.03"])
        writer.writerow(["5", "0.04"])

    curve = load_curve(str(path))
    assert curve.zero_rate(1.0) == pytest.approx(0.03)
    assert curve.zero_rate(5.0) == pytest.approx(0.04)


def test_load_bonds_invalid_day_count_raises(tmp_path):
    path = tmp_path / "bonds.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "face_value", "coupon_rate", "frequency", "issue_date", "maturity_date", "day_count"])
        writer.writerow(["B1", "100.0", "0.05", "2", "2024-01-01", "2029-01-01", "NOT_A_CONVENTION"])

    with pytest.raises(ValueError):
        load_bonds(str(path))
