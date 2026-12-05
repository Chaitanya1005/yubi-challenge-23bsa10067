from datetime import date

import numpy as np
import pytest

from bondpricer.batch import price_batch_yield
from bondpricer.conventions import DayCount
from bondpricer.pricing import price_from_yield
from bondpricer.schedule import Bond


def make_bond(bond_id, frequency=2, maturity_year=2029):
    return Bond(
        bond_id=bond_id, face_value=100.0, coupon_rate=0.05, frequency=frequency,
        issue_date=date(2024, 1, 1), maturity_date=date(maturity_year, 1, 1),
        day_count=DayCount.THIRTY_360,
    )


def test_batch_matches_scalar_for_mixed_maturities_same_frequency():
    bonds = [make_bond("A", maturity_year=2029), make_bond("B", maturity_year=2034), make_bond("C", maturity_year=2026)]
    settlement = date(2025, 1, 1)
    ytm = 0.045
    batch_prices = price_batch_yield(bonds, settlement, ytm)
    for bond, batch_price in zip(bonds, batch_prices):
        scalar_price = price_from_yield(bond, settlement, ytm).dirty_price
        assert batch_price == pytest.approx(scalar_price, rel=1e-9)


def test_batch_groups_mixed_frequencies_correctly():
    bonds = [make_bond("A", frequency=2), make_bond("B", frequency=4), make_bond("C", frequency=12)]
    settlement = date(2025, 1, 1)
    ytms = np.array([0.04, 0.05, 0.06])
    batch_prices = price_batch_yield(bonds, settlement, ytms)
    for bond, ytm, batch_price in zip(bonds, ytms, batch_prices):
        scalar_price = price_from_yield(bond, settlement, float(ytm)).dirty_price
        assert batch_price == pytest.approx(scalar_price, rel=1e-9)


def test_batch_rejects_mismatched_ytm_length():
    bonds = [make_bond("A"), make_bond("B")]
    with pytest.raises(ValueError):
        price_batch_yield(bonds, date(2025, 1, 1), np.array([0.04, 0.05, 0.06]))


def test_batch_scalar_ytm_broadcasts_to_all_bonds():
    bonds = [make_bond("A"), make_bond("B")]
    settlement = date(2025, 1, 1)
    batch_prices = price_batch_yield(bonds, settlement, 0.05)
    for bond, batch_price in zip(bonds, batch_prices):
        scalar_price = price_from_yield(bond, settlement, 0.05).dirty_price
        assert batch_price == pytest.approx(scalar_price, rel=1e-9)
