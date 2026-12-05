from datetime import date

import numpy as np
import pytest

from bondpricer.conventions import DayCount
from bondpricer.curve import ZeroCurve, price_from_curve
from bondpricer.pricing import price_from_yield
from bondpricer.schedule import Bond


def test_flat_curve_matches_flat_yield_pricing():
    # A curve with a single constant rate at every tenor is mathematically
    # equivalent, under continuous compounding, to... not exactly the same
    # number as periodic-compounding flat-yield pricing (different
    # compounding bases) -- so instead we check internal consistency: a
    # flat curve must price a zero-coupon bond exactly as its own closed form.
    curve = ZeroCurve(np.array([0.1, 1.0, 5.0, 10.0]), np.array([0.05, 0.05, 0.05, 0.05]))
    bond = Bond(
        bond_id="Z", face_value=100.0, coupon_rate=0.0, frequency=2,
        issue_date=date(2024, 1, 1), maturity_date=date(2029, 1, 1), day_count=DayCount.ACT_365F,
    )
    settlement = date(2024, 1, 1)
    price = price_from_curve(bond, settlement, curve)
    t = 5.0
    expected = 100.0 * np.exp(-0.05 * t)
    assert price == pytest.approx(expected, rel=1e-9)


def test_curve_interpolation_is_monotonic_for_upward_sloping_curve():
    curve = ZeroCurve(np.array([1.0, 5.0, 10.0, 30.0]), np.array([0.02, 0.03, 0.035, 0.04]))
    assert curve.zero_rate(1.0) < curve.zero_rate(5.0) < curve.zero_rate(10.0) < curve.zero_rate(30.0)
    # linear interpolation midpoint check
    assert curve.zero_rate(3.0) == pytest.approx((0.02 + 0.03) / 2)


def test_curve_clamps_outside_tenor_range():
    curve = ZeroCurve(np.array([1.0, 5.0]), np.array([0.02, 0.03]))
    assert curve.zero_rate(0.1) == pytest.approx(0.02)
    assert curve.zero_rate(50.0) == pytest.approx(0.03)


def test_curve_discount_factor_decreasing_in_tenor():
    curve = ZeroCurve(np.array([1.0, 30.0]), np.array([0.04, 0.04]))
    assert curve.discount_factor(0) == 1.0
    assert curve.discount_factor(1) > curve.discount_factor(10) > curve.discount_factor(29)


def test_invalid_curve_construction_raises():
    with pytest.raises(ValueError):
        ZeroCurve(np.array([5.0, 1.0]), np.array([0.03, 0.02]))  # non-increasing tenors
    with pytest.raises(ValueError):
        ZeroCurve(np.array([1.0, 2.0]), np.array([0.02]))  # mismatched lengths


def test_curve_and_flat_yield_prices_converge_as_rates_match_for_single_cashflow():
    # For a single-cashflow instrument, curve pricing (continuous) and flat
    # yield pricing (periodic) should agree closely when rates are small
    # and compounding frequency is high, as a sanity cross-check.
    bond = Bond(
        bond_id="Z2", face_value=100.0, coupon_rate=0.0, frequency=12,
        issue_date=date(2024, 1, 1), maturity_date=date(2025, 1, 1), day_count=DayCount.ACT_365F,
    )
    settlement = date(2024, 1, 1)
    rate = 0.03
    curve = ZeroCurve(np.array([0.5, 1.0, 2.0]), np.array([rate, rate, rate]))
    curve_price = price_from_curve(bond, settlement, curve)
    flat_price = price_from_yield(bond, settlement, rate).dirty_price
    assert curve_price == pytest.approx(flat_price, rel=5e-4)
