from datetime import date

import pytest

from bondpricer.conventions import DayCount
from bondpricer.pricing import build_cashflow_set, dirty_price_from_yield
from bondpricer.risk import compute_risk_metrics, macaulay_duration
from bondpricer.schedule import Bond


def make_bond(**overrides) -> Bond:
    defaults = dict(
        bond_id="T1",
        face_value=100.0,
        coupon_rate=0.06,
        frequency=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2034, 1, 1),
        day_count=DayCount.THIRTY_360,
    )
    defaults.update(overrides)
    return Bond(**defaults)


def test_zero_coupon_macaulay_duration_equals_maturity():
    bond = make_bond(coupon_rate=0.0)
    settlement = bond.issue_date
    mac = macaulay_duration(bond, settlement, ytm=0.05)
    assert mac == pytest.approx(10.0, rel=1e-9)  # 10-year zero: all PV at maturity


def test_closed_form_and_finite_difference_modified_duration_agree():
    bond = make_bond()
    settlement = date(2026, 1, 1)
    risk = compute_risk_metrics(bond, settlement, ytm=0.055)
    assert risk.modified_duration == pytest.approx(risk.modified_duration_fd, rel=1e-4)


def test_duration_convexity_second_order_taylor_approximation():
    bond = make_bond()
    settlement = date(2026, 1, 1)
    ytm = 0.05
    risk = compute_risk_metrics(bond, settlement, ytm)
    cf_set = build_cashflow_set(bond, settlement)
    p0 = dirty_price_from_yield(cf_set, ytm)

    dy = 0.0025  # 25bp move
    actual = dirty_price_from_yield(cf_set, ytm + dy)
    predicted = p0 * (1 - risk.modified_duration * dy + 0.5 * risk.convexity * dy ** 2)
    assert actual == pytest.approx(predicted, rel=5e-4)


def test_dv01_matches_price_change_for_one_basis_point():
    # risk.dv01 is a *centered* 1bp sensitivity ((P(y-h)-P(y+h))/2); the
    # one-sided empirical change p0-p1 differs from it by the convexity
    # (second-order) term, O(h^2) -- so we check agreement to within that
    # curvature budget, not bit-for-bit equality.
    bond = make_bond()
    settlement = date(2026, 1, 1)
    ytm = 0.05
    cf_set = build_cashflow_set(bond, settlement)
    p0 = dirty_price_from_yield(cf_set, ytm)
    p1 = dirty_price_from_yield(cf_set, ytm + 1e-4)
    risk = compute_risk_metrics(bond, settlement, ytm)
    assert risk.dv01 == pytest.approx(p0 - p1, rel=1e-3)


def test_convexity_is_nonnegative_for_plain_vanilla_bond():
    # Plain fixed-coupon bonds (no embedded options) always have positive convexity.
    bond = make_bond()
    settlement = date(2026, 1, 1)
    risk = compute_risk_metrics(bond, settlement, ytm=0.06)
    assert risk.convexity > 0


def test_higher_coupon_bond_has_lower_duration():
    # Holding maturity fixed, a higher coupon front-loads cash flow and
    # shortens Macaulay duration.
    settlement = date(2024, 1, 1)
    low_coupon = make_bond(coupon_rate=0.02)
    high_coupon = make_bond(coupon_rate=0.10)
    d_low = macaulay_duration(low_coupon, settlement, ytm=0.05)
    d_high = macaulay_duration(high_coupon, settlement, ytm=0.05)
    assert d_high < d_low
