from datetime import date

import pytest

from bondpricer.conventions import DayCount
from bondpricer.pricing import price_from_yield, solve_ytm
from bondpricer.schedule import Bond


def make_bond(**overrides) -> Bond:
    defaults = dict(
        bond_id="T1",
        face_value=100.0,
        coupon_rate=0.06,
        frequency=2,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count=DayCount.THIRTY_360,
    )
    defaults.update(overrides)
    return Bond(**defaults)


# --- Exact numerical-parity tests against closed-form textbook formulas ---

def test_zero_coupon_bond_matches_closed_form_exactly():
    bond = make_bond(coupon_rate=0.0, face_value=100.0, frequency=2)
    settlement = bond.issue_date
    ytm = 0.04
    result = price_from_yield(bond, settlement, ytm)

    n_periods = 10  # 5 years * semiannual
    expected = 100.0 / (1 + ytm / 2) ** n_periods
    assert result.dirty_price == pytest.approx(expected, rel=1e-12)
    assert result.accrued_interest == pytest.approx(0.0)
    assert result.clean_price == pytest.approx(expected, rel=1e-12)


def test_par_bond_on_issue_date_prices_at_par():
    # coupon_rate == ytm, settlement exactly on issue date (a coupon date) => price == face value.
    bond = make_bond(coupon_rate=0.05, frequency=2)
    result = price_from_yield(bond, bond.issue_date, ytm=0.05)
    assert result.clean_price == pytest.approx(bond.face_value, rel=1e-9)
    assert result.accrued_interest == pytest.approx(0.0)


def test_closed_form_present_value_sum_regular_bond():
    bond = make_bond(coupon_rate=0.06, frequency=2, face_value=100.0)
    settlement = bond.issue_date
    ytm = 0.07
    result = price_from_yield(bond, settlement, ytm)

    coupon = bond.coupon_amount
    n = 10
    expected = sum(coupon / (1 + ytm / 2) ** i for i in range(1, n + 1))
    expected += 100.0 / (1 + ytm / 2) ** n
    assert result.dirty_price == pytest.approx(expected, rel=1e-9)


# --- Structural invariants ---

def test_clean_plus_accrued_equals_dirty():
    bond = make_bond()
    settlement = date(2026, 7, 1)
    result = price_from_yield(bond, settlement, ytm=0.045)
    assert result.clean_price + result.accrued_interest == pytest.approx(result.dirty_price)


def test_price_is_monotonically_decreasing_in_yield():
    bond = make_bond()
    settlement = date(2025, 6, 1)
    yields = [0.0, 0.01, 0.03, 0.05, 0.08, 0.12, 0.20]
    prices = [price_from_yield(bond, settlement, y).dirty_price for y in yields]
    assert all(earlier > later for earlier, later in zip(prices, prices[1:]))


def test_settlement_at_issue_has_zero_accrued():
    bond = make_bond()
    result = price_from_yield(bond, bond.issue_date, ytm=0.05)
    assert result.accrued_interest == pytest.approx(0.0)


def test_accrued_interest_is_nonnegative_and_bounded_by_coupon():
    bond = make_bond()
    schedule_settlement = date(2026, 3, 1)
    result = price_from_yield(bond, schedule_settlement, ytm=0.05)
    assert 0.0 <= result.accrued_interest <= bond.coupon_amount + 1e-9


def test_ytm_round_trip():
    bond = make_bond()
    settlement = date(2025, 9, 1)
    true_ytm = 0.0612
    target_clean = price_from_yield(bond, settlement, true_ytm).clean_price
    solved = solve_ytm(bond, settlement, target_clean)
    assert solved == pytest.approx(true_ytm, abs=1e-8)


def test_ytm_round_trip_deep_discount():
    bond = make_bond(coupon_rate=0.01)
    settlement = date(2025, 1, 1)
    true_ytm = 0.15
    target_clean = price_from_yield(bond, settlement, true_ytm).clean_price
    solved = solve_ytm(bond, settlement, target_clean)
    assert solved == pytest.approx(true_ytm, abs=1e-6)
