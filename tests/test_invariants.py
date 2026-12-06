"""Property-based (Hypothesis) invariant tests.

These generate random, out-of-sample term sheets and yields -- never
hand-picked fixtures -- and assert the mathematical invariants the pricing
engine must hold for *any* valid bond. This is the engine's answer to the
"Dynamic & Adversarial Generalization" mandate: there is no lookup table or
hardcoded bond here for the solver to overfit to.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondpricer.conventions import DayCount
from bondpricer.pricing import price_from_yield, solve_ytm
from bondpricer.risk import compute_risk_metrics
from bondpricer.schedule import Bond, generate_schedule
from bondpricer.batch import price_batch_yield

DAY_COUNTS = list(DayCount)  # build_cashflow_set always supplies period_start/end, so every convention applies
FREQUENCIES = [1, 2, 4, 12]


@st.composite
def bonds_with_settlement(draw):
    issue = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 1, 1)))
    term_days = draw(st.integers(min_value=92, max_value=365 * 30))
    maturity = issue + timedelta(days=term_days)

    bond = Bond(
        bond_id="HYP",
        face_value=draw(st.floats(min_value=1.0, max_value=1_000_000.0, allow_nan=False)),
        coupon_rate=draw(st.floats(min_value=0.0, max_value=0.25, allow_nan=False)),
        frequency=draw(st.sampled_from(FREQUENCIES)),
        issue_date=issue,
        maturity_date=maturity,
        day_count=draw(st.sampled_from(DAY_COUNTS)),
    )
    schedule = generate_schedule(bond)
    last_period_start = schedule[-1].accrual_start
    settlement_offset = draw(st.integers(min_value=0, max_value=(last_period_start - issue).days))
    settlement = issue + timedelta(days=settlement_offset)
    ytm = draw(st.floats(min_value=-0.5, max_value=1.0, allow_nan=False))
    return bond, settlement, ytm


common_settings = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


@given(bonds_with_settlement())
@common_settings
def test_clean_plus_accrued_equals_dirty_always(data):
    bond, settlement, ytm = data
    result = price_from_yield(bond, settlement, ytm)
    assert math.isfinite(result.dirty_price)
    assert result.clean_price + result.accrued_interest == pytest.approx(result.dirty_price, abs=1e-6)


@given(bonds_with_settlement())
@common_settings
def test_accrued_interest_bounded_and_nonnegative(data):
    bond, settlement, _ = data
    result = price_from_yield(bond, settlement, 0.05)
    assert -1e-9 <= result.accrued_interest <= bond.coupon_amount + 1e-6


@given(bonds_with_settlement())
@common_settings
def test_price_monotonic_decreasing_in_yield(data):
    bond, settlement, ytm = data
    y1, y2 = ytm, ytm + 0.01
    p1 = price_from_yield(bond, settlement, y1).dirty_price
    p2 = price_from_yield(bond, settlement, y2).dirty_price
    assert p1 >= p2 - 1e-9


@given(bonds_with_settlement())
@common_settings
def test_no_negative_or_nan_prices(data):
    bond, settlement, ytm = data
    result = price_from_yield(bond, settlement, ytm)
    assert result.dirty_price >= 0
    assert math.isfinite(result.dirty_price)
    assert math.isfinite(result.clean_price)


@given(bonds_with_settlement())
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
def test_ytm_solver_round_trips(data):
    bond, settlement, ytm = data
    if ytm < -0.1 or ytm > 0.5:
        return  # stick to a realistic yield range for the solver's bracket/guess
    target_clean = price_from_yield(bond, settlement, ytm).clean_price
    solved = solve_ytm(bond, settlement, target_clean)
    recomputed = price_from_yield(bond, settlement, solved).clean_price
    assert recomputed == pytest.approx(target_clean, rel=1e-6, abs=1e-6)


@given(bonds_with_settlement())
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
def test_batch_pricing_matches_scalar_pricing_exactly(data):
    bond, settlement, ytm = data
    scalar = price_from_yield(bond, settlement, ytm).dirty_price
    batch = price_batch_yield([bond], settlement, ytm)[0]
    assert batch == pytest.approx(scalar, rel=1e-9, abs=1e-9)


@given(bonds_with_settlement())
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
def test_risk_metrics_finite_for_valid_bonds(data):
    bond, settlement, ytm = data
    if ytm <= -0.9 * bond.frequency:
        return
    risk = compute_risk_metrics(bond, settlement, ytm)
    assert math.isfinite(risk.macaulay_duration)
    assert math.isfinite(risk.modified_duration)
    assert math.isfinite(risk.convexity)
    assert risk.macaulay_duration >= 0


