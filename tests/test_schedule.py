from datetime import date

import pytest

from bondpricer.conventions import DayCount
from bondpricer.schedule import Bond, generate_schedule, period_containing


def make_bond(**overrides) -> Bond:
    defaults = dict(
        bond_id="T1",
        face_value=100.0,
        coupon_rate=0.05,
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        day_count=DayCount.THIRTY_360,
    )
    defaults.update(overrides)
    return Bond(**defaults)


def test_regular_schedule_has_no_stub_and_correct_period_count():
    bond = make_bond()
    schedule = generate_schedule(bond)
    assert len(schedule) == 10  # 5 years * semiannual
    assert all(not p.is_stub for p in schedule)
    assert schedule[0].accrual_start == bond.issue_date
    assert schedule[-1].accrual_end == bond.maturity_date


def test_schedule_dates_are_contiguous():
    bond = make_bond()
    schedule = generate_schedule(bond)
    for prev, nxt in zip(schedule, schedule[1:]):
        assert prev.accrual_end == nxt.accrual_start


def test_short_front_stub_detected():
    # Maturity rolled back semiannually lands on the 15th; issue 2 months
    # later than a regular period boundary -> first period is a stub.
    bond = make_bond(issue_date=date(2024, 3, 20), maturity_date=date(2029, 1, 15))
    schedule = generate_schedule(bond)
    assert schedule[0].is_stub
    assert all(not p.is_stub for p in schedule[1:])
    assert schedule[0].accrual_start == bond.issue_date


def test_month_end_roll_preserved():
    bond = make_bond(issue_date=date(2024, 2, 29), maturity_date=date(2026, 2, 28))
    schedule = generate_schedule(bond)
    # All interior coupon dates should also fall on month-end.
    for period in schedule:
        from bondpricer.conventions import is_month_end
        assert is_month_end(period.accrual_end)


def test_period_containing_finds_bracketing_period():
    bond = make_bond()
    schedule = generate_schedule(bond)
    mid_settlement = date(2026, 4, 1)
    idx = period_containing(schedule, mid_settlement)
    assert schedule[idx].accrual_start < mid_settlement < schedule[idx].accrual_end


def test_period_containing_on_coupon_date_moves_to_next_period():
    bond = make_bond()
    schedule = generate_schedule(bond)
    coupon_date = schedule[0].accrual_end
    idx = period_containing(schedule, coupon_date)
    assert idx == 1


def test_period_containing_after_maturity_raises():
    bond = make_bond()
    schedule = generate_schedule(bond)
    with pytest.raises(ValueError):
        period_containing(schedule, bond.maturity_date)


def test_invalid_bond_construction_raises():
    with pytest.raises(ValueError):
        make_bond(frequency=3)
    with pytest.raises(ValueError):
        make_bond(face_value=-100)
    with pytest.raises(ValueError):
        make_bond(coupon_rate=-0.01)
    with pytest.raises(ValueError):
        make_bond(issue_date=date(2030, 1, 1), maturity_date=date(2020, 1, 1))
