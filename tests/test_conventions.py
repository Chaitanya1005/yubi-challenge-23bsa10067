from datetime import date

import pytest

from bondpricer.conventions import DayCount, add_months, is_month_end, year_fraction


def test_30_360_regular_half_year():
    # 2026-01-15 -> 2026-07-15 is exactly 6 months under 30/360
    yf = year_fraction(date(2026, 1, 15), date(2026, 7, 15), DayCount.THIRTY_360)
    assert yf == pytest.approx(0.5)


def test_30_360_end_of_month_clamp():
    # 30/360: day 31 is clamped to 30 on both ends
    yf = year_fraction(date(2026, 1, 31), date(2026, 3, 31), DayCount.THIRTY_360)
    assert yf == pytest.approx(60 / 360)


def test_act_360():
    yf = year_fraction(date(2026, 1, 1), date(2026, 4, 1), DayCount.ACT_360)
    assert yf == pytest.approx(90 / 360)


def test_act_365f():
    yf = year_fraction(date(2026, 1, 1), date(2027, 1, 1), DayCount.ACT_365F)
    assert yf == pytest.approx(365 / 365)


def test_act_act_isda_leap_year_split():
    # 2027 is not a leap year, 2028 is. Period spans the boundary.
    yf = year_fraction(date(2027, 12, 1), date(2028, 2, 1), DayCount.ACT_ACT_ISDA)
    days_in_2027 = (date(2028, 1, 1) - date(2027, 12, 1)).days
    days_in_2028 = (date(2028, 2, 1) - date(2028, 1, 1)).days
    expected = days_in_2027 / 365.0 + days_in_2028 / 366.0
    assert yf == pytest.approx(expected)


def test_act_act_isda_full_years_sum_to_one_per_year():
    total = 0.0
    for year in range(2020, 2030):
        total += year_fraction(date(year, 1, 1), date(year + 1, 1, 1), DayCount.ACT_ACT_ISDA)
    assert total == pytest.approx(10.0, abs=1e-9)


def test_act_act_icma():
    period_start, period_end = date(2026, 1, 1), date(2026, 7, 1)
    yf = year_fraction(
        date(2026, 1, 1), date(2026, 4, 1), DayCount.ACT_ACT_ICMA,
        period_start=period_start, period_end=period_end, frequency=2,
    )
    days_elapsed = (date(2026, 4, 1) - date(2026, 1, 1)).days
    period_days = (period_end - period_start).days
    assert yf == pytest.approx(days_elapsed / (2 * period_days))


def test_year_fraction_reversed_dates_is_negated():
    a, b = date(2026, 1, 1), date(2026, 7, 1)
    assert year_fraction(b, a, DayCount.ACT_365F) == pytest.approx(
        -year_fraction(a, b, DayCount.ACT_365F)
    )


def test_year_fraction_same_date_is_zero():
    d = date(2026, 5, 1)
    for conv in DayCount:
        kwargs = {}
        if conv is DayCount.ACT_ACT_ICMA:
            kwargs = dict(period_start=d, period_end=date(2026, 11, 1), frequency=2)
        assert year_fraction(d, d, conv, **kwargs) == 0.0


def test_is_month_end():
    assert is_month_end(date(2026, 2, 27)) is False
    assert is_month_end(date(2026, 2, 28)) is True  # 2026 not a leap year, Feb has 28 days
    assert is_month_end(date(2024, 2, 29)) is True  # leap year
    assert is_month_end(date(2026, 1, 31)) is True


def test_add_months_preserves_month_end():
    assert add_months(date(2026, 1, 31), 1, preserve_month_end=True) == date(2026, 2, 28)
    assert add_months(date(2026, 3, 31), -1, preserve_month_end=True) == date(2026, 2, 28)


def test_add_months_without_eom_clamps_day():
    assert add_months(date(2026, 1, 30), 1, preserve_month_end=False) == date(2026, 2, 28)
