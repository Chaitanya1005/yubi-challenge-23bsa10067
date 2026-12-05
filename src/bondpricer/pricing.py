"""Deterministic bond pricing: present value, clean/dirty price, accrued
interest and a yield-to-maturity (YTM) root-finder.

Market convention adopted (documented explicitly for the live defense):
  * The regular coupon amount is fixed (face * rate / frequency). Only a
    front stub period's payment is prorated, by actual elapsed time over
    the nominal period length, measured under the bond's own day-count
    convention.
  * The discounting exponent's fractional first-period weight ``w`` uses
    actual calendar-day ratios (convention-independent), per the standard
    Street formula. Accrued interest instead uses the bond's own quoted
    day-count convention. This separation is standard (ISMA/ICMA) and keeps
    the discounting math convention-agnostic while accrual stays faithful
    to the term sheet.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .conventions import year_fraction
from .schedule import Bond, generate_schedule, period_containing


def _safe_weighted_sum(weights: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """``sum(weights * factors)`` that treats a zero weight as contributing
    exactly zero, even where ``factors`` has overflowed to +-inf.

    Needed because the YTM bracket probes yields near the degenerate
    ``1 + y/frequency -> 0`` boundary for long-dated bonds; the discount
    factor for far-future periods then overflows to +inf in float64, and a
    bare ``0.0 * inf`` is ``nan`` in IEEE-754 -- which would silently poison
    the whole sum even for coupon slots that are legitimately zero (e.g.
    every non-final period of a zero-coupon bond). Hypothesis's randomized
    long-maturity/high-frequency test cases surfaced this directly.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(weights == 0.0, 0.0, weights * factors)


@dataclass(frozen=True)
class CashflowSet:
    coupon_cashflows: np.ndarray  # coupon-only amounts, one per future period
    exponents: np.ndarray        # discounting exponent (in units of 1/frequency years)
    accrued_interest: float
    frequency: int
    face_value: float

    @property
    def total_cashflows(self) -> np.ndarray:
        cfs = self.coupon_cashflows.copy()
        cfs[-1] += self.face_value
        return cfs


@dataclass(frozen=True)
class PricingResult:
    bond_id: str
    settlement: date
    ytm: float
    dirty_price: float
    accrued_interest: float
    clean_price: float


def build_cashflow_set(bond: Bond, settlement: date) -> CashflowSet:
    schedule = generate_schedule(bond)
    k = period_containing(schedule, settlement)
    future = schedule[k:]
    n = len(future)
    f = bond.frequency
    coupon_full = bond.coupon_amount

    first = future[0]
    coupon_cfs = np.full(n, coupon_full, dtype=np.float64)

    if first.is_stub:
        regular_yf = 1.0 / f
        stub_yf = year_fraction(
            first.accrual_start, first.accrual_end, bond.day_count,
            period_start=first.accrual_start, period_end=first.accrual_end, frequency=f,
        )
        coupon_cfs[0] = coupon_full * (stub_yf / regular_yf)

    actual_total_days = (first.accrual_end - first.accrual_start).days
    actual_remain_days = (first.accrual_end - settlement).days
    w = actual_remain_days / actual_total_days if actual_total_days > 0 else 1.0
    exponents = np.arange(n, dtype=np.float64) + w

    accrued_yf_total = year_fraction(
        first.accrual_start, first.accrual_end, bond.day_count,
        period_start=first.accrual_start, period_end=first.accrual_end, frequency=f,
    )
    accrued_yf_elapsed = year_fraction(
        first.accrual_start, settlement, bond.day_count,
        period_start=first.accrual_start, period_end=first.accrual_end, frequency=f,
    )
    accrued = coupon_cfs[0] * (accrued_yf_elapsed / accrued_yf_total) if accrued_yf_total > 0 else 0.0

    return CashflowSet(coupon_cfs, exponents, float(accrued), f, bond.face_value)


def dirty_price_from_yield(cf_set: CashflowSet, ytm: float) -> float:
    base = 1.0 + ytm / cf_set.frequency
    # Bisection brackets for solve_ytm() deliberately probe near-degenerate
    # yields (e.g. y -> -frequency) for long-dated bonds; the resulting
    # overflow to +inf is the mathematically correct discount factor in
    # that limit and is handled fine by downstream comparisons, so it is
    # silenced rather than masked with an artificial clamp.
    with np.errstate(over="ignore"):
        discount_factors = np.power(base, -cf_set.exponents)
    return float(np.sum(_safe_weighted_sum(cf_set.total_cashflows, discount_factors)))


def dirty_price_and_derivative(cf_set: CashflowSet, ytm: float) -> tuple[float, float]:
    base = 1.0 + ytm / cf_set.frequency
    cfs = cf_set.total_cashflows
    with np.errstate(over="ignore"):
        discount_factors = np.power(base, -cf_set.exponents)
        dirty = float(np.sum(_safe_weighted_sum(cfs, discount_factors)))
        deriv_factors = -cf_set.exponents / cf_set.frequency * np.power(base, -cf_set.exponents - 1)
        ddirty = float(np.sum(_safe_weighted_sum(cfs, deriv_factors)))
    return dirty, ddirty


def price_from_yield(bond: Bond, settlement: date, ytm: float) -> PricingResult:
    cf_set = build_cashflow_set(bond, settlement)
    dirty = dirty_price_from_yield(cf_set, ytm)
    clean = dirty - cf_set.accrued_interest
    return PricingResult(bond.bond_id, settlement, ytm, dirty, cf_set.accrued_interest, clean)


class YtmConvergenceError(RuntimeError):
    pass


def solve_ytm(
    bond: Bond,
    settlement: date,
    target_clean_price: float,
    *,
    guess: float = 0.05,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Solve for the yield that reproduces ``target_clean_price``.

    Newton-Raphson with an analytic derivative, falling back to bisection
    whenever an iterate would leave the yield bracket or the derivative is
    too flat -- this keeps the solver robust against adversarial / extreme
    (e.g. deep-discount, near-zero-yield) inputs where naive Newton can
    diverge.
    """
    cf_set = build_cashflow_set(bond, settlement)
    target_dirty = target_clean_price + cf_set.accrued_interest

    lo, hi = -0.999 * cf_set.frequency, 10.0
    dirty_lo = dirty_price_from_yield(cf_set, lo)
    dirty_hi = dirty_price_from_yield(cf_set, hi)
    if not (dirty_hi <= target_dirty <= dirty_lo):
        raise YtmConvergenceError(
            f"target price {target_clean_price} is not attainable for any yield in [{lo}, {hi}]"
        )

    y = guess
    for _ in range(max_iter):
        dirty, ddirty = dirty_price_and_derivative(cf_set, y)
        diff = dirty - target_dirty
        if abs(diff) < tol:
            return y

        if dirty > target_dirty:
            lo = y
        else:
            hi = y

        y_newton = y - diff / ddirty if ddirty != 0 else None
        if y_newton is None or not (lo < y_newton < hi):
            y = (lo + hi) / 2.0
        else:
            y = y_newton

    raise YtmConvergenceError(f"YTM solver failed to converge within {max_iter} iterations")
