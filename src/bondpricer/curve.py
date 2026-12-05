"""A minimal zero-coupon yield curve for market-data-driven (OAS=0) pricing.

This is the engine's second pricing mode, alongside the flat-yield mode in
``pricing.py``: instead of a single YTM, each cashflow is discounted off a
continuously-compounded zero curve bootstrapped-free (rates supplied
directly as market data) with piecewise-linear interpolation in tenor.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .pricing import build_cashflow_set
from .schedule import Bond


@dataclass(frozen=True)
class ZeroCurve:
    tenors: np.ndarray   # years, strictly increasing
    rates: np.ndarray    # continuously-compounded zero rates, decimal

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.rates) or len(self.tenors) == 0:
            raise ValueError("tenors and rates must be the same non-zero length")
        if np.any(np.diff(self.tenors) <= 0):
            raise ValueError("tenors must be strictly increasing")

    def zero_rate(self, t: float) -> float:
        t_clamped = min(max(t, self.tenors[0]), self.tenors[-1])
        return float(np.interp(t_clamped, self.tenors, self.rates))

    def discount_factor(self, t: float) -> float:
        if t <= 0:
            return 1.0
        return float(np.exp(-self.zero_rate(t) * t))


def price_from_curve(bond: Bond, settlement: date, curve: ZeroCurve) -> float:
    """Dirty price discounting each cashflow off ``curve`` instead of a
    single flat yield. Cashflow timing (``t`` in years from settlement)
    uses ACT/365F, independent of the bond's own accrual day count, since
    curve tenors are themselves conventionally ACT/365F."""
    cf_set = build_cashflow_set(bond, settlement)
    # Recover each cashflow's payment date is not retained on CashflowSet,
    # so reconstruct timing from the exponents (periods from settlement)
    # converted to years via the bond's frequency -- consistent with how
    # the flat-yield pricer already measures time.
    years_from_settlement = cf_set.exponents / cf_set.frequency
    dfs = np.array([curve.discount_factor(t) for t in years_from_settlement])
    return float(np.dot(cf_set.total_cashflows, dfs))
