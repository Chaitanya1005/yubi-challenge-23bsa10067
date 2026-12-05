"""Price-sensitivity ("price elasticity of demand") metrics.

Two independent derivations are provided for duration, deliberately, so one
can be cross-checked against the other as a correctness invariant:
  * ``macaulay_duration`` / ``modified_duration_closed_form`` -- the exact,
    textbook closed-form expressions from the cash-flow/discount-factor
    decomposition already computed for pricing.
  * ``modified_duration`` / ``convexity`` / ``dv01`` / ``yield_elasticity``
    -- central finite differences of the pricing function itself. This
    generalizes to any day-count/stub configuration without deriving a
    separate closed form, at the cost of one extra basis-point-scale
    assumption (``bump``), which is documented and defaulted conservatively.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .pricing import _safe_weighted_sum, build_cashflow_set, dirty_price_from_yield
from .schedule import Bond

DEFAULT_BUMP = 1e-4  # 1 basis point


@dataclass(frozen=True)
class RiskMetrics:
    bond_id: str
    ytm: float
    macaulay_duration: float
    modified_duration: float
    modified_duration_fd: float
    convexity: float
    dv01: float
    yield_elasticity: float


def macaulay_duration(bond: Bond, settlement: date, ytm: float) -> float:
    cf_set = build_cashflow_set(bond, settlement)
    f = cf_set.frequency
    base = 1.0 + ytm / f
    with np.errstate(over="ignore"):
        dfs = base ** (-cf_set.exponents)
        cfs = cf_set.total_cashflows
        pv = _safe_weighted_sum(cfs, dfs)
        dirty = float(pv.sum())
        time_years = cf_set.exponents / f
        return float((time_years * pv).sum() / dirty)


def modified_duration_closed_form(bond: Bond, settlement: date, ytm: float) -> float:
    cf_set = build_cashflow_set(bond, settlement)
    mac = macaulay_duration(bond, settlement, ytm)
    return mac / (1.0 + ytm / cf_set.frequency)


def compute_risk_metrics(bond: Bond, settlement: date, ytm: float, bump: float = DEFAULT_BUMP) -> RiskMetrics:
    cf_set = build_cashflow_set(bond, settlement)
    p0 = dirty_price_from_yield(cf_set, ytm)
    p_up = dirty_price_from_yield(cf_set, ytm + bump)
    p_down = dirty_price_from_yield(cf_set, ytm - bump)

    mod_dur_fd = -(p_up - p_down) / (2 * bump * p0)
    convexity = (p_up - 2 * p0 + p_down) / (bump ** 2 * p0)
    dv01 = -(p_up - p_down) / 2.0
    elasticity = ((p_up - p_down) / (2 * bump)) * (ytm / p0) if ytm != 0 else float("nan")

    mac = macaulay_duration(bond, settlement, ytm)
    mod_dur_closed = mac / (1.0 + ytm / cf_set.frequency)

    return RiskMetrics(
        bond_id=bond.bond_id,
        ytm=ytm,
        macaulay_duration=mac,
        modified_duration=mod_dur_closed,
        modified_duration_fd=mod_dur_fd,
        convexity=convexity,
        dv01=dv01,
        yield_elasticity=elasticity,
    )
