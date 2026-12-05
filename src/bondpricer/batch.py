"""Vectorized batch pricing for high-throughput workloads.

Pricing one bond at a time (``pricing.price_from_yield``) is dominated by
Python-level overhead, not arithmetic. For a batch of N bonds that share a
compounding frequency, this module pads every bond's cash-flow vector to the
batch's max length and prices the whole batch as a single (N x T) numpy
matrix operation, which is the throughput-relevant path benchmarked in
``scripts/benchmark.py``.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from .pricing import _safe_weighted_sum, build_cashflow_set
from .schedule import Bond


def price_batch_yield(
    bonds: list[Bond], settlement: date, ytms: np.ndarray | float
) -> np.ndarray:
    """Dirty-price every bond in ``bonds`` as of ``settlement``.

    Bonds are grouped by frequency (discounting compounds per-period, so
    mixing frequencies in one matrix would be incorrect); each group is
    priced as one padded matrix operation.
    """
    if np.isscalar(ytms):
        ytms = np.full(len(bonds), float(ytms))
    ytms = np.asarray(ytms, dtype=np.float64)
    if len(ytms) != len(bonds):
        raise ValueError("ytms must have the same length as bonds")

    results = np.empty(len(bonds), dtype=np.float64)

    by_frequency: dict[int, list[int]] = {}
    for idx, bond in enumerate(bonds):
        by_frequency.setdefault(bond.frequency, []).append(idx)

    for freq, indices in by_frequency.items():
        cf_sets = [build_cashflow_set(bonds[i], settlement) for i in indices]
        max_len = max(len(cfs.coupon_cashflows) for cfs in cf_sets)

        cfs_matrix = np.zeros((len(indices), max_len), dtype=np.float64)
        exp_matrix = np.ones((len(indices), max_len), dtype=np.float64)  # avoid div-by-0 in padding
        for row, cfs in enumerate(cf_sets):
            n = len(cfs.coupon_cashflows)
            cfs_matrix[row, :n] = cfs.total_cashflows
            exp_matrix[row, :n] = cfs.exponents

        group_ytms = ytms[indices]
        base = 1.0 + group_ytms / freq
        with np.errstate(over="ignore"):
            discount_factors = np.power(base[:, None], -exp_matrix)
            dirty = _safe_weighted_sum(cfs_matrix, discount_factors).sum(axis=1)
        results[indices] = dirty

    return results
