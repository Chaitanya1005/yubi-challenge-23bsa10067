"""Throughput and latency benchmark for the pricing engine.

Produces two numbers the SUBMISSION.md Empirical Benchmarks section cites:
  * single-bond pricing latency distribution (p50/p95/p99), scalar path
  * batch (vectorized) throughput in bonds/second at 10x and 100x the
    sample portfolio size, to speak directly to the "identify bottlenecks
    at 10x scale" mandate.
"""

from __future__ import annotations

import json
import random
import time
from datetime import date, timedelta

import numpy as np

from bondpricer.batch import price_batch_yield
from bondpricer.conventions import DayCount
from bondpricer.pricing import price_from_yield
from bondpricer.schedule import Bond

SEED = 7
SETTLEMENT = date(2026, 12, 1)


def random_bond(rng: random.Random, idx: int) -> Bond:
    frequency = rng.choice([1, 2, 4, 12])
    day_count = rng.choice(list(DayCount))
    if day_count is DayCount.ACT_ACT_ICMA:
        day_count = DayCount.ACT_ACT_ISDA  # needs extra period context, skip for synthetic batch
    issue = SETTLEMENT - timedelta(days=rng.randint(30, 3650))
    maturity = issue + timedelta(days=rng.randint(366, 365 * 30))
    if maturity <= SETTLEMENT:
        maturity = SETTLEMENT + timedelta(days=365 * 5)
    return Bond(
        bond_id=f"BENCH-{idx}",
        face_value=rng.uniform(100, 10_000),
        coupon_rate=rng.uniform(0.0, 0.1),
        frequency=frequency,
        issue_date=issue,
        maturity_date=maturity,
        day_count=day_count,
    )


def percentile(values: list[float], pct: float) -> float:
    return float(np.percentile(values, pct))


def benchmark_scalar_latency(bonds: list[Bond], n_calls: int = 5000) -> dict:
    rng = random.Random(SEED)
    sample_bonds = [bonds[rng.randrange(len(bonds))] for _ in range(n_calls)]
    latencies_us = []
    for bond in sample_bonds:
        start = time.perf_counter()
        price_from_yield(bond, SETTLEMENT, 0.05)
        latencies_us.append((time.perf_counter() - start) * 1e6)
    return {
        "n_calls": n_calls,
        "p50_us": percentile(latencies_us, 50),
        "p95_us": percentile(latencies_us, 95),
        "p99_us": percentile(latencies_us, 99),
    }


def benchmark_batch_throughput(n_bonds: int) -> dict:
    rng = random.Random(SEED)
    bonds = [random_bond(rng, i) for i in range(n_bonds)]
    ytms = np.full(n_bonds, 0.05)

    start = time.perf_counter()
    price_batch_yield(bonds, SETTLEMENT, ytms)
    elapsed = time.perf_counter() - start

    return {
        "n_bonds": n_bonds,
        "elapsed_sec": elapsed,
        "throughput_bonds_per_sec": n_bonds / elapsed if elapsed > 0 else float("inf"),
    }


def main() -> None:
    rng = random.Random(SEED)
    base_bonds = [random_bond(rng, i) for i in range(200)]

    results = {
        "scalar_latency": benchmark_scalar_latency(base_bonds),
        "batch_1x_1000": benchmark_batch_throughput(1_000),
        "batch_10x_10000": benchmark_batch_throughput(10_000),
        "batch_100x_100000": benchmark_batch_throughput(100_000),
    }

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
