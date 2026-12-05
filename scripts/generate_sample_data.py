"""Generate deterministic (seeded) sample evaluation data: a small, varied
bond portfolio with known market prices and a benchmark market yield curve.

The bonds here are intentionally heterogeneous (frequencies, day-count
conventions, stub periods, a zero-coupon, a long-dated bond) so the sample
run exercises every code path, not just the happy path of one convention.
"""

from __future__ import annotations

import csv
import os
import random
from datetime import date, timedelta

from bondpricer.conventions import DayCount
from bondpricer.pricing import price_from_yield
from bondpricer.schedule import Bond

SEED = 42


def iso(d: date) -> str:
    return d.isoformat()


def main() -> None:
    random.seed(SEED)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    bonds = [
        # bond_id, face, coupon_rate, frequency, issue, maturity, day_count
        ("UST-5Y-SEMI", 100.0, 0.045, 2, date(2024, 2, 15), date(2029, 2, 15), "30/360"),
        ("UST-10Y-ACTACT", 100.0, 0.0375, 2, date(2023, 5, 15), date(2033, 5, 15), "ACT/ACT.ISDA"),
        ("CORP-7Y-QTRLY", 1000.0, 0.0625, 4, date(2022, 11, 1), date(2029, 11, 1), "ACT/365F"),
        ("ZERO-3Y", 100.0, 0.0, 1, date(2024, 1, 1), date(2027, 1, 1), "ACT/360"),
        ("MUNI-STUB-20Y", 5000.0, 0.0525, 2, date(2024, 3, 20), date(2044, 1, 15), "30/360"),
        ("MBS-LIKE-MONTHLY", 100.0, 0.055, 12, date(2023, 1, 1), date(2030, 1, 1), "ACT/360"),
        ("LONGBOND-30Y", 100.0, 0.04, 2, date(2020, 8, 1), date(2050, 8, 1), "ACT/ACT.ISDA"),
        ("HIGHCOUPON-SHORT", 100.0, 0.09, 2, date(2025, 1, 1), date(2027, 7, 1), "30/360"),
    ]

    with open(os.path.join(out_dir, "sample_bonds.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "face_value", "coupon_rate", "frequency", "issue_date", "maturity_date", "day_count"])
        for row in bonds:
            writer.writerow([row[0], row[1], row[2], row[3], iso(row[4]), iso(row[5]), row[6]])

    settlement = date(2026, 12, 1)
    with open(os.path.join(out_dir, "sample_prices.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "settlement_date", "market_clean_price"])
        for bond_id, face, coupon_rate, frequency, issue, maturity, day_count in bonds:
            bond = Bond(
                bond_id=bond_id, face_value=face, coupon_rate=coupon_rate, frequency=frequency,
                issue_date=issue, maturity_date=maturity, day_count=DayCount(day_count),
            )
            # Simulate a "true" market yield near the coupon (a small credit/
            # liquidity spread), then price off it -- this produces a
            # realistic clean price instead of an arbitrary discount to face,
            # so the solved YTM in the demo output is itself realistic.
            true_yield = max(0.01, coupon_rate + random.uniform(-0.015, 0.02))
            fair_price = price_from_yield(bond, settlement, true_yield).clean_price
            noisy_price = fair_price * random.uniform(0.995, 1.005)
            writer.writerow([bond_id, iso(settlement), round(noisy_price, 4)])

    with open(os.path.join(out_dir, "sample_curve.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tenor_years", "zero_rate"])
        for tenor, rate in [(0.25, 0.048), (1, 0.045), (2, 0.043), (5, 0.041), (10, 0.042), (30, 0.044)]:
            writer.writerow([tenor, rate])

    print(f"Wrote sample data to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
