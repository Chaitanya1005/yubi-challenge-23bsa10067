"""CLI entrypoint: price a portfolio of bonds against market settlement
prices, solving for YTM and reporting risk metrics for each."""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date

from .io import load_bonds, load_settlement_prices
from .pricing import YtmConvergenceError, solve_ytm
from .risk import compute_risk_metrics


def run(bonds_path: str, prices_path: str, out_path: str) -> list[dict]:
    bonds = {b.bond_id: b for b in load_bonds(bonds_path)}
    settlements = load_settlement_prices(prices_path)

    rows = []
    for bond_id, (settlement, market_price) in settlements.items():
        bond = bonds[bond_id]
        try:
            ytm = solve_ytm(bond, settlement, market_price)
        except YtmConvergenceError as exc:
            print(f"warning: {bond_id}: {exc}", file=sys.stderr)
            continue
        risk = compute_risk_metrics(bond, settlement, ytm)
        rows.append(
            {
                "bond_id": bond_id,
                "settlement": settlement.isoformat(),
                "market_clean_price": market_price,
                "solved_ytm": ytm,
                "macaulay_duration": risk.macaulay_duration,
                "modified_duration": risk.modified_duration,
                "modified_duration_fd": risk.modified_duration_fd,
                "convexity": risk.convexity,
                "dv01": risk.dv01,
                "yield_elasticity": risk.yield_elasticity,
            }
        )

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="High-precision bond pricing engine")
    parser.add_argument("--bonds", required=True, help="Path to bonds term-sheet CSV")
    parser.add_argument("--prices", required=True, help="Path to settlement/market-price CSV")
    parser.add_argument("--out", required=True, help="Path to write results CSV")
    args = parser.parse_args()

    rows = run(args.bonds, args.prices, args.out)
    print(f"Priced {len(rows)} bonds -> {args.out}")
    for row in rows:
        print(
            f"  {row['bond_id']}: YTM={row['solved_ytm']:.6f} "
            f"ModDur={row['modified_duration']:.4f} Convexity={row['convexity']:.4f} "
            f"DV01={row['dv01']:.6f}"
        )


if __name__ == "__main__":
    main()
