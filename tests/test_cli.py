import csv
import os

from bondpricer.cli import run


def test_cli_run_end_to_end(tmp_path):
    bonds_path = tmp_path / "bonds.csv"
    prices_path = tmp_path / "prices.csv"
    out_path = tmp_path / "out.csv"

    with open(bonds_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "face_value", "coupon_rate", "frequency", "issue_date", "maturity_date", "day_count"])
        writer.writerow(["B1", "100.0", "0.05", "2", "2024-01-01", "2029-01-01", "30/360"])

    with open(prices_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "settlement_date", "market_clean_price"])
        writer.writerow(["B1", "2026-06-01", "98.25"])

    rows = run(str(bonds_path), str(prices_path), str(out_path))
    assert len(rows) == 1
    assert rows[0]["bond_id"] == "B1"
    assert os.path.exists(out_path)

    with open(out_path, newline="") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 1
    assert reader[0]["bond_id"] == "B1"


def test_cli_run_skips_unattainable_price_gracefully(tmp_path):
    bonds_path = tmp_path / "bonds.csv"
    prices_path = tmp_path / "prices.csv"
    out_path = tmp_path / "out.csv"

    with open(bonds_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "face_value", "coupon_rate", "frequency", "issue_date", "maturity_date", "day_count"])
        writer.writerow(["B1", "100.0", "0.05", "2", "2024-01-01", "2029-01-01", "30/360"])

    with open(prices_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "settlement_date", "market_clean_price"])
        writer.writerow(["B1", "2026-06-01", "-5.0"])  # impossible negative price

    rows = run(str(bonds_path), str(prices_path), str(out_path))
    assert rows == []
