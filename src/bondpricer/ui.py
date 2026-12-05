"""Minimal Streamlit UI: load the sample portfolio, show solved YTM/risk
metrics per bond, and plot one bond's price-yield curve with its duration-
based linear approximation overlaid (a visual check of the invariant also
covered by ``tests/test_risk.py``)."""

from __future__ import annotations

import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from bondpricer.io import load_bonds, load_settlement_prices
from bondpricer.pricing import YtmConvergenceError, price_from_yield, solve_ytm
from bondpricer.risk import compute_risk_metrics

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

st.set_page_config(page_title="Bond Pricing Engine", layout="wide")
st.title("High-Precision Bond Pricing Engine")
st.caption("Yubi Engineering Campus Challenge — Problem 1")

bonds_path = os.path.join(DATA_DIR, "sample_bonds.csv")
prices_path = os.path.join(DATA_DIR, "sample_prices.csv")

if not (os.path.exists(bonds_path) and os.path.exists(prices_path)):
    st.error("Sample data not found. Run `make data` (or `python scripts/generate_sample_data.py`) first.")
    st.stop()

bonds = {b.bond_id: b for b in load_bonds(bonds_path)}
settlements = load_settlement_prices(prices_path)

rows = []
for bond_id, (settlement, market_price) in settlements.items():
    bond = bonds[bond_id]
    try:
        ytm = solve_ytm(bond, settlement, market_price)
    except YtmConvergenceError as exc:
        st.warning(f"{bond_id}: {exc}")
        continue
    risk = compute_risk_metrics(bond, settlement, ytm)
    rows.append(
        dict(
            bond_id=bond_id,
            face_value=bond.face_value,
            coupon_rate=bond.coupon_rate,
            frequency=bond.frequency,
            day_count=bond.day_count.value,
            settlement=settlement.isoformat(),
            market_clean_price=round(market_price, 4),
            solved_ytm=round(ytm, 6),
            macaulay_duration=round(risk.macaulay_duration, 4),
            modified_duration=round(risk.modified_duration, 4),
            convexity=round(risk.convexity, 4),
            dv01=round(risk.dv01, 6),
            yield_elasticity=round(risk.yield_elasticity, 4),
        )
    )

df = pd.DataFrame(rows)
st.subheader("Portfolio results")
st.dataframe(df, use_container_width=True, hide_index=True)

st.subheader("Price-yield curve")
selected = st.selectbox("Bond", list(bonds.keys()))
bond = bonds[selected]
settlement, market_price = settlements[selected]

try:
    ytm0 = solve_ytm(bond, settlement, market_price)
    risk0 = compute_risk_metrics(bond, settlement, ytm0)

    yields = np.linspace(max(-0.2, ytm0 - 0.05), ytm0 + 0.05, 100)
    actual_prices = [price_from_yield(bond, settlement, y).dirty_price for y in yields]
    p0 = price_from_yield(bond, settlement, ytm0).dirty_price
    approx_prices = [
        p0 * (1 - risk0.modified_duration * (y - ytm0) + 0.5 * risk0.convexity * (y - ytm0) ** 2)
        for y in yields
    ]

    chart_df = pd.DataFrame(
        {
            "yield": list(yields) * 2,
            "dirty_price": actual_prices + approx_prices,
            "series": ["actual"] * len(yields) + ["duration+convexity approx"] * len(yields),
        }
    )
    chart = (
        alt.Chart(chart_df)
        .mark_line()
        .encode(x="yield", y="dirty_price", color="series", strokeDash="series")
        .properties(height=400)
    )
    st.altair_chart(chart, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Solved YTM", f"{ytm0:.4%}")
    c2.metric("Modified Duration", f"{risk0.modified_duration:.4f}")
    c3.metric("Convexity", f"{risk0.convexity:.4f}")
    c4.metric("DV01", f"{risk0.dv01:.6f}")
except YtmConvergenceError as exc:
    st.error(str(exc))
