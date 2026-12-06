"""Interactive Streamlit dashboard for the bond pricing engine.

Five tabs, each exercising a different part of the engine live (nothing
here is a canned screenshot):
  1. Portfolio       - the bundled sample portfolio, priced and charted
  2. Price a Bond    - a free-form term sheet entered by hand, priced on the fly
  3. Yield Shock     - a parallel rate-shock scenario applied to the whole book
  4. Curve Pricing   - the market-curve (ZeroCurve) pricing mode, editable live
  5. Engineering Proof - runs the actual pytest suite on demand, in-process
"""

from __future__ import annotations

import io as iomodule
import os
import subprocess
import sys
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from bondpricer.conventions import DayCount
from bondpricer.curve import ZeroCurve, price_from_curve
from bondpricer.io import load_bonds, load_curve, load_settlement_prices
from bondpricer.pricing import YtmConvergenceError, price_from_yield, solve_ytm
from bondpricer.risk import compute_risk_metrics
from bondpricer.schedule import Bond

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data")

st.set_page_config(page_title="Bond Pricing Engine", layout="wide")
# Streamlit reserves extra top margin for its own toolbar by default; we've
# hidden that toolbar (.streamlit/config.toml: client.toolbarMode="minimal"),
# so claw back the now-unused space.
st.markdown("<style>.block-container{padding-top:1.5rem;}</style>", unsafe_allow_html=True)
st.title("High-Precision Bond Pricing Engine")

DAY_COUNT_OPTIONS = [c.value for c in DayCount]


def _price_row(bond: Bond, settlement: date, market_price: float) -> dict | None:
    try:
        ytm = solve_ytm(bond, settlement, market_price)
    except YtmConvergenceError:
        return None
    risk = compute_risk_metrics(bond, settlement, ytm)
    return dict(
        bond_id=bond.bond_id,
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


tab_portfolio, tab_price, tab_shock, tab_curve, tab_proof = st.tabs(
    ["Portfolio", "Price a Bond", "Yield Shock Scenario", "Curve Pricing", "Engineering Proof"]
)

# ---------------------------------------------------------------- Portfolio
with tab_portfolio:
    st.caption("Load the bundled sample portfolio, or upload your own term-sheet / price CSVs.")
    source = st.radio("Data source", ["Sample data", "Upload CSVs"], horizontal=True, key="portfolio_source")

    bonds_list, settlements = None, None
    if source == "Sample data":
        bonds_path = os.path.join(DATA_DIR, "sample_bonds.csv")
        prices_path = os.path.join(DATA_DIR, "sample_prices.csv")
        if os.path.exists(bonds_path) and os.path.exists(prices_path):
            bonds_list = load_bonds(bonds_path)
            settlements = load_settlement_prices(prices_path)
        else:
            st.error("Sample data not found. Run `make data` first.")
    else:
        bonds_file = st.file_uploader("Bonds CSV (bond_id, face_value, coupon_rate, frequency, issue_date, maturity_date, day_count)", type="csv")
        prices_file = st.file_uploader("Settlement prices CSV (bond_id, settlement_date, market_clean_price)", type="csv")
        if bonds_file and prices_file:
            bonds_list = load_bonds(iomodule.StringIO(bonds_file.getvalue().decode("utf-8")))
            settlements = load_settlement_prices(iomodule.StringIO(prices_file.getvalue().decode("utf-8")))

    if bonds_list:
        bonds = {b.bond_id: b for b in bonds_list}
        rows = []
        for bond_id, (settlement, market_price) in settlements.items():
            if bond_id not in bonds:
                continue
            row = _price_row(bonds[bond_id], settlement, market_price)
            if row is None:
                st.warning(f"{bond_id}: market price is not attainable at any yield -- skipped")
                continue
            rows.append(row)

        df = pd.DataFrame(rows)
        st.subheader("Portfolio results")
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("Price-yield curve")
        selected = st.selectbox("Bond", list(bonds.keys()), key="portfolio_chart_bond")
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
    else:
        st.info("Upload both CSVs (or switch to Sample data) to see results.")

# ------------------------------------------------------------- Price a Bond
with tab_price:
    st.caption("Enter any term sheet by hand -- nothing here reads from a file.")
    # Deliberately NOT wrapped in st.form: pricing is sub-millisecond, so
    # every widget recomputes and redisplays immediately -- including the
    # Yield/Market-clean-price mode switch, which needs an immediate rerun
    # to swap the input field (st.form only reruns on submit, which would
    # make that switch feel broken).
    c1, c2, c3 = st.columns(3)
    face_value = c1.number_input("Face value", min_value=0.01, value=100.0)
    coupon_pct = c2.number_input("Coupon rate (%)", min_value=0.0, value=5.0, step=0.125)
    frequency = c3.selectbox("Frequency (payments/yr)", [1, 2, 4, 12], index=1)

    c4, c5, c6 = st.columns(3)
    issue_date = c4.date_input("Issue date", value=date(2024, 1, 1))
    maturity_date = c5.date_input("Maturity date", value=date(2034, 1, 1))
    day_count = DayCount(c6.selectbox("Day-count convention", DAY_COUNT_OPTIONS, index=0))

    c7, c8 = st.columns(2)
    settlement_date = c7.date_input("Settlement date", value=date(2026, 6, 1))
    mode = c8.radio("I know the...", ["Yield", "Market clean price"], horizontal=True)

    if mode == "Yield":
        input_value = st.number_input("Yield (%)", value=5.0, step=0.125)
    else:
        input_value = st.number_input("Market clean price", value=100.0)

    try:
        bond = Bond(
            bond_id="CUSTOM",
            face_value=face_value,
            coupon_rate=coupon_pct / 100.0,
            frequency=frequency,
            issue_date=issue_date,
            maturity_date=maturity_date,
            day_count=day_count,
        )
        if mode == "Yield":
            ytm = input_value / 100.0
            result = price_from_yield(bond, settlement_date, ytm)
        else:
            ytm = solve_ytm(bond, settlement_date, input_value)
            result = price_from_yield(bond, settlement_date, ytm)

        risk = compute_risk_metrics(bond, settlement_date, ytm)

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Clean price", f"{result.clean_price:,.4f}")
        c2.metric("Dirty price", f"{result.dirty_price:,.4f}")
        c3.metric("Accrued interest", f"{result.accrued_interest:,.4f}")

        c4, c5, c6, c7 = st.columns(4)
        c4.metric("YTM", f"{ytm:.4%}")
        c5.metric("Modified Duration", f"{risk.modified_duration:.4f}")
        c6.metric("Convexity", f"{risk.convexity:.4f}")
        c7.metric("DV01", f"{risk.dv01:.6f}")
    except (ValueError, YtmConvergenceError) as exc:
        st.error(f"Could not price this bond: {exc}")

# --------------------------------------------------------- Yield Shock tab
with tab_shock:
    st.caption("Apply a parallel rate shock to the whole sample portfolio and see the P&L -- this is what DV01/duration are *for*.")
    bonds_path = os.path.join(DATA_DIR, "sample_bonds.csv")
    prices_path = os.path.join(DATA_DIR, "sample_prices.csv")

    if os.path.exists(bonds_path) and os.path.exists(prices_path):
        bonds = {b.bond_id: b for b in load_bonds(bonds_path)}
        settlements = load_settlement_prices(prices_path)

        shock_bps = st.slider("Parallel yield shock (basis points)", -300, 300, 100, step=5)
        shock = shock_bps / 10_000.0

        shock_rows = []
        total_before, total_after = 0.0, 0.0
        for bond_id, (settlement, market_price) in settlements.items():
            bond = bonds[bond_id]
            try:
                ytm = solve_ytm(bond, settlement, market_price)
            except YtmConvergenceError:
                continue
            price_before = price_from_yield(bond, settlement, ytm).dirty_price
            price_after = price_from_yield(bond, settlement, ytm + shock).dirty_price
            total_before += price_before
            total_after += price_after
            shock_rows.append(
                dict(
                    bond_id=bond_id,
                    ytm_before=round(ytm, 6),
                    ytm_after=round(ytm + shock, 6),
                    price_before=round(price_before, 4),
                    price_after=round(price_after, 4),
                    pnl=round(price_after - price_before, 4),
                    pnl_pct=round((price_after / price_before - 1) * 100, 3),
                )
            )

        shock_df = pd.DataFrame(shock_rows)
        st.dataframe(shock_df, use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Portfolio value before", f"{total_before:,.2f}")
        c2.metric("Portfolio value after", f"{total_after:,.2f}", delta=f"{total_after - total_before:,.2f}")
        c3.metric("Portfolio P&L %", f"{(total_after / total_before - 1) * 100:.3f}%")

        chart = (
            alt.Chart(shock_df)
            .mark_bar()
            .encode(x="bond_id", y="pnl_pct", color=alt.condition("datum.pnl_pct > 0", alt.value("#2a9d8f"), alt.value("#e63946")))
            .properties(height=350, title=f"P&L % per bond for a {shock_bps:+d}bp parallel shock")
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.error("Sample data not found. Run `make data` first.")

# -------------------------------------------------------------- Curve tab
with tab_curve:
    st.caption("Discount off a market zero-coupon curve instead of a single flat yield (the engine's second pricing mode, `curve.py`).")
    curve_path = os.path.join(DATA_DIR, "sample_curve.csv")
    default_curve_df = (
        pd.read_csv(curve_path) if os.path.exists(curve_path)
        else pd.DataFrame({"tenor_years": [0.25, 1, 2, 5, 10, 30], "zero_rate": [0.048, 0.045, 0.043, 0.041, 0.042, 0.044]})
    )
    st.write("Curve points (editable):")
    curve_df = st.data_editor(default_curve_df, num_rows="dynamic", use_container_width=True, key="curve_editor")

    bonds_path = os.path.join(DATA_DIR, "sample_bonds.csv")
    if os.path.exists(bonds_path):
        bonds = {b.bond_id: b for b in load_bonds(bonds_path)}
        selected = st.selectbox("Bond", list(bonds.keys()), key="curve_bond")
        settlement = st.date_input("Settlement date", value=date(2026, 12, 1), key="curve_settlement")

        try:
            curve = ZeroCurve(curve_df["tenor_years"].to_numpy(dtype=float), curve_df["zero_rate"].to_numpy(dtype=float))
            bond = bonds[selected]
            curve_price = price_from_curve(bond, settlement, curve)

            flat_rate_guess = float(np.interp(5.0, curve_df["tenor_years"], curve_df["zero_rate"]))
            flat_price = price_from_yield(bond, settlement, flat_rate_guess).dirty_price

            c1, c2 = st.columns(2)
            c1.metric("Curve-based dirty price", f"{curve_price:,.4f}")
            c2.metric(f"Flat-yield dirty price (@ {flat_rate_guess:.3%})", f"{flat_price:,.4f}")
            st.caption("The two numbers differ because curve pricing discounts each cash flow at its own tenor's rate (continuous compounding), while flat-yield pricing uses one periodic-compounding rate for every cash flow -- they are deliberately two different, independently-tested pricing modes, not expected to match exactly.")
        except ValueError as exc:
            st.error(f"Invalid curve: {exc}")
    else:
        st.error("Sample data not found. Run `make data` first.")

# ------------------------------------------------------- Engineering Proof
with tab_proof:
    st.caption("Runs the actual test suite right now, in this process -- not a screenshot of a prior run.")
    if st.button("Run test suite now"):
        with st.spinner("Running pytest..."):
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "--color=no"],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
            )
        ok = result.returncode == 0
        (st.success if ok else st.error)(result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "no output")
        with st.expander("Full test output", expanded=not ok):
            st.code(result.stdout + result.stderr)
