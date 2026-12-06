**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine<br>
**Candidate Name:** Chaitanya Thakkar<br>
**Institution & Roll Identifier:** VIT Bhopal University | 23BSA10067<br>
**GitHub Repository Link:** https://github.com/Chaitanya1005/yubi-challenge-23bsa10067/<br>
**Target Commit Hash:** 2120af139fb297344eb5c12feace8eed7df3137a

## 1. Problem Definition

Price fixed-rate bonds deterministically given a term sheet (face value,
coupon, frequency, issue/maturity dates, day-count convention) and either a
flat yield or a market zero curve, handling irregular stub periods, multiple
day-count conventions, accrued interest, and reporting the price's
sensitivity to yield ("price elasticity of demand" — interpreted as
duration/convexity/DV01/elasticity, the standard desk risk measures).

## 2. Solution Approach with Usecase

A trader loads a term sheet and a market clean price. The engine (a)
generates the coupon schedule by rolling backward from maturity so any stub
lands at the front, (b) solves for the yield that reproduces the market
price (Newton-Raphson + bisection fallback), (c) reports clean/dirty price,
accrued interest, and risk metrics. Trade-off: no custom business-day/
holiday calendars — acceptable for a pricing *engine* where calendars are
an upstream concern, flagged explicitly for the defense.

## 3. User Interface Design

A four-tab Streamlit dashboard (`make ui`), each tab driving the engine
live, not a screenshot: **Portfolio** (table + price-yield chart, or upload
your own CSVs); **Price a Bond** (a hand-entered term sheet, priced
instantly); **Yield Shock Scenario** (a slider applies a parallel rate
shock and shows per-bond and aggregate P&L — duration/DV01 made tangible);
**Curve Pricing** (edit a market zero curve, compare against flat-yield
pricing).

## 4. System Architecture & Technical Approach

Pure-Python dataclasses model the term sheet (`schedule.py`); day-count math
(`conventions.py`) is isolated so new conventions are one function. Pricing
(`pricing.py`) separates the *discounting* exponent (actual-day ratio,
convention-agnostic, Street-standard) from *accrual* (the bond's own quoted
convention) — the standard ISMA/ICMA split, kept independently testable.
Risk (`risk.py`) computes Macaulay duration in
closed form from the discounted cash flows, then independently re-derives
modified duration via central finite differences — two different code paths
that must agree, used as a correctness cross-check, not just a result.
Batch pricing (`batch.py`) groups same-frequency bonds into one padded numpy
matrix instead of a Python loop.

## 5. Invariants, Concurrency & Edge Conditions

Non-negotiable invariants, enforced by tests: `clean + accrued == dirty`
always; price strictly decreasing in yield; zero-coupon and par-bond prices
match closed-form textbook formulas to 1e-9 relative tolerance (exact
numerical parity); YTM solver round-trips; closed-form and finite-difference
duration agree to 1e-4; batch pricing matches scalar pricing to 1e-9. Edge
cases covered: leap years, end-of-month roll, front stubs, zero-coupon
bonds, settlement exactly on a coupon date (resets to next period, zero
accrued). No concurrency in this engine — pricing is pure/stateless per
bond, so batch pricing is embarrassingly parallel by construction; no shared
mutable state exists to race on.

## 6. Empirical Benchmarks & Performance Metrics

Environment: Python 3.12, numpy 2.5.5, Apple Silicon, single core. Scalar
single-bond pricing: p50 = 79µs, p95 = 382µs, p99 = 484µs (5,000 random
bonds). Batch throughput held flat across scale — 1,000 bonds: 9,039/s;
10,000 (10x): 8,770/s; 100,000 (100x): 8,784/s — confirming numpy
discounting isn't the bottleneck at scale (see §7). All 58 tests pass;
`make run` completes in ~38s cold / ~2s warm, against a 180s budget.

## 7. Trade-Off Analysis & Scalability Limits

Trade-off: finite-difference risk metrics (vs. a closed-form convexity
derivation) generalize to any schedule/day-count with one implementation,
at the cost of a bump-size assumption (1bp, validated against the
closed-form duration). Bottleneck at 10x/100x scale: throughput does *not*
improve with batch size because **per-bond schedule generation is pure
Python** (date arithmetic, not vectorizable across heterogeneous
issue/maturity dates) and dominates wall time; the numpy discounting matrix
itself is sub-millisecond even at 100k bonds. Remediation: cache schedules
keyed by (issue, maturity, frequency, day_count), since schedules are
static across repricing runs — only yields move intraday — unlocking
another ~5-10x by making the numpy path the true bottleneck.

## 8. AI Assistance Audit Log (Mandatory)

**Tools used:** Claude (Sonnet 5), via Claude Code, for design,
implementation, and tests.

**Flawed output caught and fixed:** The AI's first cut of
`dirty_price_from_yield` computed `cashflows · discount_factors` via a plain
`np.dot`. Hypothesis's randomized adversarial tests (long-dated, monthly-
frequency zero-coupon bonds) drove the YTM-solver's bisection bracket to a
near-degenerate yield (`1 + y/frequency → 0`), overflowing several discount
factors to `+inf`. Because most cash-flow slots in a zero-coupon bond are
exactly `0.0`, IEEE-754 evaluates `0.0 * inf = nan`, silently poisoning the
entire sum — a textbook float trap the AI did not anticipate. Diagnosed via
the test's failing-example output, confirmed by reproducing it standalone,
and fixed by replacing the dot product with a weight-aware sum
(`_safe_weighted_sum`) that treats a zero cash flow as contributing exactly
zero regardless of the paired discount factor's value, applied consistently
across `pricing.py`, `risk.py`, and `batch.py`.
