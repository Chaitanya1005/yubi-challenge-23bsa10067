# bondpricer — High-Precision Bond Pricing Engine

Yubi Engineering Campus Challenge — **Problem 1**: a deterministic,
high-throughput bond pricing engine handling market-data-driven discounting,
complex term-sheet conventions, day-count fractions, cash-flow schedules and
price elasticity of demand.

## Run it (one command)

```bash
make run
```

This creates a local virtualenv, installs exactly-pinned dependencies,
generates the sample evaluation portfolio, runs the full automated test
suite (58 tests, including property-based adversarial tests), and prices
the sample portfolio end-to-end, writing `out/results.csv`. Cold (first
run, fresh dependency install): **~35–40 seconds**. Warm: **~2 seconds**.
Both are well inside the 3-minute budget.

A container path is also provided:

```bash
make docker-build
make docker-run
```

Other targets: `make test` (tests only), `make data` (regenerate sample
data), `make bench` (performance benchmark), `make ui` (interactive
Streamlit dashboard — see below).

### `make ui` — the interactive dashboard

Five tabs, each driving a different part of the engine live:

1. **Portfolio** — the sample portfolio priced and charted, or upload your
   own bonds/prices CSVs
2. **Price a Bond** — a free-form term sheet entered by hand, priced
   instantly (no file required)
3. **Yield Shock Scenario** — a slider applies a parallel rate shock
   (-300bp to +300bp) to the whole book and shows the resulting P&L per
   bond and in aggregate — this is what duration/DV01 are *for*
4. **Curve Pricing** — an editable market zero curve, pricing a chosen bond
   off it (the engine's second, market-data-driven pricing mode) side by
   side with flat-yield pricing
5. **Engineering Proof** — a button that runs the actual `pytest` suite, in
   process, right now — not a static screenshot of a prior run

## Problem interpretation

"Price elasticity of demand" is not a standard fixed-income term; it is
interpreted here as **price sensitivity to yield** — the full family of
duration/convexity/DV01/yield-elasticity risk measures a trading desk
actually uses to answer "how much does demand (price) move per unit move in
the rate." See `SUBMISSION.md` for the full justification.

## Architecture

```
src/bondpricer/
├── conventions.py   # Day-count year-fraction math: 30/360, ACT/360,
│                    #   ACT/365F, ACT/ACT.ISDA, ACT/ACT.ICMA
├── schedule.py       # Bond term-sheet model + cash-flow schedule
│                    #   generation (backward roll from maturity, EOM
│                    #   roll, front-stub detection)
├── pricing.py        # Present value, clean/dirty price, accrued interest,
│                    #   and a Newton-Raphson + bisection YTM solver
├── risk.py           # Macaulay/modified duration (closed-form, cross-
│                    #   checked against finite-difference), convexity,
│                    #   DV01, yield elasticity
├── curve.py          # Second pricing mode: discount off a market zero
│                    #   curve instead of a single flat yield
├── batch.py          # Vectorized (numpy, padded-matrix) batch pricing for
│                    #   high-throughput portfolios
├── io.py             # CSV loaders for term sheets / settlement prices / curve
├── cli.py            # `bondpricer` CLI entrypoint
└── ui.py             # Minimal Streamlit dashboard

tests/                # 58 tests: per-module unit tests, closed-form
                       # numerical-parity tests, and Hypothesis property-
                       # based adversarial/invariant tests (98% line coverage)
scripts/
├── generate_sample_data.py  # Seeded, varied sample portfolio + curve
└── benchmark.py             # Latency percentile + throughput benchmark
data/                  # Sample bonds / settlement prices / zero curve (generated)
```

### Data flow

1. **`schedule.py`** turns a term sheet into a list of accrual periods by
   rolling backward from maturity (so any irregular stub lands at the
   *front* of the bond's life, matching real term sheets), with
   end-of-month-date preservation.
2. **`pricing.py`** locates the period a settlement date falls in, prices
   every future cash flow with a standard Street-convention fractional
   first-period weight `w`, and separately computes accrued interest using
   the bond's own quoted day-count convention. `clean = dirty - accrued`
   always holds by construction.
3. **`risk.py`** derives Macaulay duration in closed form from the same
   discounted-cash-flow decomposition, and cross-validates it against an
   independently-computed central-finite-difference modified duration —
   two different code paths agreeing is itself a correctness check.
4. **`batch.py`** groups bonds by compounding frequency and prices each
   group as one padded `(bonds × periods)` numpy matrix operation instead
   of a Python loop per bond, for throughput at scale.

## Testing philosophy

Beyond per-module unit tests, `tests/test_invariants.py` uses
[Hypothesis](https://hypothesis.readthedocs.io/) to generate **random**
term sheets (random face value, coupon, frequency, day count, maturity,
settlement date, yield) and assert the invariants that must hold for *any*
valid bond — clean+accrued=dirty, price monotonically decreasing in yield,
no NaN/negative prices, YTM round-trips, and batch pricing matching scalar
pricing exactly. This is the "dynamic & adversarial generalization" check:
there is no bond-specific lookup table anywhere in the engine for a test to
overfit to. See `SUBMISSION.md`'s AI Assistance Audit Log for a concrete
numerical bug this approach caught.

## Requirements

- Python ≥3.11 (the Makefile auto-detects `python3.13`/`3.12`/`3.11` on
  `PATH`, falling back to `python3`)
- No internet access needed beyond the initial `pip install` of pinned
  dependencies (`requirements.txt` / `requirements-dev.txt` / `requirements-ui.txt`)
