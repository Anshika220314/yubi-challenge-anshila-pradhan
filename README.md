# High-Precision Bond Pricing Engine

Deterministic, high-throughput bond pricing, risk analytics, vectorized batch valuation, and demand elasticity engine built for the **Yubi Engineering Campus Challenge (Problem 1)**.

## Architecture & Module Layout

```
yubi-challenge-anshila-pradhan/
├── src/bond_engine/
│   ├── models.py      # Immutable validated domain types, enums, and ValidationError
│   ├── calendar.py    # Holiday calendar, leap-year helpers, business-day rules, EOM shifting
│   ├── daycount.py    # 30/360 (US/Bond Basis), Act/365F, Act/Act ICMA (Rule 251)
│   ├── schedule.py    # Coupon/principal schedule generator with stubs, EOM, and holidays
│   ├── curve.py       # Validated zero-rate yield curve with linear interpolation
│   ├── pricing.py     # Accrued interest, yield/curve pricing, Newton+bisection YTM, risk
│   ├── batch.py       # Compiled rectangular NumPy cash-flow tensors & vectorized valuation
│   ├── elasticity.py  # Log-log OLS price elasticity of demand + exact Student-t CI
│   ├── io.py          # Strict JSON/CSV loaders for term sheets, curves, holidays, demand
│   ├── cli.py         # Subcommands: price, ytm, batch, elasticity, evaluate, serve
│   └── web.py         # Zero-dependency interactive web UI and JSON API server
├── tests/             # Unit, edge-case, Hypothesis property, and QuantLib agreement tests
├── data/              # Sample portfolio, zero curve, holiday calendar, and demand CSV
├── Dockerfile         # Multi-stage pinned Python 3.12.7 container (prod excludes QuantLib)
├── pyproject.toml     # Pinned build and dependency configuration
├── requirements.lock  # Exact pinned production runtime dependencies
├── requirements-dev.lock # Exact pinned test dependencies (pytest, Hypothesis, QuantLib)
└── Makefile           # One-command build, run, and test targets
```

### Execution Flow

1. **Ingestion & Validation (`io.py`, `models.py`)**: Term sheets, yield curves, holiday calendars, and demand samples are parsed into immutable dataclasses (`BondTermSheet`, `YieldCurve`, `HolidayCalendar`), rejecting malformed dates, invalid frequencies/day-counts, non-finite numbers, or zero-coupon bonds with non-zero coupons via `ValidationError`.
2. **Schedule & Day-Count Engine (`calendar.py`, `daycount.py`, `schedule.py`)**: Generates unadjusted accrual periods (supporting `SHORT_FRONT`, `LONG_FRONT`, `SHORT_BACK`, `LONG_BACK`, explicit stub dates, `end_of_month`, and leap-year Feb 29 preservation) with business-day-adjusted payment dates (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`) and ICMA reference periods.
3. **Single-Bond Valuation & Risk (`pricing.py`)**: Computes accrued interest, dirty/clean prices from yield or zero curve, analytical Macaulay/modified duration, convexity, DV01, and YTM via safeguarded Newton-Raphson with strict bracketed bisection fallback.
4. **Vectorized Batch Kernel (`batch.py`)**: `CompiledBatch.compile` builds contiguous `(N, K)` NumPy `float64` cash-flow amount and discount-time matrices using the single-bond schedule/day-count primitives—guaranteeing exact parity (`< 1e-10`) while pricing 100,000 bond-shock valuations in milliseconds.
5. **Demand Elasticity (`elasticity.py`)**: Fits $\ln Q = \alpha + \varepsilon \ln P$ via OLS with exact Student-$t$ confidence intervals (using an exact regularized incomplete beta implementation) and transmits yield shocks through duration/convexity to projected demand moves.

## Quickstart & Run Commands

### One-Command End-to-End Evaluation (Docker)
```bash
make run
```
Builds the pinned `python:3.12.7-slim-bookworm` production container (`requirements.lock`, without QuantLib) and runs `bond-engine evaluate --data-dir data` end-to-end on the sample portfolio, curve, holidays, and demand observations.

### Run Containerized Test Suite (including QuantLib Cross-Validation)
```bash
make test
```

### Launch Interactive Web UI (Docker)
```bash
make serve
```
Starts the zero-dependency web dashboard at `http://127.0.0.1:8000` for interactive curve/yield/YTM pricing, risk inspection, and schedule visualization.

### Local CLI Usage (Python 3.12 Virtual Environment)
```bash
# End-to-end sample evaluation
make run-local

# Run full pytest + Hypothesis + QuantLib suite locally
make test-local

# Price bonds from a yield curve
.venv/bin/python -m bond_engine price \
  --bonds data/sample_bonds.json \
  --curve data/sample_yield_curve.json \
  --holidays data/sample_holidays.json \
  --settlement 2026-06-15

# Solve YTM from clean price
.venv/bin/python -m bond_engine ytm \
  --bonds data/sample_bonds.json \
  --bond-id IN_GSEC_2031 \
  --price 99.31828 \
  --settlement 2026-06-15 \
  --holidays data/sample_holidays.json

# Estimate price elasticity with 95% CI
.venv/bin/python -m bond_engine elasticity --samples data/sample_demand.csv --confidence 0.95
```

## Supported Scope & Explicit Limitations

- **Supported**: Fixed-coupon (`ANNUAL`, `SEMIANNUAL`, `QUARTERLY`, `MONTHLY`) and `ZERO`-coupon bullet bonds; `30/360` (US/Bond Basis), `Act/365F`, and `Act/Act ICMA`; holiday calendars, all 5 standard business-day rules, front/back short/long stubs, month-end, and leap years; curve and yield pricing; safeguarded YTM; analytical duration, convexity, DV01; NumPy batch pricing; log-log demand elasticity with Student-$t$ CI.
- **Limitations**:
  1. Bullet fixed-rate and zero-coupon structures only (no floating-rate notes, inflation-linked, amortizing/sinkable, or callable/putable/convertible bonds).
  2. Day-count conventions exclude `Act/360`, `30E/360`, and `Act/Act ISDA`.
  3. Single deterministic zero curve with linear zero-rate interpolation and flat boundary extrapolation (no curve bootstrapping, Nelson-Siegel fitting, or credit-spread hazard models).
  4. Ex-dividend cutoffs, taxation/withholding, and simultaneous-equation instrumental variables for demand estimation are out of scope.
