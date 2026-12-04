Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Anshila Pradhan
Institution & Roll Identifier: VIT Bhopal | 23BCE11576
GitHub Repository Link: [URL]
Target Commit Hash: [SHA]

## 1. Problem Definition

Fixed-income desks and institutional bond marketplaces require a deterministic, auditable engine that translates heterogeneous bond term sheets, holiday calendars, and zero-rate curves into exact prices, yields, risk sensitivities, and demand-impact projections. Ad-hoc spreadsheet calculators fail on stub periods, month-end leap-year rolls, and business-day shifts, while naive loops cannot scale to portfolio-wide stress testing. Furthermore, pricing engines must guarantee mathematical invariants (yield monotonicity, dirty-clean-accrued identity, single-vs-batch parity) and align with industry benchmarks such as QuantLib while keeping production containers minimal and free of heavy C++ bindings.

## 2. Solution Approach

### Architecture & Design Decisions
The engine is structured in `src/bond_engine/` around short, pure functions and immutable `@dataclass(frozen=True)` domain models with zero global mutable state:

1. **Strict Input Validation (`models.py`, `io.py`)**: JSON and CSV loaders validate finite numeric bounds, date ordering, zero-coupon constraints (`coupon_rate == 0`), and enum values at the boundary, surfacing clear contextual `ValidationError` messages.
2. **Schedule & Day-Count Engine (`calendar.py`, `daycount.py`, `schedule.py`)**: Separates unadjusted accrual periods from business-day-adjusted payment dates (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`). Supports `30/360` (US Bond Basis), `Act/365F`, and `Act/Act ICMA` (Rule 251) across regular schedules, `SHORT/LONG` front/back stubs, explicit stub dates, `end_of_month` preservation, and leap-year Feb 29 rolls.
3. **Single-Bond Valuation & YTM (`pricing.py`, `curve.py`)**: Prices cash flows from either yield-to-maturity or a linearly interpolated zero curve (`CONTINUOUS`, `ANNUAL`, `SEMIANNUAL`, `SIMPLE`), computing analytical Macaulay/modified duration, convexity, and DV01. YTM inversion uses analytical-derivative Newton-Raphson inside a guaranteed monotonic bracket with automatic bisection fallback, converging across negative, near-zero, and distressed yields.
4. **Vectorized NumPy Batch Kernel (`batch.py`)**: `CompiledBatch.compile` reuses the exact single-bond schedule and day-count primitives once to construct contiguous `(N, K)` `float64` cash-flow and time tensors. Vectorized NumPy evaluation matches single-bond pricing within `1e-11` while sustaining ~5.8M valuations/sec (100,000 shock valuations in ~17 ms).
5. **Demand Elasticity (`elasticity.py`)**: Estimates constant price elasticity ($\ln Q = \alpha + \varepsilon \ln P$) via OLS with exact two-sided Student-$t$ confidence intervals computed via a pure-Python regularized incomplete beta solver—eliminating SciPy from the runtime container.

### Use Case: Primary Bond Issuance & Yield-Shock Demand Sizing
1. **User Steps**: A debt capital markets analyst runs `make run` (executing `bond-engine evaluate --data-dir data` inside the pinned `python:3.12.7-slim-bookworm` container). The engine ingests a 6-bond mixed portfolio (`sample_bonds.json`), Mumbai holiday calendar (`sample_holidays.json`), sovereign/corporate zero curve (`sample_yield_curve.json`), and historical order-book demand (`sample_demand.csv`).
2. **System Output**: It produces clean/dirty prices, accrued interest, implied YTM, duration, convexity, DV01, verifies round-trip and batch parity, benchmarks 100,000 shock valuations, and estimates demand elasticity ($\hat{\varepsilon} = -2.6300$, 95% CI $[-2.6866, -2.5734]$).
3. **Decision**: Applying a `+25 bps` yield widening to the benchmark `IN_GSEC_2031` bond yields a `-1.027%` clean-price move, projecting a `+2.702%` investor demand increase (95% CI $[+2.644\%, +2.760\%]$)—enabling the desk to size issuance allotment and spread guidance quantitatively.

### Verification & Limitations
All 22 automated `pytest` tests—including Hypothesis property tests and QuantLib cross-validation across all three day-count conventions, stubs, EOM leap years, holidays, zero-coupon bonds, and `ZeroCurve` pricing—pass within `< 1e-6` tolerance. QuantLib is isolated strictly to `requirements-dev.lock` and the `test` Docker stage. Unsupported features (floating/callable/amortizing bonds, `Act/360`, curve bootstrapping, ex-dividend rules, and instrumental-variable demand models) are explicitly documented as limitations in `README.md`.
