Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Anshila Pradhan
Institution & Roll Identifier: VIT Bhopal | 23BCE11576
GitHub Repository Link: https://github.com/YOUR_GITHUB_USERNAME/yubi-challenge-anshila-pradhan
Target Commit Hash: 4f5057b400c1bc4f2692eb4fa3412942c0e397b4

## 1. Problem Definition
Institutional debt platforms require a deterministic, auditable bond pricing engine that maps arbitrary term sheets, holiday calendars, and zero-rate curves to exact clean/dirty prices, yields, risk sensitivities, and demand-elasticity projections. Spreadsheet calculators fail on stub periods, month-end leap-year rolls, and business-day shifts, while naive per-bond Python loops cannot scale to portfolio-wide stress shocks. The system must enforce strict mathematical invariants, match QuantLib benchmarks, and run reproducibly inside a minimal container.

## 2. Solution Approach with Use Case
**User Workflow (Primary Issuance & Yield-Shock Sizing):**
1. The analyst executes `make run` (or `make serve` for the interactive dashboard), loading `sample_bonds.json`, `sample_yield_curve.json`, `sample_holidays.json`, and `sample_demand.csv`.
2. Each term sheet is validated into an immutable `BondTermSheet`, generating cash-flow schedules with holidays and stub rules.
3. The engine computes accrued interest, curve/yield prices, implied YTM, modified duration, convexity, DV01, and log-log demand elasticity with 95% Student-$t$ confidence intervals.
4. **Decision:** Under a `+25 bps` yield widening on `IN_GSEC_2031`, price shifts `-1.027%`; applying estimated elasticity (`-2.6300`, 95% CI `[-2.6866, -2.5734]`) projects `+2.702%` demand (`[+2.644%, +2.760%]`), sizing issuance allotment quantitatively.

**Key Decision Trade-Off:** Isolating QuantLib strictly to `requirements-dev.lock` keeps the production container pure Python + NumPy (`~70 MB` layer delta vs. C++ SWIG bindings) while retaining full QuantLib verification in CI.

## 3. User Interface Design
The engine exposes two dependency-free interfaces:
1. **CLI (`bond-engine`)**: Subcommands `evaluate`, `price`, `ytm`, `batch`, `elasticity`, and `serve` emit aligned financial tables or `--json` payloads, trapping `ValidationError` into concise `stderr` diagnostics with exit code `1`.
2. **Interactive Web UI (`bond-engine serve`)**: Built on `http.server` with zero external packages, providing preset bond selection, live curve/yield/YTM valuation, risk cards, and full cash-flow schedule inspection at `http://127.0.0.1:8000`.

## 4. System Architecture & Technical Approach
Core logic resides in pure functions over immutable `@dataclass(frozen=True)` models (`models.py`):
- **Schedules & Day Counts (`calendar.py`, `daycount.py`, `schedule.py`)**: Unadjusted accrual dates pair with adjusted payment dates (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`), supporting `30/360` US, `Act/365F`, and `Act/Act ICMA` (Rule 251) across `ANNUAL`/`SEMIANNUAL`/`QUARTERLY`/`MONTHLY`/`ZERO` bonds, front/back short/long stubs, and `end_of_month` leap-year rolls.
- **Pricing & YTM (`curve.py`, `pricing.py`)**: Linear zero-rate interpolation (`CONTINUOUS`/`ANNUAL`/`SEMIANNUAL`/`SIMPLE`); YTM inversion uses analytical `dP/dy` Newton-Raphson inside a monotonic bracket `[y_lo, y_hi]` with bisection fallback.
- **Batch & Elasticity (`batch.py`, `elasticity.py`)**: `CompiledBatch` packs heterogeneous schedules into contiguous `(N, K)` `float64` NumPy arrays using single-bond primitives, guaranteeing exact parity. OLS elasticity ($\ln Q = \alpha + \varepsilon \ln P$) uses a pure-Python Lentz incomplete-beta Student-$t$ inverse CDF, removing SciPy from runtime.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** Strict yield monotonicity ($P(y_2) < P(y_1)$ for $y_2 > y_1$), `dirty = clean + accrued`, YTM round-trip accuracy (`< 1e-10`), batch-vs-single parity (`< 1e-10`), and QuantLib agreement (`< 1e-6`).
- **Concurrency:** Stateless pure functions and frozen dataclasses ensure thread safety across `ThreadingHTTPServer` and parallel workers.
- **Edge Cases Tested:** `2024-02-29` leap-year EOM rolls, holidays shifting month-end dates (`ModifiedFollowing`), short/long front/back stubs, zero-coupon bonds, and negative/distressed (`-2%` to `+85%`) yields via Hypothesis.

## 6. Empirical Benchmarks & Performance Metrics
Measured inside the pinned `python:3.12.7-slim-bookworm` container (`numpy==2.1.3`, Apple Silicon Docker Desktop Linux VM) on `data/`:
- **Batch Stress Throughput:** `100,000` valuations (`2,000` heterogeneous bonds × `50` yield shocks) in **`24.15 ms`** (`4,141,323 val/sec` in Docker; `14.26 ms` / `7.01M val/sec` native macOS).
- **Numerical Accuracy:** Max Price/YTM round-trip error `2.011e-11`; curve batch diff `0.000e+00`; yield batch diff `2.011e-11`; `24/24` pytest + QuantLib tests pass in `< 1s`.
- **Baseline Assumptions:** Constant-elasticity OLS assumes exogenous price variation (`n = 20`, $R^2 = 0.9981$); single deterministic zero curve with flat boundary extrapolation.

## 7. Trade-Off Analysis & Scalability Limits
Dense `(N, K)` padding trades minor zero-masked memory for contiguous SIMD NumPy reductions—optimal up to `~10^5` bonds when max periods `K <= 360`. At **10× scale** (`20,000+` bonds), `CompiledBatch.compile` becomes Python-date-loop bound rather than NumPy bound. **Remediation:** Pre-hash `(issue, maturity, freq, day_count, bdc, stub, eom)` schedule templates, parallelize compilation via `ProcessPoolExecutor`, or vectorize date offsets with `numpy.datetime64[D]`.

## 8. AI Assistance Audit Log
- **Tools Used:** Antigravity AI coding assistant (Gemini) for scaffolding, test generation, and Dockerization.
- **Bug Diagnosis & Fix:** The initial `Act/Act ICMA` helper passed `end_of_month=True` while stepping notional reference periods backward/forward inside `year_fraction`, producing an `8.27e-4` dirty-price mismatch vs. QuantLib (`104.0429` vs. `104.0438`) on EOM leap-year bonds with holiday-shifted payments (`2024-02-29`–`2029-02-28`). Cross-checking step-by-step against QuantLib `ActualActual(ISMA)` revealed QuantLib uses plain calendar-month stepping inside `yearFraction` and `end_of_month` only in `Schedule`. Fixing `_act_act_icma` achieved `< 1e-6` agreement across all 8 QuantLib tests.
