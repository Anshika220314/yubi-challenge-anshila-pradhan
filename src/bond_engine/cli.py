"""Command-line interface for the Yubi High-Precision Bond Pricing Engine."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np

from bond_engine.batch import CompiledBatch, price_batch_from_curve, price_batch_from_yield
from bond_engine.calendar import HolidayCalendar
from bond_engine.elasticity import estimate_price_elasticity
from bond_engine.io import (
    load_bond_term_sheets,
    load_demand_samples,
    load_holiday_calendar,
    load_yield_curve,
)
from bond_engine.models import PricingResult, ValidationError
from bond_engine.pricing import price_from_curve, price_from_yield, yield_to_maturity


def _parse_iso_date(raw: str) -> date:
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValidationError(f"Invalid ISO date '{raw}'; expected YYYY-MM-DD.") from exc


def _result_to_dict(res: PricingResult) -> dict[str, object]:
    payload = asdict(res)
    payload["settlement_date"] = res.settlement_date.isoformat()
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bond-engine",
        description="Deterministic, high-throughput bond pricing and demand elasticity engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # price
    p_price = sub.add_parser("price", help="Price one or more bonds from yield or yield curve.")
    p_price.add_argument("--bonds", type=Path, required=True, help="Path to bond term sheets (.json or .csv).")
    p_price.add_argument("--settlement", type=str, required=True, help="Settlement date (YYYY-MM-DD).")
    group = p_price.add_mutually_exclusive_group(required=True)
    group.add_argument("--yield", dest="ytm", type=float, help="Annualized YTM (decimal, e.g. 0.0725).")
    group.add_argument("--curve", type=Path, help="Path to yield curve (.json or .csv).")
    p_price.add_argument("--holidays", type=Path, default=None, help="Optional holiday calendar path.")
    p_price.add_argument("--json", action="store_true", help="Emit JSON output.")

    # ytm
    p_ytm = sub.add_parser("ytm", help="Solve yield-to-maturity from a bond price.")
    p_ytm.add_argument("--bonds", type=Path, required=True, help="Path to bond term sheets (.json or .csv).")
    p_ytm.add_argument("--bond-id", type=str, default=None, help="Target bond_id if file has multiple bonds.")
    p_ytm.add_argument("--price", type=float, required=True, help="Observed market price.")
    p_ytm.add_argument("--dirty", action="store_true", help="Interpret --price as dirty price (default: clean).")
    p_ytm.add_argument("--settlement", type=str, required=True, help="Settlement date (YYYY-MM-DD).")
    p_ytm.add_argument("--holidays", type=Path, default=None, help="Optional holiday calendar path.")
    p_ytm.add_argument("--json", action="store_true", help="Emit JSON output.")

    # batch
    p_batch = sub.add_parser("batch", help="Run vectorized NumPy batch pricing and throughput benchmark.")
    p_batch.add_argument("--bonds", type=Path, required=True, help="Path to bond term sheets (.json or .csv).")
    p_batch.add_argument("--settlement", type=str, required=True, help="Settlement date (YYYY-MM-DD).")
    b_group = p_batch.add_mutually_exclusive_group(required=True)
    b_group.add_argument("--yield", dest="ytm", type=float, help="Annualized YTM applied to all bonds.")
    b_group.add_argument("--curve", type=Path, help="Path to yield curve (.json or .csv).")
    p_batch.add_argument("--holidays", type=Path, default=None, help="Optional holiday calendar path.")
    p_batch.add_argument("--repeat", type=int, default=1, help="Repeat portfolio N times for stress timing.")
    p_batch.add_argument("--json", action="store_true", help="Emit JSON output.")

    # elasticity
    p_el = sub.add_parser("elasticity", help="Estimate price elasticity of demand with confidence interval.")
    p_el.add_argument("--samples", type=Path, required=True, help="Path to demand observations (.csv or .json).")
    p_el.add_argument("--confidence", type=float, default=0.95, help="Confidence level (default: 0.95).")
    p_el.add_argument("--json", action="store_true", help="Emit JSON output.")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run end-to-end evaluation pipeline on sample data.")
    p_eval.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing sample data.")
    p_eval.add_argument("--settlement", type=str, default="2026-06-15", help="Evaluation settlement date.")
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output.")

    # serve
    p_serve = sub.add_parser("serve", help="Start the interactive local web UI.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8000, help="Listen port (default: 8000).")
    p_serve.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing sample data.")

    return parser


def _cmd_price(args: argparse.Namespace) -> int:
    bonds = load_bond_term_sheets(args.bonds)
    settlement = _parse_iso_date(args.settlement)
    cal = load_holiday_calendar(args.holidays) if args.holidays else HolidayCalendar()

    if args.curve is not None:
        curve = load_yield_curve(args.curve, anchor_date=settlement)
        results = [price_from_curve(b, curve, settlement, calendar=cal) for b in bonds]
    else:
        results = [price_from_yield(b, args.ytm, settlement, calendar=cal) for b in bonds]

    if args.json:
        print(json.dumps([_result_to_dict(r) for r in results], indent=2))
        return 0

    print(
        f"{'Bond ID':<18} {'Dirty':>11} {'Clean':>11} {'Accrued':>10} "
        f"{'YTM %':>9} {'ModDur':>9} {'Convex':>9} {'DV01':>9}"
    )
    print("-" * 92)
    for r in results:
        ytm_pct = f"{r.ytm * 100:.4f}" if r.ytm is not None else "n/a"
        mod_d = f"{r.modified_duration:.4f}" if r.modified_duration is not None else "n/a"
        conv = f"{r.convexity:.4f}" if r.convexity is not None else "n/a"
        dv01 = f"{r.dv01:.5f}" if r.dv01 is not None else "n/a"
        print(
            f"{r.bond_id:<18} {r.dirty_price:11.6f} {r.clean_price:11.6f} "
            f"{r.accrued_interest:10.6f} {ytm_pct:>9} {mod_d:>9} {conv:>9} {dv01:>9}"
        )
    return 0


def _cmd_ytm(args: argparse.Namespace) -> int:
    bonds = load_bond_term_sheets(args.bonds)
    settlement = _parse_iso_date(args.settlement)
    cal = load_holiday_calendar(args.holidays) if args.holidays else HolidayCalendar()

    if args.bond_id:
        matches = [b for b in bonds if b.bond_id == args.bond_id]
        if not matches:
            raise ValidationError(f"Bond ID '{args.bond_id}' not found in '{args.bonds}'.")
        bond = matches[0]
    else:
        if len(bonds) > 1:
            raise ValidationError(
                f"'{args.bonds}' contains {len(bonds)} bonds; pass --bond-id to select one."
            )
        bond = bonds[0]

    solved_ytm = yield_to_maturity(
        bond,
        args.price,
        settlement,
        calendar=cal,
        is_clean=not args.dirty,
    )
    res = price_from_yield(bond, solved_ytm, settlement, calendar=cal)

    if args.json:
        print(json.dumps(_result_to_dict(res), indent=2))
        return 0

    print(f"Bond: {res.bond_id} | Settlement: {res.settlement_date.isoformat()}")
    print(f"Solved YTM: {solved_ytm * 100:.6f}%")
    print(
        f"Dirty: {res.dirty_price:.6f} | Clean: {res.clean_price:.6f} | "
        f"Accrued: {res.accrued_interest:.6f}"
    )
    print(
        f"ModDuration: {res.modified_duration:.6f} | Convexity: {res.convexity:.6f} | "
        f"DV01: {res.dv01:.6f}"
    )
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    if args.repeat < 1:
        raise ValidationError(f"--repeat must be >= 1, got {args.repeat}.")
    base_bonds = load_bond_term_sheets(args.bonds)
    bonds = base_bonds * args.repeat
    settlement = _parse_iso_date(args.settlement)
    cal = load_holiday_calendar(args.holidays) if args.holidays else HolidayCalendar()

    t0 = time.perf_counter()
    compiled = CompiledBatch.compile(bonds, settlement, calendar=cal)
    t_compile = time.perf_counter() - t0

    t1 = time.perf_counter()
    if args.curve is not None:
        curve = load_yield_curve(args.curve, anchor_date=settlement)
        batch_res = compiled.price_curve(curve)
    else:
        batch_res = compiled.price_yields(args.ytm)
    t_price = time.perf_counter() - t1

    if args.json:
        payload = {
            "count": len(bonds),
            "compile_seconds": t_compile,
            "price_seconds": t_price,
            "results": [_result_to_dict(r) for r in batch_res.to_results()[: len(base_bonds)]],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Batch priced {len(bonds)} bonds | Compile: {t_compile * 1000:.2f} ms | "
        f"NumPy Price: {t_price * 1000:.3f} ms"
    )
    for r in batch_res.to_results()[: len(base_bonds)]:
        print(f"  {r.bond_id:<18} dirty={r.dirty_price:10.6f} clean={r.clean_price:10.6f}")
    return 0


def _cmd_elasticity(args: argparse.Namespace) -> int:
    prices, quantities, _ = load_demand_samples(args.samples)
    est = estimate_price_elasticity(prices, quantities, confidence_level=args.confidence)

    if args.json:
        print(json.dumps(asdict(est), indent=2))
        return 0

    pct = int(round(est.confidence_level * 100))
    print(f"Observations: {est.n_observations} (df={est.degrees_of_freedom})")
    print(f"Price Elasticity: {est.elasticity:.4f} (SE={est.standard_error:.4f})")
    print(f"{pct}% Confidence Interval: [{est.ci_lower:.4f}, {est.ci_upper:.4f}]")
    print(f"t-stat: {est.t_statistic:.4f} | p-value: {est.p_value:.3e} | R^2: {est.r_squared:.4f}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    data_dir: Path = args.data_dir
    bonds_path = data_dir / "sample_bonds.json"
    curve_path = data_dir / "sample_yield_curve.json"
    cal_path = data_dir / "sample_holidays.json"
    demand_path = data_dir / "sample_demand.csv"

    settlement = _parse_iso_date(args.settlement)
    bonds = load_bond_term_sheets(bonds_path)
    cal = load_holiday_calendar(cal_path)
    curve = load_yield_curve(curve_path, anchor_date=settlement)
    prices, quantities, _ = load_demand_samples(demand_path)

    # 1. Single-bond pricing from yield curve + round-trip YTM check.
    single_curve_results = [price_from_curve(b, curve, settlement, calendar=cal) for b in bonds]
    max_roundtrip_err = 0.0
    for bond, res in zip(bonds, single_curve_results):
        assert res.ytm is not None
        re_priced = price_from_yield(bond, res.ytm, settlement, calendar=cal)
        max_roundtrip_err = max(max_roundtrip_err, abs(re_priced.dirty_price - res.dirty_price))

    # 2. Vectorized NumPy batch parity against single-bond curve & yield paths.
    batch_curve_res = price_batch_from_curve(bonds, curve, settlement, calendar=cal)
    implied_ytms = np.array([r.ytm for r in single_curve_results], dtype=np.float64)
    batch_yield_res = price_batch_from_yield(bonds, implied_ytms, settlement, calendar=cal)

    single_dirty = np.array([r.dirty_price for r in single_curve_results], dtype=np.float64)
    max_batch_curve_diff = float(np.max(np.abs(batch_curve_res.dirty_prices - single_dirty)))
    max_batch_yield_diff = float(np.max(np.abs(batch_yield_res.dirty_prices - single_dirty)))

    # 3. High-throughput stress benchmark: 2,000 bonds x 50 yield shock scenarios = 100,000 valuations.
    stress_bonds = bonds * (2000 // len(bonds) + 1)
    stress_bonds = stress_bonds[:2000]
    compiled_stress = CompiledBatch.compile(stress_bonds, settlement, calendar=cal)
    shocks = np.linspace(-0.02, 0.02, 50, dtype=np.float64)
    base_y = np.tile(implied_ytms, 2000 // len(bonds) + 1)[:2000]
    yield_matrix = np.clip(base_y[:, None] + shocks[None, :], -0.005, 0.50)

    t_start = time.perf_counter()
    _ = compiled_stress.price_yield_matrix(yield_matrix)
    stress_sec = time.perf_counter() - t_start
    total_valuations = len(stress_bonds) * len(shocks)

    # 4. Demand elasticity with 95% CI and +25 bps yield shock transmission on first bond.
    elasticity = estimate_price_elasticity(prices, quantities, confidence_level=0.95)
    lead_bond = bonds[0]
    lead_base = single_curve_results[0]
    assert lead_base.ytm is not None
    lead_shocked = price_from_yield(lead_bond, lead_base.ytm + 0.0025, settlement, calendar=cal)
    pct_price_move = (lead_shocked.clean_price - lead_base.clean_price) / lead_base.clean_price
    demand_ci_lo, demand_pt, demand_ci_hi = elasticity.project_demand_change(pct_price_move)

    if args.json:
        summary = {
            "settlement_date": settlement.isoformat(),
            "portfolio": [_result_to_dict(r) for r in single_curve_results],
            "invariants": {
                "max_roundtrip_price_error": max_roundtrip_err,
                "max_batch_vs_single_curve_diff": max_batch_curve_diff,
                "max_batch_vs_single_yield_diff": max_batch_yield_diff,
            },
            "throughput_benchmark": {
                "valuations": total_valuations,
                "elapsed_seconds": stress_sec,
                "valuations_per_second": total_valuations / max(stress_sec, 1e-9),
            },
            "elasticity": asdict(elasticity),
            "shock_25bps_projection": {
                "bond_id": lead_bond.bond_id,
                "pct_price_change": pct_price_move,
                "projected_demand_change_point": demand_pt,
                "projected_demand_change_ci": [demand_ci_lo, demand_ci_hi],
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    print("=== Yubi High-Precision Bond Pricing Engine: End-to-End Evaluation ===")
    print(f"Settlement Date: {settlement.isoformat()} | Calendar: {cal.name} ({len(cal.holidays)} holidays)")
    print()
    print(
        f"{'Bond ID':<18} {'DC':<12} {'Freq':<4} {'Dirty':>10} {'Clean':>10} "
        f"{'Accrued':>9} {'YTM %':>8} {'ModDur':>7} {'Convex':>8} {'DV01':>8}"
    )
    print("-" * 98)
    for b, r in zip(bonds, single_curve_results):
        print(
            f"{b.bond_id:<18} {b.day_count.value:<12} {b.frequency.value:<4} "
            f"{r.dirty_price:10.5f} {r.clean_price:10.5f} {r.accrued_interest:9.5f} "
            f"{(r.ytm or 0.0) * 100:8.4f} {r.modified_duration or 0.0:7.4f} "
            f"{r.convexity or 0.0:8.4f} {r.dv01 or 0.0:8.5f}"
        )

    print()
    print("Invariant Checks:")
    print(f"  Max Price/YTM Round-Trip Error     : {max_roundtrip_err:.3e}")
    print(f"  Max Batch vs Single (Curve) Diff   : {max_batch_curve_diff:.3e}")
    print(f"  Max Batch vs Single (Yield) Diff   : {max_batch_yield_diff:.3e}")
    print()
    print("Throughput Benchmark (Vectorized NumPy):")
    print(
        f"  {total_valuations:,} valuations (2,000 bonds x 50 yield shocks) in "
        f"{stress_sec * 1000:.2f} ms ({total_valuations / max(stress_sec, 1e-9):,.0f} val/sec)"
    )
    print()
    print("Price Elasticity of Demand (Log-Log OLS, 95% Student-t CI):")
    print(
        f"  Elasticity = {elasticity.elasticity:.4f} | 95% CI = [{elasticity.ci_lower:.4f}, "
        f"{elasticity.ci_upper:.4f}] | R^2 = {elasticity.r_squared:.4f} | n = {elasticity.n_observations}"
    )
    print(
        f"  +25 bps Yield Shock on {lead_bond.bond_id}: Price Move = {pct_price_move * 100:+.3f}% -> "
        f"Projected Demand = {demand_pt * 100:+.3f}% "
        f"(95% CI: [{demand_ci_lo * 100:+.3f}%, {demand_ci_hi * 100:+.3f}%])"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning exit status code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "price":
            return _cmd_price(args)
        if args.command == "ytm":
            return _cmd_ytm(args)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "elasticity":
            return _cmd_elasticity(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "serve":
            if not (1 <= args.port <= 65535):
                raise ValidationError(f"--port must be between 1 and 65535, got {args.port}.")
            from bond_engine.web import serve_ui

            serve_ui(host=args.host, port=args.port, data_dir=args.data_dir)
            return 0
        raise ValidationError(f"Unknown command '{args.command}'.")
    except ValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"I/O Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
