"""Tests for batch parity, stress throughput, demand elasticity, and CLI behavior."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bond_engine.batch import (
    CompiledBatch,
    price_batch_from_curve,
    price_batch_from_yield,
)
from bond_engine.cli import main as cli_main
from bond_engine.elasticity import estimate_price_elasticity, student_t_ppf
from bond_engine.io import (
    load_bond_term_sheets,
    load_demand_samples,
    load_holiday_calendar,
    load_yield_curve,
)
from bond_engine.models import ValidationError
from bond_engine.pricing import price_from_curve, price_from_yield

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_batch_pricing_matches_single_bond_exactly() -> None:
    bonds = load_bond_term_sheets(DATA_DIR / "sample_bonds.json")
    cal = load_holiday_calendar(DATA_DIR / "sample_holidays.json")
    settle = date(2026, 6, 15)
    curve = load_yield_curve(DATA_DIR / "sample_yield_curve.json", anchor_date=settle)

    yields = np.linspace(0.055, 0.092, len(bonds))
    single_y = [price_from_yield(b, float(y), settle, calendar=cal) for b, y in zip(bonds, yields)]
    batch_y = price_batch_from_yield(bonds, yields, settle, calendar=cal)

    for idx, s_res in enumerate(single_y):
        assert batch_y.dirty_prices[idx] == pytest.approx(s_res.dirty_price, abs=1e-10)
        assert batch_y.clean_prices[idx] == pytest.approx(s_res.clean_price, abs=1e-10)
        assert batch_y.accrued_interests[idx] == pytest.approx(s_res.accrued_interest, abs=1e-10)
        assert batch_y.modified_durations[idx] == pytest.approx(s_res.modified_duration, abs=1e-10)
        assert batch_y.convexities[idx] == pytest.approx(s_res.convexity, abs=1e-9)
        assert batch_y.dv01s[idx] == pytest.approx(s_res.dv01, abs=1e-10)

    single_c = [price_from_curve(b, curve, settle, calendar=cal) for b in bonds]
    batch_c = price_batch_from_curve(bonds, curve, settle, calendar=cal)
    for idx, s_res in enumerate(single_c):
        assert batch_c.dirty_prices[idx] == pytest.approx(s_res.dirty_price, abs=1e-10)
        assert batch_c.clean_prices[idx] == pytest.approx(s_res.clean_price, abs=1e-10)


def test_batch_stress_matrix_workload() -> None:
    bonds = load_bond_term_sheets(DATA_DIR / "sample_bonds.json") * 100  # 600 bonds
    cal = load_holiday_calendar(DATA_DIR / "sample_holidays.json")
    settle = date(2026, 6, 15)

    compiled = CompiledBatch.compile(bonds, settle, calendar=cal)
    ymat = np.tile(np.linspace(0.04, 0.12, 25), (len(bonds), 1))
    prices = compiled.price_yield_matrix(ymat)

    assert prices.shape == (600, 25)
    assert np.all(np.isfinite(prices))
    assert np.all(np.diff(prices, axis=1) < 0.0)


def test_elasticity_exact_recovery_student_t_and_ci() -> None:
    # Exact log-linear relationship: Q = 500000 * P^(-2.25)
    prices = np.array([95.0, 97.5, 100.0, 102.5, 105.0, 108.0])
    quantities = 500_000.0 * (prices ** -2.25)
    est = estimate_price_elasticity(prices, quantities, confidence_level=0.95)
    assert est.elasticity == pytest.approx(-2.25, abs=1e-12)
    assert est.r_squared == pytest.approx(1.0, abs=1e-12)
    assert est.ci_lower == pytest.approx(-2.25, abs=1e-12)
    assert est.ci_upper == pytest.approx(-2.25, abs=1e-12)

    # Check Student-t quantile against standard critical value (df=18, 95% two-sided = 2.100922)
    assert student_t_ppf(0.975, 18) == pytest.approx(2.100922, abs=1e-5)

    # Sample data elasticity and CI ordering
    s_prices, s_quantities, _ = load_demand_samples(DATA_DIR / "sample_demand.csv")
    sample_est = estimate_price_elasticity(s_prices, s_quantities, confidence_level=0.95)
    assert sample_est.elasticity < 0.0
    assert sample_est.ci_lower < sample_est.elasticity < sample_est.ci_upper
    assert 0.90 < sample_est.r_squared <= 1.0

    with pytest.raises(ValidationError):
        estimate_price_elasticity([100.0, 101.0], [10.0, 9.0])  # n < 3

    with pytest.raises(ValidationError):
        estimate_price_elasticity([100.0, 100.0, 100.0], [10.0, 9.0, 8.0])  # zero price variance


def test_cli_commands_and_error_handling(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["evaluate", "--data-dir", str(DATA_DIR), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["portfolio"]) == 6
    assert out["invariants"]["max_roundtrip_price_error"] < 1e-9
    assert out["invariants"]["max_batch_vs_single_curve_diff"] < 1e-9

    rc_price = cli_main(
        [
            "price",
            "--bonds",
            str(DATA_DIR / "sample_bonds.json"),
            "--settlement",
            "2026-06-15",
            "--yield",
            "0.0725",
            "--holidays",
            str(DATA_DIR / "sample_holidays.json"),
            "--json",
        ]
    )
    assert rc_price == 0
    _ = capsys.readouterr()

    rc_bad = cli_main(
        [
            "price",
            "--bonds",
            str(DATA_DIR / "missing_file.json"),
            "--settlement",
            "2026-06-15",
            "--yield",
            "0.07",
        ]
    )
    assert rc_bad == 1
    err = capsys.readouterr().err
    assert "Error:" in err
