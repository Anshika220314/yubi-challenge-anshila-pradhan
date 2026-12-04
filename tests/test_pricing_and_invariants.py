"""Invariant, finite-difference, and Hypothesis property tests for pricing and YTM."""

from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine.batch import price_batch_from_yield
from bond_engine.calendar import HolidayCalendar
from bond_engine.curve import YieldCurve
from bond_engine.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubConvention,
)
from bond_engine.pricing import (
    accrued_interest,
    price_from_curve,
    price_from_yield,
    yield_to_maturity,
)


def _sample_bond(
    dc: DayCountConvention = DayCountConvention.ACT_ACT_ICMA,
    freq: Frequency = Frequency.SEMIANNUAL,
    coupon: float = 0.075,
) -> BondTermSheet:
    return BondTermSheet(
        bond_id="TEST_BOND",
        face_value=100.0,
        coupon_rate=coupon if freq != Frequency.ZERO else 0.0,
        issue_date=date(2024, 2, 29),
        maturity_date=date(2029, 2, 28),
        frequency=freq,
        day_count=dc,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        stub_convention=StubConvention.SHORT_FRONT,
        end_of_month=True,
    )


def test_dirty_equals_clean_plus_accrued_and_monotonic_yield() -> None:
    bond = _sample_bond()
    settle = date(2026, 6, 15)
    yields = [-0.01, 0.0, 0.03, 0.075, 0.15, 0.40]
    prices = [price_from_yield(bond, y, settle) for y in yields]

    for res in prices:
        assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)

    for left, right in zip(prices, prices[1:]):
        assert left.dirty_price > right.dirty_price
        assert left.clean_price > right.clean_price


def test_ytm_round_trip_extreme_yields_and_bisection_fallback() -> None:
    for freq in (Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY, Frequency.ZERO):
        bond = _sample_bond(freq=freq)
        settle = date(2026, 6, 15)
        for target_y in (-0.02, 0.0, 0.075, 0.25, 0.85):
            res = price_from_yield(bond, target_y, settle)
            solved_clean = yield_to_maturity(bond, res.clean_price, settle, is_clean=True)
            solved_dirty = yield_to_maturity(bond, res.dirty_price, settle, is_clean=False)
            assert solved_clean == pytest.approx(target_y, abs=1e-10)
            assert solved_dirty == pytest.approx(target_y, abs=1e-10)


def test_analytical_risk_metrics_match_finite_differences() -> None:
    bond = _sample_bond(dc=DayCountConvention.ACT_365F, freq=Frequency.SEMIANNUAL)
    settle = date(2026, 6, 15)
    y = 0.0725
    res = price_from_yield(bond, y, settle)

    h = 1e-4
    p_up = price_from_yield(bond, y + h, settle).dirty_price
    p_dn = price_from_yield(bond, y - h, settle).dirty_price

    fd_dp_dy = (p_up - p_dn) / (2.0 * h)
    fd_d2p_dy2 = (p_up - 2.0 * res.dirty_price + p_dn) / (h * h)

    fd_mod_dur = -fd_dp_dy / res.dirty_price
    fd_convexity = fd_d2p_dy2 / res.dirty_price
    fd_dv01 = -fd_dp_dy * 1e-4

    assert res.modified_duration == pytest.approx(fd_mod_dur, rel=1e-6)
    assert res.convexity == pytest.approx(fd_convexity, rel=1e-5)
    assert res.dv01 == pytest.approx(fd_dv01, rel=1e-6)


def test_curve_pricing_matches_flat_zero_curve() -> None:
    bond = _sample_bond(dc=DayCountConvention.ACT_365F, freq=Frequency.ANNUAL, coupon=0.06)
    settle = date(2026, 6, 15)
    flat_cont = 0.07
    # Equivalent annual compounded yield for continuous rate r: y = exp(r) - 1
    equiv_annual_y = np.exp(flat_cont) - 1.0
    curve = YieldCurve(
        anchor_date=settle,
        tenors=(0.5, 5.0),
        rates=(flat_cont, flat_cont),
        day_count=DayCountConvention.ACT_365F,
    )
    curve_res = price_from_curve(bond, curve, settle)
    yield_res = price_from_yield(bond, float(equiv_annual_y), settle)
    assert curve_res.dirty_price == pytest.approx(yield_res.dirty_price, abs=1e-10)
    assert curve_res.ytm == pytest.approx(float(equiv_annual_y), abs=1e-10)


@given(
    face=st.floats(min_value=50.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
    coupon=st.floats(min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY, Frequency.ZERO]),
    dc=st.sampled_from([DayCountConvention.THIRTY_360, DayCountConvention.ACT_365F, DayCountConvention.ACT_ACT_ICMA]),
    stub=st.sampled_from(list(StubConvention)),
    days_to_settle=st.integers(min_value=0, max_value=600),
    y1=st.floats(min_value=-0.02, max_value=0.20, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=0.0005, max_value=0.10, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80, deadline=None)
def test_hypothesis_pricing_invariants(
    face: float,
    coupon: float,
    freq: Frequency,
    dc: DayCountConvention,
    stub: StubConvention,
    days_to_settle: int,
    y1: float,
    dy: float,
) -> None:
    issue = date(2024, 3, 15)
    maturity = date(2029, 7, 20)
    settle = issue + timedelta(days=days_to_settle)
    eff_coupon = 0.0 if freq == Frequency.ZERO else coupon

    bond = BondTermSheet(
        bond_id="HYP_BOND",
        face_value=face,
        coupon_rate=eff_coupon,
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        stub_convention=stub,
    )
    cal = HolidayCalendar()
    y2 = y1 + dy

    r1 = price_from_yield(bond, y1, settle, calendar=cal)
    r2 = price_from_yield(bond, y2, settle, calendar=cal)
    acc = accrued_interest(bond, settle, calendar=cal)

    # Invariant 1: dirty = clean + accrued
    assert r1.dirty_price == pytest.approx(r1.clean_price + acc, abs=1e-9 * face)
    # Invariant 2: price falls as yield rises
    assert r2.dirty_price < r1.dirty_price
    # Invariant 3: price/yield round trip
    solved_y = yield_to_maturity(bond, r1.clean_price, settle, calendar=cal, is_clean=True)
    assert solved_y == pytest.approx(y1, abs=1e-8)
    # Invariant 4: batch matches single
    batch = price_batch_from_yield([bond], [y1], settle, calendar=cal)
    assert batch.dirty_prices[0] == pytest.approx(r1.dirty_price, abs=1e-10 * face)
    assert batch.clean_prices[0] == pytest.approx(r1.clean_price, abs=1e-10 * face)
