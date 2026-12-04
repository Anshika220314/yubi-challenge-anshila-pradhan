"""Cross-validation tests proving agreement with QuantLib within stated tolerances."""

from datetime import date, timedelta

import pytest
import QuantLib as ql

from bond_engine.calendar import HolidayCalendar
from bond_engine.curve import YieldCurve
from bond_engine.models import (
    BondTermSheet,
    BusinessDayConvention,
    CompoundingConvention,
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

PRICE_TOL = 1e-6
YIELD_TOL = 1e-8
RISK_TOL = 1e-6


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _to_ql_dc(dc: DayCountConvention) -> ql.DayCounter:
    if dc == DayCountConvention.THIRTY_360:
        return ql.Thirty360(ql.Thirty360.BondBasis)
    if dc == DayCountConvention.ACT_365F:
        return ql.Actual365Fixed()
    if dc == DayCountConvention.ACT_ACT_ICMA:
        return ql.ActualActual(ql.ActualActual.ISMA)
    raise ValueError(dc)


def _to_ql_bdc(bdc: BusinessDayConvention) -> int:
    return {
        BusinessDayConvention.UNADJUSTED: ql.Unadjusted,
        BusinessDayConvention.FOLLOWING: ql.Following,
        BusinessDayConvention.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
        BusinessDayConvention.PRECEDING: ql.Preceding,
        BusinessDayConvention.MODIFIED_PRECEDING: ql.ModifiedPreceding,
    }[bdc]


def _to_ql_freq(freq: int) -> int:
    return {
        1: ql.Annual,
        2: ql.Semiannual,
        4: ql.Quarterly,
        12: ql.Monthly,
    }[freq]


def _build_ql_calendar(holidays: list[date]) -> ql.Calendar:
    cal = ql.WeekendsOnly()
    for h in holidays:
        cal.addHoliday(_to_ql_date(h))
    return cal


def _build_ql_fixed_bond(bond: BondTermSheet, holidays: list[date]) -> tuple[ql.FixedRateBond, ql.Calendar]:
    ql_cal = _build_ql_calendar(holidays)
    tenor = ql.Period(_to_ql_freq(int(bond.frequency.value)))
    gen_rule = (
        ql.DateGeneration.Backward
        if bond.stub_convention == StubConvention.SHORT_FRONT
        else ql.DateGeneration.Forward
    )
    schedule = ql.Schedule(
        _to_ql_date(bond.issue_date),
        _to_ql_date(bond.maturity_date),
        tenor,
        ql_cal,
        ql.Unadjusted,
        ql.Unadjusted,
        gen_rule,
        bond.end_of_month,
    )
    ql_bond = ql.FixedRateBond(
        0,
        bond.face_value,
        schedule,
        [bond.coupon_rate],
        _to_ql_dc(bond.day_count),
        _to_ql_bdc(bond.business_day_convention),
    )
    return ql_bond, ql_cal


@pytest.mark.parametrize(
    "dc,freq,bdc,stub,eom",
    [
        (DayCountConvention.ACT_ACT_ICMA, Frequency.SEMIANNUAL, BusinessDayConvention.MODIFIED_FOLLOWING, StubConvention.SHORT_FRONT, False),
        (DayCountConvention.THIRTY_360, Frequency.SEMIANNUAL, BusinessDayConvention.FOLLOWING, StubConvention.SHORT_FRONT, False),
        (DayCountConvention.ACT_365F, Frequency.QUARTERLY, BusinessDayConvention.PRECEDING, StubConvention.SHORT_BACK, False),
        (DayCountConvention.ACT_ACT_ICMA, Frequency.SEMIANNUAL, BusinessDayConvention.MODIFIED_FOLLOWING, StubConvention.SHORT_FRONT, True),
        (DayCountConvention.THIRTY_360, Frequency.ANNUAL, BusinessDayConvention.UNADJUSTED, StubConvention.SHORT_BACK, False),
        (DayCountConvention.ACT_365F, Frequency.MONTHLY, BusinessDayConvention.MODIFIED_PRECEDING, StubConvention.SHORT_FRONT, False),
    ],
)
def test_fixed_bond_pricing_risk_and_ytm_agree_with_quantlib(
    dc: DayCountConvention,
    freq: Frequency,
    bdc: BusinessDayConvention,
    stub: StubConvention,
    eom: bool,
) -> None:
    holidays = [date(2026, 8, 15), date(2027, 1, 26), date(2028, 2, 29), date(2028, 10, 2)]
    cal = HolidayCalendar.from_dates(holidays)

    issue = date(2024, 2, 29) if eom else date(2025, 4, 10)
    maturity = date(2029, 2, 28) if eom else date(2029, 9, 15)
    settle = date(2026, 6, 15)
    ytm = 0.0745

    bond = BondTermSheet(
        bond_id="QL_TEST",
        face_value=100.0,
        coupon_rate=0.0815,
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
        business_day_convention=bdc,
        stub_convention=stub,
        end_of_month=eom,
    )

    ql_bond, _ = _build_ql_fixed_bond(bond, holidays)
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_dc = _to_ql_dc(dc)
    ql_freq = _to_ql_freq(int(freq.value))

    ql_dirty = ql_bond.dirtyPrice(ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)
    ql_clean = ql_bond.cleanPrice(ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)
    ql_accrued = ql_bond.accruedAmount(ql_settle)
    ql_mod_dur = ql.BondFunctions.duration(
        ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql.Duration.Modified, ql_settle
    )
    ql_conv = ql.BondFunctions.convexity(ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)
    ql_ytm = ql_bond.bondYield(ql_clean, ql_dc, ql.Compounded, ql_freq, ql_settle)

    ours = price_from_yield(bond, ytm, settle, calendar=cal)
    our_acc = accrued_interest(bond, settle, calendar=cal)
    our_ytm = yield_to_maturity(bond, ours.clean_price, settle, calendar=cal, is_clean=True)

    assert our_acc == pytest.approx(ql_accrued, abs=PRICE_TOL)
    assert ours.dirty_price == pytest.approx(ql_dirty, abs=PRICE_TOL)
    assert ours.clean_price == pytest.approx(ql_clean, abs=PRICE_TOL)
    assert ours.modified_duration == pytest.approx(ql_mod_dur, abs=RISK_TOL)
    assert ours.convexity == pytest.approx(ql_conv, abs=RISK_TOL)
    assert our_ytm == pytest.approx(ql_ytm, abs=YIELD_TOL)


def test_zero_coupon_bond_agrees_with_quantlib() -> None:
    holidays = [date(2030, 6, 15)]
    cal = HolidayCalendar.from_dates(holidays)
    settle = date(2026, 6, 15)
    maturity = date(2030, 6, 15)
    ytm = 0.069

    bond = BondTermSheet(
        bond_id="QL_ZERO",
        face_value=100.0,
        coupon_rate=0.0,
        issue_date=date(2025, 6, 15),
        maturity_date=maturity,
        frequency=Frequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        yield_frequency=1,
    )

    ql_cal = _build_ql_calendar(holidays)
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_bond = ql.ZeroCouponBond(
        0, ql_cal, 100.0, _to_ql_date(maturity), ql.ModifiedFollowing
    )
    ql_dc = ql.Actual365Fixed()

    ql_dirty = ql_bond.dirtyPrice(ytm, ql_dc, ql.Compounded, ql.Annual, ql_settle)
    ql_mod_dur = ql.BondFunctions.duration(
        ql_bond, ytm, ql_dc, ql.Compounded, ql.Annual, ql.Duration.Modified, ql_settle
    )

    ours = price_from_yield(bond, ytm, settle, calendar=cal)
    assert ours.accrued_interest == 0.0
    assert ours.dirty_price == pytest.approx(ql_dirty, abs=PRICE_TOL)
    assert ours.clean_price == pytest.approx(ql_dirty, abs=PRICE_TOL)
    assert ours.modified_duration == pytest.approx(ql_mod_dur, abs=RISK_TOL)


def test_curve_pricing_agrees_with_quantlib_zero_curve() -> None:
    holidays = [date(2026, 8, 15), date(2027, 1, 26)]
    cal = HolidayCalendar.from_dates(holidays)
    settle = date(2026, 6, 15)

    bond = BondTermSheet(
        bond_id="QL_CURVE_BOND",
        face_value=100.0,
        coupon_rate=0.075,
        issue_date=date(2024, 6, 15),
        maturity_date=date(2030, 6, 15),
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )

    pillar_dates = [
        settle,
        settle + timedelta(days=182),
        settle + timedelta(days=365),
        settle + timedelta(days=730),
        settle + timedelta(days=1460),
        settle + timedelta(days=2190),
    ]
    rates = [0.064, 0.0655, 0.067, 0.069, 0.072, 0.074]

    curve = YieldCurve.from_dates(
        anchor_date=settle,
        pillar_dates=pillar_dates,
        rates=rates,
        day_count=DayCountConvention.ACT_365F,
        compounding=CompoundingConvention.CONTINUOUS,
    )
    ours = price_from_curve(bond, curve, settle, calendar=cal)

    ql_bond, ql_cal = _build_ql_fixed_bond(bond, holidays)
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_curve = ql.ZeroCurve(
        [_to_ql_date(d) for d in pillar_dates],
        rates,
        ql.Actual365Fixed(),
        ql_cal,
        ql.Linear(),
        ql.Continuous,
        ql.Annual,
    )
    handle = ql.YieldTermStructureHandle(ql_curve)
    ql_bond.setPricingEngine(ql.DiscountingBondEngine(handle))

    assert ours.dirty_price == pytest.approx(ql_bond.dirtyPrice(), abs=PRICE_TOL)
    assert ours.clean_price == pytest.approx(ql_bond.cleanPrice(), abs=PRICE_TOL)
