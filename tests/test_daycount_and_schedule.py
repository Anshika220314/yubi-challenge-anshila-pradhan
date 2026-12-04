"""Unit and edge-case tests for calendars, day-count conventions, and schedules."""

from datetime import date

import pytest

from bond_engine.calendar import HolidayCalendar, add_months, is_end_of_month, is_leap_year
from bond_engine.daycount import year_fraction
from bond_engine.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubConvention,
    ValidationError,
)
from bond_engine.schedule import generate_schedule


def test_leap_year_and_end_of_month_preservation() -> None:
    assert is_leap_year(2024) is True
    assert is_leap_year(2025) is False
    assert is_end_of_month(date(2024, 2, 29)) is True
    assert is_end_of_month(date(2025, 2, 28)) is True
    assert is_end_of_month(date(2024, 2, 28)) is False

    # Feb 29 EOM -> Aug 31 -> Feb 28 (non-leap) -> Feb 29 (next leap)
    anchor = date(2024, 2, 29)
    assert add_months(anchor, 6, end_of_month=True) == date(2024, 8, 31)
    assert add_months(anchor, 12, end_of_month=True) == date(2025, 2, 28)
    assert add_months(anchor, 48, end_of_month=True) == date(2028, 2, 29)


def test_business_day_conventions_with_holidays_and_month_boundary() -> None:
    # 2026-01-31 is Saturday, 2026-02-01 is Sunday, 2026-02-02 is marked holiday.
    cal = HolidayCalendar.from_dates([date(2026, 2, 2), date(2026, 5, 1)])
    sat_end = date(2026, 1, 31)

    assert cal.adjust(sat_end, BusinessDayConvention.UNADJUSTED) == sat_end
    assert cal.adjust(sat_end, BusinessDayConvention.FOLLOWING) == date(2026, 2, 3)
    assert cal.adjust(sat_end, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)
    assert cal.adjust(sat_end, BusinessDayConvention.PRECEDING) == date(2026, 1, 30)

    # 2026-05-01 is Friday holiday; 2026-05-02 Sat, 2026-05-03 Sun
    may1 = date(2026, 5, 1)
    assert cal.adjust(may1, BusinessDayConvention.PRECEDING) == date(2026, 4, 30)
    assert cal.adjust(may1, BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 5, 4)


def test_day_count_fractions() -> None:
    # 30/360 US clamping rules (31 -> 30)
    assert year_fraction(date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_360) == pytest.approx(
        60.0 / 360.0
    )
    assert year_fraction(date(2025, 1, 30), date(2025, 3, 31), DayCountConvention.THIRTY_360) == pytest.approx(
        60.0 / 360.0
    )
    assert year_fraction(date(2025, 1, 15), date(2025, 1, 31), DayCountConvention.THIRTY_360) == pytest.approx(
        16.0 / 360.0
    )

    # Act/365F across leap day
    assert year_fraction(date(2024, 2, 1), date(2024, 3, 1), DayCountConvention.ACT_365F) == pytest.approx(
        29.0 / 365.0
    )

    # Act/Act ICMA single regular period and antisymmetry
    d1, d2 = date(2024, 2, 29), date(2024, 8, 31)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2) == pytest.approx(
        0.5
    )
    assert year_fraction(d2, d1, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2) == pytest.approx(
        -0.5
    )


def test_schedule_stubs_front_and_back() -> None:
    # Short front stub: issue 2025-05-01, maturity 2026-09-15, semiannual
    short_front = BondTermSheet(
        bond_id="SF",
        face_value=100.0,
        coupon_rate=0.08,
        issue_date=date(2025, 5, 1),
        maturity_date=date(2026, 9, 15),
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_convention=StubConvention.SHORT_FRONT,
    )
    flows_sf = generate_schedule(short_front)
    assert [(cf.accrual_start, cf.accrual_end) for cf in flows_sf] == [
        (date(2025, 5, 1), date(2025, 9, 15)),
        (date(2025, 9, 15), date(2026, 3, 15)),
        (date(2026, 3, 15), date(2026, 9, 15)),
    ]
    assert flows_sf[0].is_stub is True
    assert flows_sf[1].is_stub is False

    # Long back stub: issue 2025-03-15, maturity 2026-11-20, semiannual
    long_back = BondTermSheet(
        bond_id="LB",
        face_value=100.0,
        coupon_rate=0.08,
        issue_date=date(2025, 3, 15),
        maturity_date=date(2026, 11, 20),
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        stub_convention=StubConvention.LONG_BACK,
    )
    flows_lb = generate_schedule(long_back)
    assert [(cf.accrual_start, cf.accrual_end) for cf in flows_lb] == [
        (date(2025, 3, 15), date(2025, 9, 15)),
        (date(2025, 9, 15), date(2026, 3, 15)),
        (date(2026, 3, 15), date(2026, 11, 20)),
    ]
    assert flows_lb[-1].is_stub is True
    assert flows_lb[-1].principal_amount == 100.0


def test_validation_rejects_invalid_term_sheets() -> None:
    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="BAD_ZERO",
            face_value=100.0,
            coupon_rate=0.05,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            frequency=Frequency.ZERO,
            day_count=DayCountConvention.ACT_365F,
        )

    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="BAD_DATES",
            face_value=100.0,
            coupon_rate=0.05,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2026, 1, 1),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_360,
        )
