"""Coupon and principal cash-flow schedule generator with stubs, EOM, and holidays."""

from __future__ import annotations

from datetime import date

from bond_engine.calendar import HolidayCalendar, add_months
from bond_engine.daycount import year_fraction
from bond_engine.models import (
    BondTermSheet,
    BusinessDayConvention,
    CashFlow,
    Frequency,
    StubConvention,
)


def generate_schedule(
    bond: BondTermSheet,
    calendar: HolidayCalendar | None = None,
) -> tuple[CashFlow, ...]:
    """Generate the full ordered cash-flow schedule from issue to maturity."""
    cal = calendar if calendar is not None else HolidayCalendar()

    if bond.frequency == Frequency.ZERO:
        pay_date = cal.adjust(bond.maturity_date, bond.business_day_convention)
        accrual_end = pay_date if bond.accrual_adjusted else bond.maturity_date
        accrual_start = (
            cal.adjust(bond.issue_date, bond.business_day_convention)
            if bond.accrual_adjusted
            else bond.issue_date
        )
        return (
            CashFlow(
                period_index=1,
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=pay_date,
                ref_start=accrual_start,
                ref_end=accrual_end,
                accrual_factor=0.0,
                coupon_amount=0.0,
                principal_amount=bond.face_value,
                total_amount=bond.face_value,
                is_stub=False,
            ),
        )

    step_months = 12 // int(bond.frequency.value)
    unadjusted_dates = _generate_unadjusted_dates(bond, step_months)

    flows: list[CashFlow] = []
    num_periods = len(unadjusted_dates) - 1

    for idx in range(num_periods):
        raw_start = unadjusted_dates[idx]
        raw_end = unadjusted_dates[idx + 1]

        is_regular = _is_regular_period(raw_start, raw_end, step_months, bond.end_of_month)
        is_stub = not is_regular

        if is_regular:
            raw_ref_start, raw_ref_end = raw_start, raw_end
        elif idx == 0:
            raw_ref_start = add_months(raw_end, -step_months, end_of_month=bond.end_of_month)
            raw_ref_end = raw_end
        else:
            raw_ref_start = raw_start
            raw_ref_end = add_months(raw_start, step_months, end_of_month=bond.end_of_month)

        if bond.accrual_adjusted:
            accrual_start = cal.adjust(raw_start, bond.business_day_convention)
            accrual_end = cal.adjust(raw_end, bond.business_day_convention)
            ref_start = cal.adjust(raw_ref_start, bond.business_day_convention)
            ref_end = cal.adjust(raw_ref_end, bond.business_day_convention)
        else:
            accrual_start = raw_start
            accrual_end = raw_end
            ref_start = raw_ref_start
            ref_end = raw_ref_end

        payment_date = cal.adjust(raw_end, bond.business_day_convention)
        if idx == num_periods - 1 and bond.business_day_convention == BusinessDayConvention.UNADJUSTED:
            payment_date = raw_end

        accrual_factor = year_fraction(
            accrual_start,
            accrual_end,
            bond.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            end_of_month=bond.end_of_month,
        )
        coupon_amount = bond.face_value * bond.coupon_rate * accrual_factor
        principal_amount = bond.face_value if idx == num_periods - 1 else 0.0

        flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=payment_date,
                ref_start=ref_start,
                ref_end=ref_end,
                accrual_factor=accrual_factor,
                coupon_amount=coupon_amount,
                principal_amount=principal_amount,
                total_amount=coupon_amount + principal_amount,
                is_stub=is_stub,
            )
        )

    return tuple(flows)


def _is_regular_period(start: date, end: date, step_months: int, end_of_month: bool) -> bool:
    return (
        add_months(start, step_months, end_of_month=end_of_month) == end
        or add_months(end, -step_months, end_of_month=end_of_month) == start
    )


def _generate_unadjusted_dates(bond: BondTermSheet, step_months: int) -> list[date]:
    issue = bond.issue_date
    maturity = bond.maturity_date
    eom = bond.end_of_month
    stub = bond.stub_convention

    if stub in (StubConvention.SHORT_FRONT, StubConvention.LONG_FRONT):
        return _generate_backward_dates(
            issue=issue,
            maturity=maturity,
            step_months=step_months,
            long_stub=(stub == StubConvention.LONG_FRONT),
            eom=eom,
            first_coupon=bond.first_coupon_date,
            penultimate_coupon=bond.penultimate_coupon_date,
        )

    return _generate_forward_dates(
        issue=issue,
        maturity=maturity,
        step_months=step_months,
        long_stub=(stub == StubConvention.LONG_BACK),
        eom=eom,
        first_coupon=bond.first_coupon_date,
        penultimate_coupon=bond.penultimate_coupon_date,
    )


def _generate_backward_dates(
    issue: date,
    maturity: date,
    step_months: int,
    long_stub: bool,
    eom: bool,
    first_coupon: date | None,
    penultimate_coupon: date | None,
) -> list[date]:
    anchor = penultimate_coupon if penultimate_coupon is not None else maturity
    boundary = first_coupon if first_coupon is not None else issue

    dates: list[date] = [anchor]
    step = 1
    while True:
        candidate = add_months(anchor, -step_months * step, end_of_month=eom)
        if candidate <= boundary:
            if candidate == boundary:
                dates.append(boundary)
            else:
                if first_coupon is not None:
                    dates.append(first_coupon)
                elif long_stub and len(dates) >= 2:
                    dates[-1] = issue
                else:
                    dates.append(issue)
            break
        dates.append(candidate)
        step += 1

    if first_coupon is not None and dates[-1] != issue:
        dates.append(issue)

    dates.reverse()

    if penultimate_coupon is not None and dates[-1] != maturity:
        dates.append(maturity)

    return _deduplicate_sorted(dates)


def _generate_forward_dates(
    issue: date,
    maturity: date,
    step_months: int,
    long_stub: bool,
    eom: bool,
    first_coupon: date | None,
    penultimate_coupon: date | None,
) -> list[date]:
    anchor = first_coupon if first_coupon is not None else issue
    boundary = penultimate_coupon if penultimate_coupon is not None else maturity

    dates: list[date] = []
    if first_coupon is not None:
        dates.append(issue)
    dates.append(anchor)

    step = 1
    while True:
        candidate = add_months(anchor, step_months * step, end_of_month=eom)
        if candidate >= boundary:
            if candidate == boundary:
                dates.append(boundary)
            else:
                if penultimate_coupon is not None:
                    dates.append(penultimate_coupon)
                elif long_stub and len(dates) >= 2:
                    dates[-1] = maturity
                else:
                    dates.append(maturity)
            break
        dates.append(candidate)
        step += 1

    if penultimate_coupon is not None and dates[-1] != maturity:
        dates.append(maturity)

    return _deduplicate_sorted(dates)


def _deduplicate_sorted(dates: list[date]) -> list[date]:
    result: list[date] = []
    for d in dates:
        if not result or result[-1] != d:
            result.append(d)
    return result
