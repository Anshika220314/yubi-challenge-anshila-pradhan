"""Day-count fraction calculations: 30/360, Act/365F, and Act/Act ICMA."""

from __future__ import annotations

from datetime import date

from bond_engine.calendar import add_months
from bond_engine.models import DayCountConvention, ValidationError


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    end_of_month: bool = False,
) -> float:
    """Compute the year fraction between `start` and `end` under `convention`."""
    if start == end:
        return 0.0
    if start > end:
        return -year_fraction(
            end,
            start,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            end_of_month=end_of_month,
        )

    if convention == DayCountConvention.THIRTY_360:
        return _thirty_360_us(start, end)

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start=ref_start, ref_end=ref_end, end_of_month=end_of_month)

    raise ValidationError(f"Unsupported day-count convention: {convention}")


def _thirty_360_us(start: date, end: date) -> float:
    """US / Bond Basis 30/360 matching QuantLib Thirty360(BondBasis)."""
    d1 = start.day
    d2 = end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return days / 360.0


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    end_of_month: bool = False,
) -> float:
    """Actual/Actual ICMA (Rule 251) matching QuantLib ActualActual(ICMA)."""
    r_start = ref_start if ref_start is not None else start
    r_end = ref_end if ref_end is not None else end

    if r_end <= r_start:
        raise ValidationError(
            f"Act/Act ICMA reference period end ({r_end}) must be strictly after start ({r_start})."
        )

    months = int(0.5 + 12.0 * (r_end - r_start).days / 365.0)
    if months == 0:
        r_start = start
        r_end = add_months(start, 12, end_of_month=False)
        months = 12

    period = months / 12.0

    if end <= r_end:
        if start >= r_start:
            return period * (end - start).days / (r_end - r_start).days

        # Start precedes reference period: step reference boundaries by calendar months.
        total = period * (end - r_start).days / (r_end - r_start).days
        cur_end = r_start
        step = 1
        while True:
            cur_start = add_months(r_start, -months * step, end_of_month=False)
            if start < cur_start:
                total += period
                cur_end = cur_start
                step += 1
            else:
                total += period * (cur_end - start).days / (cur_end - cur_start).days
                break
        return total

    # End extends past reference period.
    if start < r_start:
        return _act_act_icma(start, r_start, r_start, r_end, end_of_month=False) + _act_act_icma(
            r_start, end, r_start, r_end, end_of_month=False
        )

    total = period * (r_end - start).days / (r_end - r_start).days
    cur_start = r_end
    step = 1
    while True:
        cur_end = add_months(r_end, months * step, end_of_month=False)
        if end > cur_end:
            total += period
            cur_start = cur_end
            step += 1
        else:
            total += period * (end - cur_start).days / (cur_end - cur_start).days
            break
    return total
