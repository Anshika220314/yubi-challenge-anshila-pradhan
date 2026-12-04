"""Single-bond pricing, accrued interest, YTM solver, and analytical risk metrics."""

from __future__ import annotations

from datetime import date

from bond_engine.calendar import HolidayCalendar
from bond_engine.curve import YieldCurve
from bond_engine.daycount import year_fraction
from bond_engine.models import (
    BondTermSheet,
    CashFlow,
    Frequency,
    PricingResult,
    ValidationError,
)
from bond_engine.schedule import generate_schedule


def validate_settlement_date(bond: BondTermSheet, settlement_date: date) -> None:
    """Ensure settlement_date falls strictly before maturity and not before issue."""
    if not isinstance(settlement_date, date):
        raise ValidationError("settlement_date must be a valid date.")
    if settlement_date < bond.issue_date:
        raise ValidationError(
            f"Settlement date ({settlement_date}) cannot precede issue date ({bond.issue_date}) "
            f"for bond '{bond.bond_id}'."
        )
    if settlement_date >= bond.maturity_date:
        raise ValidationError(
            f"Settlement date ({settlement_date}) must be strictly before maturity date "
            f"({bond.maturity_date}) for bond '{bond.bond_id}'."
        )


def remaining_cash_flows(
    bond: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
    schedule: tuple[CashFlow, ...] | None = None,
) -> tuple[CashFlow, ...]:
    """Return cash flows occurring strictly after `settlement_date`."""
    validate_settlement_date(bond, settlement_date)
    full_schedule = schedule if schedule is not None else generate_schedule(bond, calendar)
    remaining = tuple(cf for cf in full_schedule if cf.payment_date > settlement_date)
    if not remaining:
        raise ValidationError(
            f"No remaining cash flows after settlement date ({settlement_date}) for bond '{bond.bond_id}'."
        )
    return remaining


def accrued_interest(
    bond: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
    schedule: tuple[CashFlow, ...] | None = None,
) -> float:
    """Compute accrued interest for `bond` at `settlement_date`."""
    validate_settlement_date(bond, settlement_date)
    if bond.frequency == Frequency.ZERO or settlement_date == bond.issue_date:
        return 0.0

    full_schedule = schedule if schedule is not None else generate_schedule(bond, calendar)
    for cf in full_schedule:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            accrued_dcf = year_fraction(
                cf.accrual_start,
                settlement_date,
                bond.day_count,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                end_of_month=bond.end_of_month,
            )
            return bond.face_value * bond.coupon_rate * accrued_dcf

    return 0.0


def discount_times_years(
    bond: BondTermSheet,
    settlement_date: date,
    flows: tuple[CashFlow, ...],
) -> tuple[float, ...]:
    """Compute cumulative year fractions from `settlement_date` to each cash-flow payment date."""
    times: list[float] = []
    prev_date = settlement_date
    elapsed = 0.0
    for cf in flows:
        dt = year_fraction(
            prev_date,
            cf.payment_date,
            bond.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            end_of_month=bond.end_of_month,
        )
        elapsed += dt
        times.append(elapsed)
        prev_date = cf.payment_date
    return tuple(times)


def _evaluate_yield_derivatives(
    amounts: tuple[float, ...],
    times: tuple[float, ...],
    ytm: float,
    freq: int,
) -> tuple[float, float, float, float]:
    """Return (dirty_price, dP/dy, d2P/dy2, macaulay_numerator)."""
    base = 1.0 + ytm / freq
    if base <= 0.0:
        raise ValidationError(
            f"Yield {ytm:.6f} is invalid for compounding frequency {freq} (1 + y/f <= 0)."
        )

    dirty = 0.0
    dp_dy = 0.0
    d2p_dy2 = 0.0
    mac_num = 0.0

    inv_base = 1.0 / base
    inv_base2 = inv_base * inv_base

    for amount, t in zip(amounts, times):
        n = freq * t
        df = base ** (-n)
        pv = amount * df
        dirty += pv
        mac_num += t * pv
        dp_dy -= pv * t * inv_base
        d2p_dy2 += pv * t * (t + 1.0 / freq) * inv_base2

    return dirty, dp_dy, d2p_dy2, mac_num


def price_from_yield(
    bond: BondTermSheet,
    ytm: float,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
    schedule: tuple[CashFlow, ...] | None = None,
) -> PricingResult:
    """Price a bond from annualized yield-to-maturity and compute analytical risk metrics."""
    full_schedule = schedule if schedule is not None else generate_schedule(bond, calendar)
    flows = remaining_cash_flows(bond, settlement_date, calendar, schedule=full_schedule)
    accrued = accrued_interest(bond, settlement_date, calendar, schedule=full_schedule)

    times = discount_times_years(bond, settlement_date, flows)
    amounts = tuple(cf.total_amount for cf in flows)
    freq = bond.effective_yield_frequency

    dirty, dp_dy, d2p_dy2, mac_num = _evaluate_yield_derivatives(amounts, times, ytm, freq)
    clean = dirty - accrued
    macaulay_dur = mac_num / dirty
    modified_dur = -dp_dy / dirty
    convexity = d2p_dy2 / dirty
    dv01 = -dp_dy * 1e-4

    return PricingResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
        ytm=ytm,
        macaulay_duration=macaulay_dur,
        modified_duration=modified_dur,
        convexity=convexity,
        dv01=dv01,
    )


def yield_to_maturity(
    bond: BondTermSheet,
    price: float,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
    is_clean: bool = True,
    tol: float = 1e-12,
    max_iter: int = 100,
    schedule: tuple[CashFlow, ...] | None = None,
) -> float:
    """Solve annualized YTM using safeguarded Newton-Raphson with bisection fallback."""
    if price <= 0.0:
        raise ValidationError(f"Bond price must be positive to solve YTM, got {price}.")

    full_schedule = schedule if schedule is not None else generate_schedule(bond, calendar)
    flows = remaining_cash_flows(bond, settlement_date, calendar, schedule=full_schedule)
    accrued = accrued_interest(bond, settlement_date, calendar, schedule=full_schedule)

    target_dirty = price + accrued if is_clean else price
    if target_dirty <= 0.0:
        raise ValidationError(f"Target dirty price must be positive, got {target_dirty}.")

    times = discount_times_years(bond, settlement_date, flows)
    amounts = tuple(cf.total_amount for cf in flows)
    freq = bond.effective_yield_frequency
    price_tol = tol * bond.face_value

    def f_and_df(y: float) -> tuple[float, float]:
        dirty, dp_dy, _, _ = _evaluate_yield_derivatives(amounts, times, y, freq)
        return dirty - target_dirty, dp_dy

    # Establish guaranteed monotonic bracket [y_lo, y_hi] with f(y_lo) >= 0 >= f(y_hi).
    y_lo = max(-freq + 1e-4, -0.50)
    while True:
        val_lo, _ = f_and_df(y_lo)
        if val_lo >= 0.0:
            break
        next_lo = 0.5 * (y_lo - freq)
        if abs(next_lo - (-freq)) < 1e-12:
            raise ValidationError(
                f"Target dirty price ({target_dirty}) exceeds maximum representable price for '{bond.bond_id}'."
            )
        y_lo = next_lo

    y_hi = 0.50
    while True:
        val_hi, _ = f_and_df(y_hi)
        if val_hi <= 0.0:
            break
        y_hi *= 2.0
        if y_hi > 100.0:
            raise ValidationError(
                f"Target dirty price ({target_dirty}) is too small to bracket YTM for '{bond.bond_id}'."
            )

    # Initial guess based on coupon rate or simple yield approximation.
    years_to_mat = max(times[-1], 1e-3)
    approx_y = (
        bond.coupon_rate * bond.face_value + (bond.face_value - target_dirty) / years_to_mat
    ) / (0.5 * (bond.face_value + target_dirty))
    y = min(max(approx_y, y_lo + 1e-6), y_hi - 1e-6)

    for _ in range(max_iter):
        val, deriv = f_and_df(y)
        if abs(val) <= price_tol:
            return y

        if val > 0.0:
            y_lo = y
        else:
            y_hi = y

        if abs(y_hi - y_lo) <= 1e-13:
            return 0.5 * (y_lo + y_hi)

        # Safeguarded Newton step with bisection fallback.
        if abs(deriv) > 1e-15:
            y_newton = y - val / deriv
        else:
            y_newton = y_lo - 1.0  # force bisection

        if y_lo < y_newton < y_hi:
            y = y_newton
        else:
            y = 0.5 * (y_lo + y_hi)

    return 0.5 * (y_lo + y_hi)


def price_from_curve(
    bond: BondTermSheet,
    curve: YieldCurve,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
    compute_ytm: bool = True,
    schedule: tuple[CashFlow, ...] | None = None,
) -> PricingResult:
    """Price a bond by discounting each cash flow on `curve`, optionally computing implied YTM & risk."""
    full_schedule = schedule if schedule is not None else generate_schedule(bond, calendar)
    flows = remaining_cash_flows(bond, settlement_date, calendar, schedule=full_schedule)
    accrued = accrued_interest(bond, settlement_date, calendar, schedule=full_schedule)

    dirty = sum(cf.total_amount * curve.discount_factor(settlement_date, cf.payment_date) for cf in flows)
    clean = dirty - accrued

    if not compute_ytm:
        return PricingResult(
            bond_id=bond.bond_id,
            settlement_date=settlement_date,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=accrued,
        )

    implied_ytm = yield_to_maturity(
        bond,
        dirty,
        settlement_date,
        calendar=calendar,
        is_clean=False,
        schedule=full_schedule,
    )
    risk = price_from_yield(bond, implied_ytm, settlement_date, calendar=calendar, schedule=full_schedule)
    return PricingResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
        ytm=implied_ytm,
        macaulay_duration=risk.macaulay_duration,
        modified_duration=risk.modified_duration,
        convexity=risk.convexity,
        dv01=risk.dv01,
    )
