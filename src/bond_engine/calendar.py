"""Holiday calendar, date arithmetic, leap-year, and business-day adjustment rules."""

from __future__ import annotations

import calendar as py_calendar
from dataclasses import dataclass, field
from datetime import date, timedelta

from bond_engine.models import BusinessDayConvention


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian year is a leap year."""
    return py_calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Return the number of calendar days in the given year and month."""
    return py_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(anchor: date, months: int, end_of_month: bool = False) -> date:
    """Shift `anchor` by `months` (positive or negative) preserving month-end if requested."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    max_day = days_in_month(target_year, target_month)
    if end_of_month and is_end_of_month(anchor):
        target_day = max_day
    else:
        target_day = min(anchor.day, max_day)
    return date(target_year, target_month, target_day)


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable business-day calendar with configurable holidays and weekends."""

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))
    name: str = "DEFAULT"

    @classmethod
    def from_dates(
        cls,
        dates: list[date] | set[date] | tuple[date, ...],
        name: str = "CUSTOM",
        weekend_days: frozenset[int] = frozenset({5, 6}),
    ) -> "HolidayCalendar":
        """Construct a calendar from a collection of holiday dates."""
        return cls(holidays=frozenset(dates), weekend_days=weekend_days, name=name)

    def is_holiday(self, d: date) -> bool:
        """Return True if `d` is a weekend or an explicit holiday."""
        return d.weekday() in self.weekend_days or d in self.holidays

    def is_business_day(self, d: date) -> bool:
        """Return True if `d` is a valid business day."""
        return not self.is_holiday(d)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust date `d` according to the specified business-day convention."""
        if convention == BusinessDayConvention.UNADJUSTED:
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            return self._shift_until_business_day(d, step=1)

        if convention == BusinessDayConvention.PRECEDING:
            return self._shift_until_business_day(d, step=-1)

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            adjusted = self._shift_until_business_day(d, step=1)
            if adjusted.month != d.month:
                return self._shift_until_business_day(d, step=-1)
            return adjusted

        if convention == BusinessDayConvention.MODIFIED_PRECEDING:
            adjusted = self._shift_until_business_day(d, step=-1)
            if adjusted.month != d.month:
                return self._shift_until_business_day(d, step=1)
            return adjusted

        raise ValueError(f"Unhandled business-day convention: {convention}")

    def _shift_until_business_day(self, d: date, step: int) -> date:
        delta = timedelta(days=step)
        current = d
        # Guard against pathological calendars with all 7 weekdays marked as weekend.
        for _ in range(3660):
            if self.is_business_day(current):
                return current
            current += delta
        raise ValueError(f"Could not find a business day within 10 years of {d}.")
