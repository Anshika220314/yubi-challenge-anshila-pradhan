"""Validated zero-rate yield curve with linear interpolation and discount factors."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date

from bond_engine.daycount import year_fraction
from bond_engine.models import CompoundingConvention, DayCountConvention, ValidationError


@dataclass(frozen=True)
class YieldCurve:
    """Deterministic zero-coupon yield curve with linear rate interpolation."""

    anchor_date: date
    tenors: tuple[float, ...]
    rates: tuple[float, ...]
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS

    def __post_init__(self) -> None:
        if not isinstance(self.anchor_date, date):
            raise ValidationError("YieldCurve 'anchor_date' must be a valid date.")
        if not self.tenors or len(self.tenors) != len(self.rates):
            raise ValidationError("YieldCurve requires non-empty matching 'tenors' and 'rates'.")

        prev_t: float | None = None
        for idx, (t, r) in enumerate(zip(self.tenors, self.rates)):
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
                raise ValidationError(f"YieldCurve tenor at index {idx} must be finite, got {t!r}.")
            if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r):
                raise ValidationError(f"YieldCurve rate at index {idx} must be finite, got {r!r}.")
            if t < 0.0:
                raise ValidationError(f"YieldCurve tenor at index {idx} cannot be negative, got {t}.")
            if prev_t is not None and t <= prev_t:
                raise ValidationError(
                    f"YieldCurve tenors must be strictly increasing: {prev_t} followed by {t}."
                )
            if self.compounding == CompoundingConvention.ANNUAL and r <= -1.0:
                raise ValidationError(f"Annual compounded rate must be > -1.0, got {r}.")
            if self.compounding == CompoundingConvention.SEMIANNUAL and r <= -2.0:
                raise ValidationError(f"Semiannual compounded rate must be > -2.0, got {r}.")
            if self.compounding == CompoundingConvention.SIMPLE and (1.0 + r * t) <= 0.0:
                raise ValidationError(f"Simple rate produces non-positive discount factor at t={t}, r={r}.")
            prev_t = float(t)

    @classmethod
    def from_dates(
        cls,
        anchor_date: date,
        pillar_dates: list[date],
        rates: list[float],
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
        compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS,
    ) -> "YieldCurve":
        """Construct a yield curve from pillar dates and zero rates."""
        if not pillar_dates:
            raise ValidationError("YieldCurve requires at least one pillar date.")
        tenors = tuple(year_fraction(anchor_date, d, day_count) for d in pillar_dates)
        return cls(
            anchor_date=anchor_date,
            tenors=tenors,
            rates=tuple(float(r) for r in rates),
            day_count=day_count,
            compounding=compounding,
        )

    def zero_rate(self, t: float) -> float:
        """Linearly interpolate the zero rate at tenor `t` with flat extrapolation."""
        if t <= self.tenors[0]:
            return self.rates[0]
        if t >= self.tenors[-1]:
            return self.rates[-1]
        idx = bisect_right(self.tenors, t)
        t0, t1 = self.tenors[idx - 1], self.tenors[idx]
        r0, r1 = self.rates[idx - 1], self.rates[idx]
        weight = (t - t0) / (t1 - t0)
        return r0 + weight * (r1 - r0)

    def discount_factor_at_time(self, t: float) -> float:
        """Compute P(0, t) from the curve anchor date."""
        if t <= 0.0:
            return 1.0
        r = self.zero_rate(t)
        if self.compounding == CompoundingConvention.CONTINUOUS:
            return math.exp(-r * t)
        if self.compounding == CompoundingConvention.ANNUAL:
            return (1.0 + r) ** (-t)
        if self.compounding == CompoundingConvention.SEMIANNUAL:
            return (1.0 + 0.5 * r) ** (-2.0 * t)
        if self.compounding == CompoundingConvention.SIMPLE:
            return 1.0 / (1.0 + r * t)
        raise ValidationError(f"Unsupported compounding convention: {self.compounding}")

    def discount_factor(self, valuation_date: date, cashflow_date: date) -> float:
        """Compute the discount factor from `cashflow_date` back to `valuation_date`."""
        if valuation_date < self.anchor_date:
            raise ValidationError(
                f"Valuation date ({valuation_date}) cannot precede curve anchor date ({self.anchor_date})."
            )
        if cashflow_date <= valuation_date:
            return 1.0
        t_cf = year_fraction(self.anchor_date, cashflow_date, self.day_count)
        df_cf = self.discount_factor_at_time(t_cf)
        if valuation_date == self.anchor_date:
            return df_cf
        t_val = year_fraction(self.anchor_date, valuation_date, self.day_count)
        df_val = self.discount_factor_at_time(t_val)
        return df_cf / df_val
