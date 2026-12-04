"""Validated domain models, conventions, and data structures for bond pricing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from enum import Enum


class ValidationError(ValueError):
    """Raised when market data, term sheets, or CLI inputs fail validation."""


class DayCountConvention(str, Enum):
    """Supported day-count conventions."""

    THIRTY_360 = "30/360"
    ACT_365F = "Act/365F"
    ACT_ACT_ICMA = "Act/Act ICMA"

    @classmethod
    def parse(cls, value: str) -> "DayCountConvention":
        """Parse a day-count convention string case-insensitively."""
        if not isinstance(value, str):
            raise ValidationError(f"Day-count convention must be a string, got {type(value).__name__}.")
        normalized = value.strip().upper().replace("_", " ").replace("-", " ")
        mapping = {
            "30/360": cls.THIRTY_360,
            "30/360 US": cls.THIRTY_360,
            "30/360 BOND": cls.THIRTY_360,
            "THIRTY360": cls.THIRTY_360,
            "ACT/365F": cls.ACT_365F,
            "ACT/365 FIXED": cls.ACT_365F,
            "ACTUAL/365 FIXED": cls.ACT_365F,
            "ACTUAL/365F": cls.ACT_365F,
            "ACT/ACT ICMA": cls.ACT_ACT_ICMA,
            "ACT/ACT": cls.ACT_ACT_ICMA,
            "ACTUAL/ACTUAL ICMA": cls.ACT_ACT_ICMA,
            "ACTUAL/ACTUAL (ICMA)": cls.ACT_ACT_ICMA,
        }
        if normalized not in mapping:
            supported = ", ".join(c.value for c in cls)
            raise ValidationError(f"Unsupported day-count convention '{value}'. Supported: {supported}.")
        return mapping[normalized]


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment rules."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, value: str) -> "BusinessDayConvention":
        """Parse a business-day convention string case-insensitively."""
        if not isinstance(value, str):
            raise ValidationError(f"Business-day convention must be a string, got {type(value).__name__}.")
        normalized = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return cls(normalized)
        except ValueError as exc:
            supported = ", ".join(c.value for c in cls)
            raise ValidationError(
                f"Unsupported business-day convention '{value}'. Supported: {supported}."
            ) from exc


class StubConvention(str, Enum):
    """Supported coupon schedule stub conventions."""

    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"

    @classmethod
    def parse(cls, value: str) -> "StubConvention":
        """Parse a stub convention string case-insensitively."""
        if not isinstance(value, str):
            raise ValidationError(f"Stub convention must be a string, got {type(value).__name__}.")
        normalized = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return cls(normalized)
        except ValueError as exc:
            supported = ", ".join(c.value for c in cls)
            raise ValidationError(f"Unsupported stub convention '{value}'. Supported: {supported}.") from exc


class Frequency(int, Enum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMIANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @classmethod
    def parse(cls, value: str | int) -> "Frequency":
        """Parse a frequency from integer or string name."""
        if isinstance(value, bool):
            raise ValidationError("Frequency cannot be a boolean.")
        if isinstance(value, int):
            try:
                return cls(value)
            except ValueError as exc:
                raise ValidationError(
                    f"Unsupported numeric frequency '{value}'. Supported: 0, 1, 2, 4, 12."
                ) from exc
        if isinstance(value, str):
            normalized = value.strip().upper().replace("-", "").replace("_", "").replace(" ", "")
            mapping = {
                "ZERO": cls.ZERO,
                "ZEROCOUPON": cls.ZERO,
                "0": cls.ZERO,
                "ANNUAL": cls.ANNUAL,
                "ANNUALLY": cls.ANNUAL,
                "1": cls.ANNUAL,
                "SEMIANNUAL": cls.SEMIANNUAL,
                "SEMIANNUALLY": cls.SEMIANNUAL,
                "2": cls.SEMIANNUAL,
                "QUARTERLY": cls.QUARTERLY,
                "4": cls.QUARTERLY,
                "MONTHLY": cls.MONTHLY,
                "12": cls.MONTHLY,
            }
            if normalized in mapping:
                return mapping[normalized]
        raise ValidationError(
            f"Unsupported frequency '{value}'. Supported: ZERO, ANNUAL, SEMIANNUAL, QUARTERLY, MONTHLY."
        )


class CompoundingConvention(str, Enum):
    """Yield-curve zero-rate compounding convention."""

    CONTINUOUS = "CONTINUOUS"
    ANNUAL = "ANNUAL"
    SEMIANNUAL = "SEMIANNUAL"
    SIMPLE = "SIMPLE"

    @classmethod
    def parse(cls, value: str) -> "CompoundingConvention":
        """Parse compounding convention string case-insensitively."""
        if not isinstance(value, str):
            raise ValidationError(f"Compounding convention must be a string, got {type(value).__name__}.")
        normalized = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return cls(normalized)
        except ValueError as exc:
            supported = ", ".join(c.value for c in cls)
            raise ValidationError(
                f"Unsupported compounding convention '{value}'. Supported: {supported}."
            ) from exc


def _require_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError(f"Field '{name}' must be a finite number, got {value!r}.")


@dataclass(frozen=True)
class BondTermSheet:
    """Validated term sheet for a fixed-coupon or zero-coupon bullet bond."""

    bond_id: str
    face_value: float
    coupon_rate: float
    issue_date: date
    maturity_date: date
    frequency: Frequency
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_convention: StubConvention = StubConvention.SHORT_FRONT
    end_of_month: bool = False
    accrual_adjusted: bool = False
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    yield_frequency: int | None = None
    currency: str = "INR"

    def __post_init__(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip():
            raise ValidationError("Field 'bond_id' must be a non-empty string.")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValidationError("Field 'currency' must be a non-empty string.")
        _require_finite("face_value", self.face_value)
        _require_finite("coupon_rate", self.coupon_rate)
        if self.face_value <= 0.0:
            raise ValidationError(f"Field 'face_value' must be positive, got {self.face_value}.")
        if self.coupon_rate < 0.0:
            raise ValidationError(f"Field 'coupon_rate' cannot be negative, got {self.coupon_rate}.")
        if not isinstance(self.issue_date, date) or not isinstance(self.maturity_date, date):
            raise ValidationError("Fields 'issue_date' and 'maturity_date' must be valid dates.")
        if self.maturity_date <= self.issue_date:
            raise ValidationError(
                f"Maturity date ({self.maturity_date}) must be strictly after issue date ({self.issue_date})."
            )
        if self.frequency == Frequency.ZERO and self.coupon_rate != 0.0:
            raise ValidationError(
                f"Zero-coupon bond '{self.bond_id}' must have coupon_rate == 0.0, got {self.coupon_rate}."
            )
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date < self.maturity_date):
                raise ValidationError(
                    f"first_coupon_date ({self.first_coupon_date}) must lie strictly between "
                    f"issue_date ({self.issue_date}) and maturity_date ({self.maturity_date})."
                )
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date < self.penultimate_coupon_date < self.maturity_date):
                raise ValidationError(
                    f"penultimate_coupon_date ({self.penultimate_coupon_date}) must lie strictly between "
                    f"issue_date ({self.issue_date}) and maturity_date ({self.maturity_date})."
                )
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValidationError(
                f"first_coupon_date ({self.first_coupon_date}) cannot be after "
                f"penultimate_coupon_date ({self.penultimate_coupon_date})."
            )
        if self.yield_frequency is not None:
            if isinstance(self.yield_frequency, bool) or self.yield_frequency not in (1, 2, 4, 12):
                raise ValidationError(
                    f"yield_frequency must be one of 1, 2, 4, 12, got {self.yield_frequency!r}."
                )

    @property
    def effective_yield_frequency(self) -> int:
        """Compounding frequency used for YTM, duration, convexity, and DV01."""
        if self.yield_frequency is not None:
            return self.yield_frequency
        if self.frequency == Frequency.ZERO:
            return 1
        return int(self.frequency.value)


@dataclass(frozen=True)
class CashFlow:
    """Single scheduled coupon and/or principal cash flow."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    accrual_factor: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    is_stub: bool = False


@dataclass(frozen=True)
class PricingResult:
    """Deterministic pricing and risk output for a single bond."""

    bond_id: str
    settlement_date: date
    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: float | None = None
    macaulay_duration: float | None = None
    modified_duration: float | None = None
    convexity: float | None = None
    dv01: float | None = None
