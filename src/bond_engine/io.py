"""Validated file loaders for term sheets, holiday calendars, yield curves, and demand samples."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from typing import Any

from bond_engine.calendar import HolidayCalendar
from bond_engine.curve import YieldCurve
from bond_engine.models import (
    BondTermSheet,
    BusinessDayConvention,
    CompoundingConvention,
    DayCountConvention,
    Frequency,
    StubConvention,
    ValidationError,
)


def _parse_date(value: Any, field_name: str, context: str) -> date:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{context}: field '{field_name}' must be an ISO date string (YYYY-MM-DD).")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValidationError(
            f"{context}: invalid ISO date '{value}' for field '{field_name}'."
        ) from exc


def _parse_optional_date(value: Any, field_name: str, context: str) -> date | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _parse_date(value, field_name, context)


def _parse_float(value: Any, field_name: str, context: str) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"{context}: field '{field_name}' must be a number, got boolean.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"{context}: field '{field_name}' must be numeric, got {value!r}."
        ) from exc


def _parse_bool(value: Any, field_name: str, context: str, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes"):
            return True
        if norm in ("false", "0", "no"):
            return False
    raise ValidationError(f"{context}: field '{field_name}' must be a boolean, got {value!r}.")


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise ValidationError(f"File not found: '{path}'.")
    if not path.is_file():
        raise ValidationError(f"Path is not a regular file: '{path}'.")
    return path


def _read_json(path: Path) -> Any:
    _require_file(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid JSON in '{path}' at line {exc.lineno}: {exc.msg}.") from exc


def parse_bond_dict(raw: dict[str, Any], context: str = "bond") -> BondTermSheet:
    """Validate and construct a BondTermSheet from a dictionary."""
    if not isinstance(raw, dict):
        raise ValidationError(f"{context}: expected object, got {type(raw).__name__}.")

    required = ("bond_id", "face_value", "coupon_rate", "issue_date", "maturity_date", "frequency", "day_count")
    for key in required:
        if key not in raw or raw[key] is None or raw[key] == "":
            raise ValidationError(f"{context}: missing required field '{key}'.")

    yield_freq_raw = raw.get("yield_frequency")
    yield_freq: int | None = None
    if yield_freq_raw is not None and yield_freq_raw != "":
        yield_freq = int(Frequency.parse(yield_freq_raw).value)

    try:
        return BondTermSheet(
            bond_id=str(raw["bond_id"]),
            face_value=_parse_float(raw["face_value"], "face_value", context),
            coupon_rate=_parse_float(raw["coupon_rate"], "coupon_rate", context),
            issue_date=_parse_date(raw["issue_date"], "issue_date", context),
            maturity_date=_parse_date(raw["maturity_date"], "maturity_date", context),
            frequency=Frequency.parse(raw["frequency"]),
            day_count=DayCountConvention.parse(str(raw["day_count"])),
            business_day_convention=BusinessDayConvention.parse(
                str(raw.get("business_day_convention") or "MODIFIED_FOLLOWING")
            ),
            stub_convention=StubConvention.parse(str(raw.get("stub_convention") or "SHORT_FRONT")),
            end_of_month=_parse_bool(raw.get("end_of_month"), "end_of_month", context, default=False),
            accrual_adjusted=_parse_bool(
                raw.get("accrual_adjusted"), "accrual_adjusted", context, default=False
            ),
            first_coupon_date=_parse_optional_date(
                raw.get("first_coupon_date"), "first_coupon_date", context
            ),
            penultimate_coupon_date=_parse_optional_date(
                raw.get("penultimate_coupon_date"), "penultimate_coupon_date", context
            ),
            yield_frequency=yield_freq,
            currency=str(raw.get("currency") or "INR"),
        )
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"{context}: {exc}") from exc


def load_bond_term_sheets(path: Path) -> list[BondTermSheet]:
    """Load and validate one or more BondTermSheet records from JSON or CSV."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = _read_json(path)
        if isinstance(payload, dict) and "bonds" in payload:
            items = payload["bonds"]
        elif isinstance(payload, dict):
            items = [payload]
        elif isinstance(payload, list):
            items = payload
        else:
            raise ValidationError(f"'{path}': expected JSON object, list, or {{'bonds': [...]}}.")
        if not items:
            raise ValidationError(f"'{path}': contains zero bond records.")
        return [parse_bond_dict(item, context=f"{path}[{idx}]") for idx, item in enumerate(items)]

    if suffix == ".csv":
        _require_file(path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        if not rows:
            raise ValidationError(f"'{path}': CSV contains no data rows.")
        return [parse_bond_dict(row, context=f"{path}:row {idx + 2}") for idx, row in enumerate(rows)]

    raise ValidationError(f"Unsupported bond file extension '{path.suffix}'; use .json or .csv.")


def load_holiday_calendar(path: Path) -> HolidayCalendar:
    """Load holiday dates from JSON or CSV into a HolidayCalendar."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = _read_json(path)
        if isinstance(payload, dict):
            name = str(payload.get("name") or path.stem)
            raw_dates = payload.get("holidays")
            if not isinstance(raw_dates, list):
                raise ValidationError(f"'{path}': expected 'holidays' list in calendar JSON.")
        elif isinstance(payload, list):
            name = path.stem
            raw_dates = payload
        else:
            raise ValidationError(f"'{path}': expected JSON list or {{'holidays': [...]}}.")
        parsed = [_parse_date(d, "holidays", f"{path}[{idx}]") for idx, d in enumerate(raw_dates)]
        return HolidayCalendar.from_dates(parsed, name=name)

    if suffix == ".csv":
        _require_file(path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "date" not in reader.fieldnames:
                raise ValidationError(f"'{path}': holiday CSV must contain a 'date' column.")
            parsed = [
                _parse_date(row["date"], "date", f"{path}:row {idx + 2}")
                for idx, row in enumerate(reader)
            ]
        return HolidayCalendar.from_dates(parsed, name=path.stem)

    raise ValidationError(f"Unsupported calendar file extension '{path.suffix}'; use .json or .csv.")


def load_yield_curve(path: Path, anchor_date: date | None = None) -> YieldCurve:
    """Load and validate a YieldCurve from JSON or CSV."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = _read_json(path)
        if not isinstance(payload, dict):
            raise ValidationError(f"'{path}': yield curve JSON must be an object.")
        anchor = (
            _parse_date(payload["anchor_date"], "anchor_date", str(path))
            if "anchor_date" in payload and payload["anchor_date"]
            else anchor_date
        )
        if anchor is None:
            raise ValidationError(f"'{path}': missing 'anchor_date' in yield curve.")
        dc = DayCountConvention.parse(str(payload.get("day_count") or "Act/365F"))
        comp = CompoundingConvention.parse(str(payload.get("compounding") or "CONTINUOUS"))
        points = payload.get("points")
        if not isinstance(points, list) or not points:
            raise ValidationError(f"'{path}': yield curve requires non-empty 'points' list.")

        if "date" in points[0]:
            pillar_dates = [
                _parse_date(pt.get("date"), "date", f"{path}.points[{idx}]")
                for idx, pt in enumerate(points)
            ]
            rates = [
                _parse_float(pt.get("rate"), "rate", f"{path}.points[{idx}]")
                for idx, pt in enumerate(points)
            ]
            return YieldCurve.from_dates(
                anchor_date=anchor,
                pillar_dates=pillar_dates,
                rates=rates,
                day_count=dc,
                compounding=comp,
            )

        tenors = tuple(
            _parse_float(pt.get("tenor_years"), "tenor_years", f"{path}.points[{idx}]")
            for idx, pt in enumerate(points)
        )
        rates = tuple(
            _parse_float(pt.get("rate"), "rate", f"{path}.points[{idx}]")
            for idx, pt in enumerate(points)
        )
        return YieldCurve(
            anchor_date=anchor,
            tenors=tenors,
            rates=rates,
            day_count=dc,
            compounding=comp,
        )

    if suffix == ".csv":
        _require_file(path)
        if anchor_date is None:
            raise ValidationError(f"'{path}': anchor_date is required when loading CSV yield curve.")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        if not rows:
            raise ValidationError(f"'{path}': CSV contains no yield curve rows.")
        if "tenor_years" in rows[0]:
            tenors = tuple(
                _parse_float(r.get("tenor_years"), "tenor_years", f"{path}:row {idx + 2}")
                for idx, r in enumerate(rows)
            )
            rates = tuple(
                _parse_float(r.get("rate"), "rate", f"{path}:row {idx + 2}")
                for idx, r in enumerate(rows)
            )
            return YieldCurve(anchor_date=anchor_date, tenors=tenors, rates=rates)
        if "date" in rows[0]:
            pillar_dates = [
                _parse_date(r.get("date"), "date", f"{path}:row {idx + 2}")
                for idx, r in enumerate(rows)
            ]
            rates = [
                _parse_float(r.get("rate"), "rate", f"{path}:row {idx + 2}")
                for idx, r in enumerate(rows)
            ]
            return YieldCurve.from_dates(anchor_date=anchor_date, pillar_dates=pillar_dates, rates=rates)
        raise ValidationError(f"'{path}': yield curve CSV must contain 'tenor_years' or 'date' and 'rate'.")

    raise ValidationError(f"Unsupported yield curve extension '{path.suffix}'; use .json or .csv.")


def load_demand_samples(path: Path) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    """Load (price, quantity) demand observations from CSV or JSON."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        _require_file(path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        if not rows:
            raise ValidationError(f"'{path}': demand sample CSV is empty.")
        if "price" not in rows[0] or "quantity" not in rows[0]:
            raise ValidationError(f"'{path}': demand CSV must include 'price' and 'quantity' columns.")
        prices = [
            _parse_float(r["price"], "price", f"{path}:row {idx + 2}") for idx, r in enumerate(rows)
        ]
        quantities = [
            _parse_float(r["quantity"], "quantity", f"{path}:row {idx + 2}")
            for idx, r in enumerate(rows)
        ]
        return prices, quantities, rows

    if suffix == ".json":
        payload = _read_json(path)
        rows = payload["observations"] if isinstance(payload, dict) and "observations" in payload else payload
        if not isinstance(rows, list) or not rows:
            raise ValidationError(f"'{path}': expected non-empty observations list.")
        prices = [
            _parse_float(r.get("price"), "price", f"{path}[{idx}]") for idx, r in enumerate(rows)
        ]
        quantities = [
            _parse_float(r.get("quantity"), "quantity", f"{path}[{idx}]")
            for idx, r in enumerate(rows)
        ]
        return prices, quantities, rows

    raise ValidationError(f"Unsupported demand sample extension '{path.suffix}'; use .json or .csv.")
