"""High-throughput NumPy vectorized batch bond pricing matching single-bond semantics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from bond_engine.calendar import HolidayCalendar
from bond_engine.curve import YieldCurve
from bond_engine.daycount import year_fraction
from bond_engine.models import (
    BondTermSheet,
    CompoundingConvention,
    PricingResult,
    ValidationError,
)
from bond_engine.pricing import (
    accrued_interest,
    discount_times_years,
    remaining_cash_flows,
)
from bond_engine.schedule import generate_schedule


@dataclass(frozen=True)
class BatchPricingResult:
    """Vectorized NumPy output arrays for a batch of N bonds."""

    bond_ids: tuple[str, ...]
    settlement_dates: tuple[date, ...]
    dirty_prices: NDArray[np.float64]
    clean_prices: NDArray[np.float64]
    accrued_interests: NDArray[np.float64]
    ytms: NDArray[np.float64] | None = None
    macaulay_durations: NDArray[np.float64] | None = None
    modified_durations: NDArray[np.float64] | None = None
    convexities: NDArray[np.float64] | None = None
    dv01s: NDArray[np.float64] | None = None

    def to_results(self) -> list[PricingResult]:
        """Convert vectorized arrays into per-bond PricingResult objects."""
        results: list[PricingResult] = []
        for idx, (bond_id, settle) in enumerate(zip(self.bond_ids, self.settlement_dates)):
            results.append(
                PricingResult(
                    bond_id=bond_id,
                    settlement_date=settle,
                    dirty_price=float(self.dirty_prices[idx]),
                    clean_price=float(self.clean_prices[idx]),
                    accrued_interest=float(self.accrued_interests[idx]),
                    ytm=float(self.ytms[idx]) if self.ytms is not None else None,
                    macaulay_duration=(
                        float(self.macaulay_durations[idx])
                        if self.macaulay_durations is not None
                        else None
                    ),
                    modified_duration=(
                        float(self.modified_durations[idx])
                        if self.modified_durations is not None
                        else None
                    ),
                    convexity=float(self.convexities[idx]) if self.convexities is not None else None,
                    dv01=float(self.dv01s[idx]) if self.dv01s is not None else None,
                )
            )
        return results


@dataclass(frozen=True)
class CompiledBatch:
    """Pre-compiled rectangular NumPy cash-flow tensors for repeated batch/stress pricing."""

    bond_ids: tuple[str, ...]
    settlement_dates: tuple[date, ...]
    amounts: NDArray[np.float64]  # (N, K)
    times: NDArray[np.float64]  # (N, K)
    mask: NDArray[np.bool_]  # (N, K)
    freqs: NDArray[np.float64]  # (N,)
    accrued: NDArray[np.float64]  # (N,)
    payment_dates: tuple[tuple[date, ...], ...]

    @classmethod
    def compile(
        cls,
        bonds: Sequence[BondTermSheet],
        settlement_dates: date | Sequence[date],
        calendar: HolidayCalendar | None = None,
    ) -> "CompiledBatch":
        """Compile bond schedules into contiguous NumPy arrays using single-bond primitives."""
        if not bonds:
            raise ValidationError("Batch requires at least one bond.")

        n_bonds = len(bonds)
        if isinstance(settlement_dates, date):
            settle_tuple = tuple(settlement_dates for _ in range(n_bonds))
        else:
            settle_tuple = tuple(settlement_dates)
            if len(settle_tuple) != n_bonds:
                raise ValidationError(
                    f"Number of settlement dates ({len(settle_tuple)}) must match bonds ({n_bonds})."
                )

        per_bond_amounts: list[tuple[float, ...]] = []
        per_bond_times: list[tuple[float, ...]] = []
        per_bond_pay_dates: list[tuple[date, ...]] = []
        accrued_list: list[float] = []
        freq_list: list[float] = []
        max_k = 0

        for bond, settle in zip(bonds, settle_tuple):
            full_sched = generate_schedule(bond, calendar)
            flows = remaining_cash_flows(bond, settle, calendar, schedule=full_sched)
            acc = accrued_interest(bond, settle, calendar, schedule=full_sched)
            t_vec = discount_times_years(bond, settle, flows)
            amt_vec = tuple(cf.total_amount for cf in flows)
            pay_vec = tuple(cf.payment_date for cf in flows)

            per_bond_amounts.append(amt_vec)
            per_bond_times.append(t_vec)
            per_bond_pay_dates.append(pay_vec)
            accrued_list.append(acc)
            freq_list.append(float(bond.effective_yield_frequency))
            if len(amt_vec) > max_k:
                max_k = len(amt_vec)

        amounts = np.zeros((n_bonds, max_k), dtype=np.float64)
        times = np.zeros((n_bonds, max_k), dtype=np.float64)
        mask = np.zeros((n_bonds, max_k), dtype=np.bool_)

        for idx, (amt_vec, t_vec) in enumerate(zip(per_bond_amounts, per_bond_times)):
            k = len(amt_vec)
            amounts[idx, :k] = amt_vec
            times[idx, :k] = t_vec
            mask[idx, :k] = True

        return cls(
            bond_ids=tuple(b.bond_id for b in bonds),
            settlement_dates=settle_tuple,
            amounts=amounts,
            times=times,
            mask=mask,
            freqs=np.asarray(freq_list, dtype=np.float64),
            accrued=np.asarray(accrued_list, dtype=np.float64),
            payment_dates=tuple(per_bond_pay_dates),
        )

    def price_yields(self, yields: float | Sequence[float] | NDArray[np.float64]) -> BatchPricingResult:
        """Vectorized pricing and analytical risk metrics for N yields."""
        y_arr = np.asarray(yields, dtype=np.float64)
        if y_arr.ndim == 0:
            y_arr = np.full(len(self.bond_ids), float(y_arr), dtype=np.float64)
        elif y_arr.shape != (len(self.bond_ids),):
            raise ValidationError(
                f"Yields shape {y_arr.shape} must be scalar or ({len(self.bond_ids)},)."
            )

        if not np.all(np.isfinite(y_arr)):
            raise ValidationError("All batch yields must be finite numbers.")

        base = 1.0 + y_arr / self.freqs
        if np.any(base <= 0.0):
            raise ValidationError("Invalid yield in batch: 1 + y / f must be strictly positive.")

        exponents = self.freqs[:, None] * self.times
        # Mask padding columns cleanly so unused cells contribute 0.0.
        df = np.where(self.mask, np.power(base[:, None], -exponents), 0.0)
        pv = self.amounts * df

        dirty = np.sum(pv, axis=1)
        clean = dirty - self.accrued

        inv_base = (1.0 / base)[:, None]
        inv_base2 = inv_base * inv_base

        mac_num = np.sum(self.times * pv, axis=1)
        dp_dy = -np.sum(pv * self.times * inv_base, axis=1)
        d2p_dy2 = np.sum(
            pv * self.times * (self.times + 1.0 / self.freqs[:, None]) * inv_base2,
            axis=1,
        )

        macaulay_dur = mac_num / dirty
        modified_dur = -dp_dy / dirty
        convexity = d2p_dy2 / dirty
        dv01 = -dp_dy * 1e-4

        return BatchPricingResult(
            bond_ids=self.bond_ids,
            settlement_dates=self.settlement_dates,
            dirty_prices=dirty,
            clean_prices=clean,
            accrued_interests=self.accrued.copy(),
            ytms=y_arr.copy(),
            macaulay_durations=macaulay_dur,
            modified_durations=modified_dur,
            convexities=convexity,
            dv01s=dv01,
        )

    def price_yield_matrix(self, yield_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        """Vectorized dirty prices for shape (N, S) yield shocks across all N bonds."""
        ymat = np.asarray(yield_matrix, dtype=np.float64)
        if ymat.ndim != 2 or ymat.shape[0] != len(self.bond_ids):
            raise ValidationError(
                f"yield_matrix must have shape ({len(self.bond_ids)}, S), got {ymat.shape}."
            )
        if not np.all(np.isfinite(ymat)):
            raise ValidationError("yield_matrix contains non-finite values.")

        base = 1.0 + ymat / self.freqs[:, None]  # (N, S)
        if np.any(base <= 0.0):
            raise ValidationError("yield_matrix contains yield with 1 + y / f <= 0.")

        # Broadcast: base (N, S, 1) ** -(freqs (N, 1, 1) * times (N, 1, K))
        exponents = (self.freqs[:, None] * self.times)[:, None, :]  # (N, 1, K)
        df = np.where(self.mask[:, None, :], np.power(base[:, :, None], -exponents), 0.0)
        return np.sum(self.amounts[:, None, :] * df, axis=2)

    def price_curve(self, curve: YieldCurve) -> BatchPricingResult:
        """Vectorized curve discounting matching single-bond `price_from_curve`."""
        n_bonds, max_k = self.amounts.shape
        t_cf = np.zeros((n_bonds, max_k), dtype=np.float64)
        t_val = np.zeros(n_bonds, dtype=np.float64)

        for idx, (settle, pay_dates) in enumerate(zip(self.settlement_dates, self.payment_dates)):
            if settle < curve.anchor_date:
                raise ValidationError(
                    f"Settlement date ({settle}) cannot precede curve anchor date ({curve.anchor_date})."
                )
            t_val[idx] = (
                0.0
                if settle == curve.anchor_date
                else year_fraction(curve.anchor_date, settle, curve.day_count)
            )
            for k, pdate in enumerate(pay_dates):
                t_cf[idx, k] = year_fraction(curve.anchor_date, pdate, curve.day_count)

        tenors = np.asarray(curve.tenors, dtype=np.float64)
        rates = np.asarray(curve.rates, dtype=np.float64)

        r_cf = np.interp(t_cf, tenors, rates)
        r_val = np.interp(t_val, tenors, rates)

        df_cf = _vectorized_df(r_cf, t_cf, curve.compounding)
        df_val = _vectorized_df(r_val, t_val, curve.compounding)

        df = np.where(self.mask, df_cf / df_val[:, None], 0.0)
        dirty = np.sum(self.amounts * df, axis=1)
        clean = dirty - self.accrued

        return BatchPricingResult(
            bond_ids=self.bond_ids,
            settlement_dates=self.settlement_dates,
            dirty_prices=dirty,
            clean_prices=clean,
            accrued_interests=self.accrued.copy(),
        )


def _vectorized_df(
    rates: NDArray[np.float64],
    tenors: NDArray[np.float64],
    compounding: CompoundingConvention,
) -> NDArray[np.float64]:
    if compounding == CompoundingConvention.CONTINUOUS:
        return np.where(tenors <= 0.0, 1.0, np.exp(-rates * tenors))
    if compounding == CompoundingConvention.ANNUAL:
        return np.where(tenors <= 0.0, 1.0, np.power(1.0 + rates, -tenors))
    if compounding == CompoundingConvention.SEMIANNUAL:
        return np.where(tenors <= 0.0, 1.0, np.power(1.0 + 0.5 * rates, -2.0 * tenors))
    if compounding == CompoundingConvention.SIMPLE:
        return np.where(tenors <= 0.0, 1.0, 1.0 / (1.0 + rates * tenors))
    raise ValidationError(f"Unsupported compounding convention: {compounding}")


def price_batch_from_yield(
    bonds: Sequence[BondTermSheet],
    yields: float | Sequence[float] | NDArray[np.float64],
    settlement_dates: date | Sequence[date],
    calendar: HolidayCalendar | None = None,
) -> BatchPricingResult:
    """Compile and price a batch of bonds from yields in vectorized NumPy."""
    compiled = CompiledBatch.compile(bonds, settlement_dates, calendar=calendar)
    return compiled.price_yields(yields)


def price_batch_from_curve(
    bonds: Sequence[BondTermSheet],
    curve: YieldCurve,
    settlement_dates: date | Sequence[date],
    calendar: HolidayCalendar | None = None,
) -> BatchPricingResult:
    """Compile and price a batch of bonds against a yield curve in vectorized NumPy."""
    compiled = CompiledBatch.compile(bonds, settlement_dates, calendar=calendar)
    return compiled.price_curve(curve)
