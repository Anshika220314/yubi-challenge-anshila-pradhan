"""Price elasticity of demand estimation with exact Student-t confidence intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ElasticityEstimate:
    """Log-log OLS estimate of price elasticity of demand with confidence interval."""

    n_observations: int
    elasticity: float
    intercept: float
    standard_error: float
    t_statistic: float
    p_value: float
    r_squared: float
    confidence_level: float
    ci_lower: float
    ci_upper: float
    degrees_of_freedom: int

    def project_demand_change(self, pct_price_change: float) -> tuple[float, float, float]:
        """Return (lower, point, upper) projected fractional demand change for a price move."""
        point = self.elasticity * pct_price_change
        bound_a = self.ci_lower * pct_price_change
        bound_b = self.ci_upper * pct_price_change
        return min(bound_a, bound_b), point, max(bound_a, bound_b)


def estimate_price_elasticity(
    prices: Sequence[float],
    quantities: Sequence[float],
    confidence_level: float = 0.95,
) -> ElasticityEstimate:
    """Estimate constant-elasticity log-log demand model ln(Q) = a + eps * ln(P)."""
    from bond_engine.models import ValidationError

    if len(prices) != len(quantities):
        raise ValidationError(
            f"Prices length ({len(prices)}) must match quantities length ({len(quantities)})."
        )
    n = len(prices)
    if n < 3:
        raise ValidationError(
            f"At least 3 observations are required for elasticity confidence intervals, got {n}."
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValidationError(
            f"confidence_level must lie strictly between 0 and 1, got {confidence_level}."
        )

    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)

    if not np.all(np.isfinite(p_arr)) or not np.all(p_arr > 0.0):
        raise ValidationError("All demand sample prices must be finite and strictly positive.")
    if not np.all(np.isfinite(q_arr)) or not np.all(q_arr > 0.0):
        raise ValidationError("All demand sample quantities must be finite and strictly positive.")

    x = np.log(p_arr)
    y = np.log(q_arr)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean

    s_xx = float(np.dot(dx, dx))
    if s_xx <= 1e-15:
        raise ValidationError("Log-prices have zero variance; price elasticity is unidentifiable.")

    s_xy = float(np.dot(dx, dy))
    s_yy = float(np.dot(dy, dy))

    slope = s_xy / s_xx
    intercept = y_mean - slope * x_mean

    residuals = y - (intercept + slope * x)
    sse = float(np.dot(residuals, residuals))
    df = n - 2
    mse = max(0.0, sse / df)
    se = math.sqrt(mse / s_xx)

    r_squared = 1.0 if s_yy <= 1e-15 else max(0.0, min(1.0, 1.0 - sse / s_yy))

    if se == 0.0:
        t_stat = math.copysign(math.inf, slope) if slope != 0.0 else 0.0
        p_val = 0.0 if slope != 0.0 else 1.0
        ci_lower = slope
        ci_upper = slope
    else:
        t_stat = slope / se
        p_val = 2.0 * (1.0 - student_t_cdf(abs(t_stat), df))
        t_crit = student_t_ppf(1.0 - 0.5 * (1.0 - confidence_level), df)
        margin = t_crit * se
        ci_lower = slope - margin
        ci_upper = slope + margin

    return ElasticityEstimate(
        n_observations=n,
        elasticity=slope,
        intercept=intercept,
        standard_error=se,
        t_statistic=t_stat,
        p_value=p_val,
        r_squared=r_squared,
        confidence_level=confidence_level,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        degrees_of_freedom=df,
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta via modified Lentz method."""
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    """Exact cumulative distribution function for Student-t with `df` degrees of freedom."""
    if df <= 0:
        raise ValueError(f"Degrees of freedom must be positive, got {df}.")
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    ib = regularized_incomplete_beta(0.5 * df, 0.5, x)
    if t > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def student_t_ppf(q: float, df: int) -> float:
    """Exact inverse CDF (quantile) for Student-t with `df` degrees of freedom."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"Quantile q must lie strictly in (0, 1), got {q}.")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -student_t_ppf(1.0 - q, df)

    lo = 0.0
    hi = 1.0
    while student_t_cdf(hi, df) < q:
        hi *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)
