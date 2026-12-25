"""Weekly descriptive statistics and order statistics on chronological totals."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from math import fsum, isfinite, sqrt
from statistics import NormalDist, mean, stdev


def valid(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and isfinite(x)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def protection_samples(history, period):
    require(
        type(period) is int and 1 <= period <= len(history),
        "insufficient protection history",
    )
    require(all(valid(x) and x >= 0 for x in history), "invalid sales")
    return tuple(
        fsum(history[j : j + period]) for j in range(len(history) - period + 1)
    )


def inverse_cdf(samples, alpha):
    require(
        len(samples) > 0 and valid(alpha) and 0 < alpha <= 1, "invalid sample or alpha"
    )
    require(all(valid(x) for x in samples), "nonfinite observation")
    k = int(
        (Decimal(str(alpha)) * len(samples)).to_integral_value(rounding=ROUND_CEILING)
    )
    return k, sorted(samples)[k - 1]


@dataclass(frozen=True, slots=True)
class Weekly:
    mu: float
    sigma: float
    protection: int
    history: tuple

    @classmethod
    def estimate(cls, y, protection):
        require(
            len(y) >= 2 and all(valid(v) and v >= 0 for v in y),
            "invalid weekly history",
        )
        return cls(mean(y), stdev(y), protection, y)

    def normal(self, alpha, on_totals=False, multiplier=1):
        m = self.mu * self.protection
        sd = self.sigma * sqrt(self.protection)
        if on_totals:
            totals = protection_samples(self.history, self.protection)
            require(
                len(totals) >= 2,
                "sample standard deviation needs two protection totals",
            )
            m, sd = mean(totals), stdev(totals)
        safety = NormalDist().inv_cdf(alpha) * sd * multiplier
        return m, sd, safety, m + safety


def reference_batch(fixed, mu, holding, review):
    """Return theoretical EOQ, working batch, and any explicit fallback."""
    require(all(valid(x) and x >= 0 for x in (fixed, mu, holding)), "invalid EOQ input")
    if not mu:
        return None, 0, ("zero_mean_cover_deficit_only",)
    if not holding or not fixed:
        flags = tuple(
            k
            for k, v in (("zero_holding_cost", holding), ("zero_fixed_cost", fixed))
            if not v
        )
        return None, mu * review, flags + ("review_demand_fallback",)
    q = sqrt(2 * fixed * mu / holding)
    require(isfinite(q) and q > 0, "EOQ outside numeric range")
    return q, q, ()
