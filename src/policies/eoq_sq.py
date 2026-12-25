"""B1. Legalize the fixed lot once, before choosing a count."""

from decimal import Decimal
from .base import Rule
from .rounding import legalize
from .statistics import reference_batch


def count_to_cross(s, ip, batch):
    gap = Decimal(str(s)) - Decimal(str(ip))
    return int(gap // Decimal(str(batch))) + 1


def compute(cfg, p, w, ip, step):
    m, sd, safety, s = w.normal(cfg.alpha)
    eoq, batch, flags = reference_batch(
        p.fixed_order_cost, w.mu, p.holding_cost, cfg.review_period
    )
    trigger = ip <= s
    variant = "multi_batch" if cfg.multi_batch else "main"
    if not batch:
        return Rule(
            m, sd, max(0, -ip), trigger, safety, s, flags=flags, variant=variant
        )
    unit = legalize(batch, p.minimum_order_quantity, step, p.is_divisible)
    raw_n = legal_n = int(trigger)
    shortfall = max(0, s - ip - unit.packed) if trigger else None
    if trigger and ip + unit.packed <= s:
        flags += ("single_batch_not_above_threshold",)
    if batch < p.minimum_order_quantity:
        flags += ("batch_below_moq",)
    if cfg.multi_batch and trigger:
        raw_n = count_to_cross(s, ip, batch)
        legal_n = count_to_cross(s, ip, unit.packed)
        if raw_n != legal_n:
            flags += ("batch_count_changed",)
    return Rule(
        m,
        sd,
        batch * raw_n,
        trigger,
        safety,
        s,
        eoq=eoq,
        flags=flags,
        variant=variant,
        legal=unit.times(legal_n),
        batch=unit.packed,
        raw_n=raw_n,
        legal_n=legal_n,
        shortfall=shortfall,
    )
