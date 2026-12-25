"""B2. Heuristic gap above the periodic threshold."""

from .base import Rule
from .statistics import reference_batch


def compute(cfg, p, w, ip, step):
    m, sd, safety, s = w.normal(cfg.alpha, multiplier=cfg.safety_stock_multiplier)
    eoq, gap, flags = reference_batch(
        p.fixed_order_cost, w.mu, p.holding_cost, cfg.review_period
    )
    target = s + gap * cfg.order_gap_multiplier
    trigger = ip <= s
    return Rule(
        m, sd, target - ip if trigger else 0, trigger, safety, s, target, eoq, flags
    )
