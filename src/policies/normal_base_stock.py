"""B0. The aggregated-normal version is a diagnostic only."""

from .base import Rule


def compute(cfg, p, w, ip, step):
    m, sd, safety, target = w.normal(cfg.alpha, cfg.normal_on_totals)
    return Rule(
        m,
        sd,
        max(0, target - ip),
        ip < target,
        safety,
        target=target,
        variant="normal_on_totals" if cfg.normal_on_totals else "main",
    )
