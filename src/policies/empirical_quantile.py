"""B3. Quantiles of overlapping, chronologically contiguous sums."""

from statistics import mean, stdev
from .base import Rule
from .statistics import inverse_cdf, protection_samples


def compute(cfg, p, w, ip, step):
    samples = protection_samples(w.history, w.protection)
    k, target = inverse_cdf(samples, cfg.alpha)
    flags = ()
    if target == max(samples):
        flags += ("at_sample_max",)
    if len(samples) == 1:
        flags += ("one_protection_sample",)
    return Rule(
        mean(samples),
        stdev(samples) if len(samples) > 1 else None,
        max(0, target - ip),
        ip < target,
        target=target,
        flags=flags,
        samples=samples,
        rank=k,
    )
