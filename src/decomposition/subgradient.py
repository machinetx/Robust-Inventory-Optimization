"""Subgradient computation, Polyak step size rule, and dual projection for Lagrangian Ascent.

Optimization direction (aligned with `phase4/milp_formulation.md`):
- Primal problem MINIMIZES operating loss J(x) subject to coupling constraints g(x) <= 0.
- Dual function L(lambda) = min_{x in X} [ J(x) + lambda^T g(x) ] is CONCAVE in lambda >= 0.
- We MAXIMIZE L(lambda) via projected subgradient ascent:
      lambda^(k+1) = Proj_Lambda( lambda^(k) + alpha^(k) * s^(k) )
  where g_j(x) > 0 (resource overrun) INCREASES shadow price lambda_j, and g_j(x) < 0 (slack)
  DECREASES shadow price lambda_j toward 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from src.optimization.contracts import MILPProblemInput
from .contracts import LagrangianConfig, Multipliers, SubproblemResult


@dataclass(frozen=True, slots=True)
class SubgradientInfo:
    """Subgradient vectors and violation diagnostics for all three coupling families."""

    g_budget: tuple[float, ...]
    g_cap_end: tuple[float, ...]
    g_cap_peak: tuple[float, ...]
    max_budget_violation: float
    max_cap_end_violation: float
    max_cap_peak_violation: float
    max_coupling_violation: float
    raw_norm: float
    active_norm: float
    complementary_slackness_err: float


def compute_subgradient(
    problem: MILPProblemInput,
    sub_results: list[SubproblemResult],
    multipliers: Multipliers,
    *,
    lead_times: tuple[int, ...] | None = None,
) -> SubgradientInfo:
    """Compute exact subgradient g(x) = Ax - b for the three relaxed coupling constraint families."""
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    l_vec = lead_times if lead_times is not None else tuple(int(p.lead_time) for p in problem.products)

    g_bud = [0.0] * h
    g_end = [0.0] * h
    g_peak = [0.0] * h

    max_bud = 0.0
    max_end = 0.0
    max_peak = 0.0
    cs_err = 0.0

    for tau in range(h):
        b_tau = problem.purchasing_budget[tau]
        if isfinite(b_tau):
            spend = fsum(
                problem.products[i].purchase_cost * sub_results[i].order_quantities[tau]
                for i in range(n_skus)
            )
            val = spend - b_tau
            g_bud[tau] = val
            max_bud = max(max_bud, max(0.0, val))
            cs_err = max(cs_err, abs(multipliers.budget[tau] * val))

        c_tau = problem.warehouse_capacity[tau]
        if isfinite(c_tau):
            end_vol = fsum(
                problem.products[i].unit_volume * sub_results[i].on_hand[tau]
                for i in range(n_skus)
            )
            v_end = end_vol - c_tau
            g_end[tau] = v_end
            max_end = max(max_end, max(0.0, v_end))
            cs_err = max(cs_err, abs(multipliers.cap_end[tau] * v_end))

            if problem.enforce_arrival_capacity and tau >= 1:
                peak_vol = 0.0
                for i in range(n_skus):
                    li = l_vec[i]
                    arr = float(problem.scheduled_pipeline_arrivals[i][tau])
                    if tau - li >= 0:
                        arr += sub_results[i].order_quantities[tau - li]
                    peak_vol += problem.products[i].unit_volume * (
                        sub_results[i].on_hand[tau - 1] + arr
                    )
                v_peak = peak_vol - c_tau
                g_peak[tau] = v_peak
                max_peak = max(max_peak, max(0.0, v_peak))
                cs_err = max(cs_err, abs(multipliers.cap_peak[tau] * v_peak))

    raw_sq = 0.0
    act_sq = 0.0
    for g_vec, l_vec_m in (
        (g_bud, multipliers.budget),
        (g_end, multipliers.cap_end),
        (g_peak, multipliers.cap_peak),
    ):
        for g_v, lam_v in zip(g_vec, l_vec_m, strict=True):
            raw_sq += g_v * g_v
            if not (lam_v <= 1e-12 and g_v < 0.0):
                act_sq += g_v * g_v

    return SubgradientInfo(
        g_budget=tuple(g_bud),
        g_cap_end=tuple(g_end),
        g_cap_peak=tuple(g_peak),
        max_budget_violation=max_bud,
        max_cap_end_violation=max_end,
        max_cap_peak_violation=max_peak,
        max_coupling_violation=max(max_bud, max_end, max_peak),
        raw_norm=sqrt(raw_sq),
        active_norm=sqrt(act_sq),
        complementary_slackness_err=cs_err,
    )


def polyak_multiplier_update(
    problem: MILPProblemInput,
    multipliers: Multipliers,
    subgrad: SubgradientInfo,
    dual_lb: float,
    best_primal_ub: float,
    beta: float,
    cfg: LagrangianConfig,
    prev_direction: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]] | None = None,
) -> tuple[Multipliers, float, tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]]:
    """Compute Polyak step size with optional CFM deflection and project onto dual domain."""
    h = problem.horizon

    def _active_vec(g_vec: tuple[float, ...], lam_vec: tuple[float, ...]) -> list[float]:
        return [0.0 if (lam <= 1e-12 and gv < 0.0) else gv for gv, lam in zip(g_vec, lam_vec, strict=True)]

    d_bud = _active_vec(subgrad.g_budget, multipliers.budget)
    d_end = _active_vec(subgrad.g_cap_end, multipliers.cap_end)
    d_peak = _active_vec(subgrad.g_cap_peak, multipliers.cap_peak)

    # Optional Camerini-Fratta-Maffioli (CFM) deflection to damp zig-zagging
    if prev_direction is not None and cfg.deflection_weight > 0.0:
        pb, pe, pp = prev_direction
        dot = (
            fsum(a * b for a, b in zip(d_bud, pb, strict=True))
            + fsum(a * b for a, b in zip(d_end, pe, strict=True))
            + fsum(a * b for a, b in zip(d_peak, pp, strict=True))
        )
        if dot < 0.0:
            w = cfg.deflection_weight
            d_bud = [a + w * b for a, b in zip(d_bud, pb, strict=True)]
            d_end = [a + w * b for a, b in zip(d_end, pe, strict=True)]
            d_peak = [a + w * b for a, b in zip(d_peak, pp, strict=True)]

    if cfg.use_active_subgradient_norm:
        denom_sq = (
            fsum(v * v for v in d_bud)
            + fsum(v * v for v in d_end)
            + fsum(v * v for v in d_peak)
        )
    else:
        denom_sq = subgrad.raw_norm * subgrad.raw_norm

    gap_num = max(0.0, best_primal_ub - dual_lb)
    step = (beta * gap_num / (denom_sq + cfg.polyak_eps)) if denom_sq > 1e-14 else 0.0

    cap_pen = float(problem.capacity_slack_penalty)
    new_bud = [0.0] * h
    new_end = [0.0] * h
    new_peak = [0.0] * h

    for tau in range(h):
        if isfinite(problem.purchasing_budget[tau]):
            new_bud[tau] = max(0.0, multipliers.budget[tau] + step * d_bud[tau])
        if isfinite(problem.warehouse_capacity[tau]):
            le = max(0.0, multipliers.cap_end[tau] + step * d_end[tau])
            lp = (
                max(0.0, multipliers.cap_peak[tau] + step * d_peak[tau])
                if (problem.enforce_arrival_capacity and tau >= 1)
                else 0.0
            )
            # Enforce lambda_end + lambda_peak <= M_cap so dual remains valid wrt emergency cap_slack
            if le + lp > cap_pen:
                scale = cap_pen / (le + lp)
                le *= scale
                lp *= scale
            new_end[tau] = le
            new_peak[tau] = lp

    new_mult = Multipliers(
        budget=tuple(new_bud),
        cap_end=tuple(new_end),
        cap_peak=tuple(new_peak),
    )
    direction = (tuple(d_bud), tuple(d_end), tuple(d_peak))
    return new_mult, step, direction
