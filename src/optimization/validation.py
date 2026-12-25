"""Independent mathematical validation helpers for Phase 4 B4 & B5 MILP models."""

from __future__ import annotations

from math import fsum

from src.decision_context import DecisionContext
from src.dp import compare_objectives, solve_wagner_whitin, validate_solution
from src.simulation.offline_contracts import SimplifiedLotSizing
from src.simulation.state import EPS
from .contracts import MILPProblemInput, SolverConfig
from .deterministic_milp import solve_deterministic_milp, solve_simplified_lot_sizing_milp
from .robust_milp import solve_robust_milp, solve_robust_milp_vertex_enumeration


def verify_order_legality(
    ctx: DecisionContext,
    plan: dict[str, int | float],
) -> tuple[bool, tuple[str, ...]]:
    """Independently check Phase 2 Engine.submit_orders legality rules (integer, MOQ, pack, budget)."""
    reasons: list[str] = []
    sku_set = set(ctx.sku_ids)
    for k in plan:
        if k not in sku_set:
            reasons.append(f"unknown SKU {k}")

    prod_map = {p.sku_id: p for p in ctx.product_parameters}
    spend = 0.0
    for sku, q_val in plan.items():
        if sku not in prod_map:
            continue
        p = prod_map[sku]
        try:
            clean_q = p.quantity(q_val, True)
        except ValueError as exc:
            reasons.append(f"{sku}: {exc}")
            continue
        spend += p.purchase_cost * clean_q

    budget = float(ctx.resource_constraints.purchasing_budget)
    if spend > budget + EPS:
        reasons.append(f"variable procurement spend {spend:.6f} > budget {budget:.6f}")

    return (len(reasons) == 0), tuple(reasons)


def verify_ww_oracle_match(
    spec: SimplifiedLotSizing,
    solver_cfg: SolverConfig | None = None,
) -> dict:
    """Cross-check degraded B4 MILP against Phase 3C Wagner-Whitin DP Oracle."""
    sol_dp = solve_wagner_whitin(spec, record_table=False)
    rep_dp = validate_solution(spec, sol_dp)
    sol_milp = solve_simplified_lot_sizing_milp(spec, solver_cfg=solver_cfg)

    within, abs_diff, rel_diff, allowed = compare_objectives(
        sol_dp.total_cost, sol_milp.diagnostics.objective_value
    )

    # Independent MILP primal feasibility & terminal inventory verification
    q_milp = sol_milp.order_quantities[0]
    inv = 0.0
    min_inv = 0.0
    for q_t, d_t in zip(q_milp, spec.demand):
        inv = inv + q_t - d_t
        min_inv = min(min_inv, inv)
    terminal_inv = inv
    primal_feasible = (min_inv >= -1e-7) and (abs(terminal_inv) <= 1e-7)
    proven_optimal = sol_milp.diagnostics.status_name == "OPTIMAL"

    # Independent cost recomputation for MILP solution
    recomp_fixed = fsum(spec.fixed_order_cost for q_t in q_milp if q_t > 1e-7)
    inv_sim = 0.0
    recomp_hold = 0.0
    for q_t, d_t in zip(q_milp, spec.demand):
        inv_sim += q_t - d_t
        recomp_hold += spec.holding_cost * max(0.0, inv_sim)
    recomp_purch = spec.purchase_cost * fsum(q_milp) if spec.include_purchase else 0.0
    recomp_total = fsum((recomp_fixed, recomp_hold, recomp_purch))
    recomp_err = abs(recomp_total - sol_milp.diagnostics.objective_value)

    passed = rep_dp.passed and within and primal_feasible and proven_optimal and (recomp_err <= 1e-7)
    return dict(
        horizon=len(spec.demand),
        include_purchase=spec.include_purchase,
        j_dp=sol_dp.total_cost,
        j_milp=sol_milp.diagnostics.objective_value,
        milp_bound=sol_milp.diagnostics.objective_bound,
        milp_gap=sol_milp.diagnostics.mip_gap,
        milp_status=sol_milp.diagnostics.status_name,
        milp_runtime_s=sol_milp.diagnostics.runtime_seconds,
        abs_diff=abs_diff,
        rel_diff=rel_diff,
        allowed_tol=allowed,
        primal_feasible=primal_feasible,
        terminal_inventory=terminal_inv,
        recompute_err=recomp_err,
        dp_orders=sol_dp.order_plan,
        milp_orders=q_milp,
        passed=passed,
    )


def verify_robust_duality_against_vertices(
    problem: MILPProblemInput,
    gamma: float,
    solver_cfg: SolverConfig | None = None,
) -> dict:
    """Verify B5 LP Strong Duality Robust Counterpart against direct primal vertex enumeration."""
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
    )
    sol_dual = solve_robust_milp(problem, gamma, cfg)
    sol_vtx, n_vtx_constrs = solve_robust_milp_vertex_enumeration(problem, gamma, cfg)
    within, abs_diff, rel_diff, allowed = compare_objectives(
        sol_dual.diagnostics.objective_value,
        sol_vtx.diagnostics.objective_value,
    )
    passed = (
        within
        and sol_dual.diagnostics.status_name == "OPTIMAL"
        and sol_vtx.diagnostics.status_name == "OPTIMAL"
    )
    return dict(
        gamma=float(gamma),
        fulfillment_mode=problem.fulfillment_mode,
        j_dual=sol_dual.diagnostics.objective_value,
        j_vertex=sol_vtx.diagnostics.objective_value,
        abs_diff=abs_diff,
        rel_diff=rel_diff,
        allowed_tol=allowed,
        vertex_constraints=n_vtx_constrs,
        dual_status=sol_dual.diagnostics.status_name,
        vertex_status=sol_vtx.diagnostics.status_name,
        dual_runtime_s=sol_dual.diagnostics.runtime_seconds,
        vertex_runtime_s=sol_vtx.diagnostics.runtime_seconds,
        passed=passed,
    )


def verify_gamma_monotonicity(
    problem: MILPProblemInput,
    gammas: tuple[float, ...],
    solver_cfg: SolverConfig | None = None,
) -> list[dict]:
    """Verify B5(0) == B4 and J_B5(gamma_1) <= J_B5(gamma_2) for increasing gamma."""
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
    )
    sol_b4 = solve_deterministic_milp(problem, cfg)
    results = []
    prev_obj = -float("inf")
    for g in gammas:
        sol_b5 = solve_robust_milp(problem, g, cfg)
        obj = sol_b5.diagnostics.objective_value
        monotone_ok = obj >= prev_obj - 1e-7 * max(1.0, abs(obj), abs(prev_obj))
        b4_diff = abs(obj - sol_b4.diagnostics.objective_value) if g == 0.0 else float("nan")
        b4_ok = (b4_diff <= 1e-8 + 1e-10 * max(abs(obj), abs(sol_b4.diagnostics.objective_value))) if g == 0.0 else True
        results.append(
            dict(
                gamma=float(g),
                fulfillment_mode=problem.fulfillment_mode,
                j_b4=sol_b4.diagnostics.objective_value,
                j_b5=obj,
                b4_abs_diff=b4_diff,
                delta_from_prev=0.0 if prev_obj == -float("inf") else obj - prev_obj,
                monotone_ok=monotone_ok,
                b4_equiv_ok=b4_ok,
                status=sol_b5.diagnostics.status_name,
                runtime_s=sol_b5.diagnostics.runtime_seconds,
                passed=(monotone_ok and b4_ok and sol_b5.diagnostics.status_name == "OPTIMAL"),
            )
        )
        prev_obj = obj
    return results
