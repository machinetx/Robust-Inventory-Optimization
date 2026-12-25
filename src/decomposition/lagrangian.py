"""Main Lagrangian Relaxation + SKU-Level Decomposition Coordinator (Phase 6 Serial Engine)."""

from __future__ import annotations

from math import fsum
from time import perf_counter

from src.optimization.contracts import MILPProblemInput
from .contracts import (
    IterationRecord,
    LagrangianConfig,
    LagrangianDiagnostics,
    LagrangianSolution,
    Multipliers,
    PrimalRecoveryResult,
)
from .recovery import precompute_beta_table, recover_feasible_solution
from .subgradient import compute_subgradient, polyak_multiplier_update
from .subproblem import SKUSubproblemPool


def _extract_first_period_orders(
    problem: MILPProblemInput,
    q_mat: tuple[tuple[float, ...], ...],
) -> tuple[dict[str, int | float], float, float]:
    plan: dict[str, int | float] = {}
    spend = 0.0
    fixed = 0.0
    for i, sku in enumerate(problem.sku_ids):
        p = problem.products[i]
        raw = q_mat[i][0]
        if raw <= 1e-7:
            continue
        val: int | float = (
            int(round(raw)) if (problem.enforce_integrality and not p.is_divisible) else float(raw)
        )
        if val > 0:
            plan[sku] = val
            spend += p.purchase_cost * val
            fixed += p.fixed_order_cost
    return plan, spend, fixed


def solve_lagrangian_decomposition(
    problem: MILPProblemInput,
    gamma: float = 0.0,
    cfg: LagrangianConfig = LagrangianConfig(),
    *,
    initial_multipliers: Multipliers | None = None,
    lead_times_override: tuple[int, ...] | None = None,
) -> LagrangianSolution:
    """Solve B4 (gamma=0) or B5 (gamma>0) via SKU-level Lagrangian Decomposition.

    Lifecycle:
    1. Build |I| persistent single-SKU MILP models ONCE inside `SKUSubproblemPool`.
    2. Iterate Polyak subgradient ascent updating ONLY linear `.Obj` coefficients.
    3. Periodically apply pure-heuristic anti-crowding-out Primal Feasibility Recovery.
    4. Return rigorous Dual Lower Bound, strictly feasible Primal Upper Bound, shadow prices,
       full iteration history, and detailed timing breakdown.
    """
    t_wall0 = perf_counter()
    h = problem.horizon
    n_skus = len(problem.sku_ids)
    l_vec = (
        lead_times_override
        if lead_times_override is not None
        else tuple(int(p.lead_time) for p in problem.products)
    )
    beta_table = precompute_beta_table(problem, gamma, l_vec)

    multipliers = (
        initial_multipliers if initial_multipliers is not None else Multipliers.zeros(h)
    )
    best_multipliers = multipliers
    best_dual_lb = float("-inf")
    best_primal: PrimalRecoveryResult | None = None

    beta = cfg.initial_beta
    no_improve = 0
    prev_dir = None

    total_coeff_update_s = 0.0
    total_solve_s = 0.0
    total_recovery_s = 0.0
    records: list[IterationRecord] = []
    stop_reason = "max_iterations"

    with SKUSubproblemPool(
        problem,
        gamma,
        cfg.subproblem_solver,
        lead_times_override=lead_times_override,
    ) as pool:
        model_build_s = pool.total_build_seconds

        for k in range(1, cfg.max_iterations + 1):
            dual_lb, _dual_val, sub_res, upd_t, solve_t = pool.solve_all(multipliers)
            total_coeff_update_s += upd_t
            total_solve_s += solve_t

            subgrad = compute_subgradient(problem, sub_res, multipliers, lead_times=l_vec)

            if dual_lb > best_dual_lb + 1e-8:
                best_dual_lb = dual_lb
                best_multipliers = multipliers
                no_improve = 0
            else:
                no_improve += 1

            # Trigger pure-heuristic primal feasibility recovery
            run_rec = (k == 1) or (k % cfg.recovery_interval == 0) or (
                subgrad.max_coupling_violation <= 1e-7
            )
            rec_ub: float | None = None
            rec_t = 0.0
            if run_rec:
                cand_q = [list(r.order_quantities) for r in sub_res]
                primal_k = recover_feasible_solution(
                    problem,
                    cand_q,
                    beta_table,
                    gamma,
                    multipliers,
                    lead_times=l_vec,
                    enable_polish=cfg.enable_local_polish,
                )
                rec_t = primal_k.recovery_time_seconds
                total_recovery_s += rec_t
                rec_ub = primal_k.objective_value
                if primal_k.is_feasible and (
                    best_primal is None or primal_k.objective_value < best_primal.objective_value
                ):
                    best_primal = primal_k

            assert best_primal is not None
            best_ub = best_primal.objective_value
            rel_gap = max(0.0, best_ub - best_dual_lb) / max(1.0, abs(best_ub))

            # Check exact optimality / complementary slackness / target gap
            if (
                subgrad.max_coupling_violation <= 1e-7
                and subgrad.complementary_slackness_err <= 1e-5
            ):
                records.append(
                    IterationRecord(
                        iteration=k,
                        dual_lb=dual_lb,
                        best_dual_lb=best_dual_lb,
                        primal_ub=rec_ub,
                        best_primal_ub=best_ub,
                        optimality_gap=rel_gap,
                        max_budget_violation=subgrad.max_budget_violation,
                        max_cap_end_violation=subgrad.max_cap_end_violation,
                        max_cap_peak_violation=subgrad.max_cap_peak_violation,
                        max_coupling_violation=subgrad.max_coupling_violation,
                        subgradient_norm=subgrad.raw_norm,
                        active_subgradient_norm=subgrad.active_norm,
                        beta=beta,
                        step_size=0.0,
                        lambda_budget=multipliers.budget,
                        lambda_cap_end=multipliers.cap_end,
                        lambda_cap_peak=multipliers.cap_peak,
                        iter_solve_seconds=solve_t + upd_t,
                        iter_recovery_seconds=rec_t,
                    )
                )
                stop_reason = "exact_complementary_slackness"
                break

            if rel_gap <= cfg.target_gap:
                records.append(
                    IterationRecord(
                        iteration=k,
                        dual_lb=dual_lb,
                        best_dual_lb=best_dual_lb,
                        primal_ub=rec_ub,
                        best_primal_ub=best_ub,
                        optimality_gap=rel_gap,
                        max_budget_violation=subgrad.max_budget_violation,
                        max_cap_end_violation=subgrad.max_cap_end_violation,
                        max_cap_peak_violation=subgrad.max_cap_peak_violation,
                        max_coupling_violation=subgrad.max_coupling_violation,
                        subgradient_norm=subgrad.raw_norm,
                        active_subgradient_norm=subgrad.active_norm,
                        beta=beta,
                        step_size=0.0,
                        lambda_budget=multipliers.budget,
                        lambda_cap_end=multipliers.cap_end,
                        lambda_cap_peak=multipliers.cap_peak,
                        iter_solve_seconds=solve_t + upd_t,
                        iter_recovery_seconds=rec_t,
                    )
                )
                stop_reason = "target_gap_reached"
                break

            # Adaptive beta halving on stagnation
            if no_improve >= cfg.no_improve_limit:
                beta = max(cfg.min_beta, beta * cfg.beta_decay)
                no_improve = 0

            next_mult, step_sz, prev_dir = polyak_multiplier_update(
                problem,
                multipliers,
                subgrad,
                dual_lb,
                best_ub,
                beta,
                cfg,
                prev_dir,
            )

            records.append(
                IterationRecord(
                    iteration=k,
                    dual_lb=dual_lb,
                    best_dual_lb=best_dual_lb,
                    primal_ub=rec_ub,
                    best_primal_ub=best_ub,
                    optimality_gap=rel_gap,
                    max_budget_violation=subgrad.max_budget_violation,
                    max_cap_end_violation=subgrad.max_cap_end_violation,
                    max_cap_peak_violation=subgrad.max_cap_peak_violation,
                    max_coupling_violation=subgrad.max_coupling_violation,
                    subgradient_norm=subgrad.raw_norm,
                    active_subgradient_norm=subgrad.active_norm,
                    beta=beta,
                    step_size=step_sz,
                    lambda_budget=multipliers.budget,
                    lambda_cap_end=multipliers.cap_end,
                    lambda_cap_peak=multipliers.cap_peak,
                    iter_solve_seconds=solve_t + upd_t,
                    iter_recovery_seconds=rec_t,
                )
            )

            multipliers = next_mult
            if step_sz <= cfg.min_step_size and k >= 5:
                stop_reason = "step_size_below_threshold"
                break

        reused_ok = all(s.solve_count == len(records) for s in pool.solvers)

    assert best_primal is not None
    total_wall_s = perf_counter() - t_wall0
    first_orders, first_spend, first_fixed = _extract_first_period_orders(
        problem, best_primal.order_quantities
    )
    abs_gap = max(0.0, best_primal.objective_value - best_dual_lb)
    rel_gap_final = abs_gap / max(1.0, abs(best_primal.objective_value))

    diag = LagrangianDiagnostics(
        model_type="Lagrangian_B5" if gamma > 1e-12 else "Lagrangian_B4",
        gamma=float(gamma),
        n_skus=n_skus,
        horizon=h,
        iterations=len(records),
        stop_reason=stop_reason,
        best_dual_lb=best_dual_lb,
        best_primal_ub=best_primal.objective_value,
        absolute_gap=abs_gap,
        relative_gap=rel_gap_final,
        max_lambda_budget=max(best_multipliers.budget),
        max_lambda_cap_end=max(best_multipliers.cap_end),
        max_lambda_cap_peak=max(best_multipliers.cap_peak),
        model_build_seconds=model_build_s,
        coeff_update_seconds=total_coeff_update_s,
        subproblem_solve_seconds=total_solve_s,
        recovery_seconds=total_recovery_s,
        total_wall_seconds=total_wall_s,
        reused_subproblem_models=reused_ok,
    )

    _ = fsum  # keep import clean
    return LagrangianSolution(
        sku_ids=problem.sku_ids,
        horizon=h,
        fulfillment_mode=problem.fulfillment_mode,
        gamma=float(gamma),
        diagnostics=diag,
        best_multipliers=best_multipliers,
        final_multipliers=multipliers,
        primal=best_primal,
        first_period_orders=first_orders,
        first_period_spending=first_spend,
        first_period_fixed_cost=first_fixed,
        history=tuple(records),
    )
