"""Independent cost reconciliation, inventory conservation, ZIO, and tolerance checks."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum

from src.simulation.offline_contracts import SimplifiedLotSizing
from .wagner_whitin import (
    WagnerWhitinProblem,
    WagnerWhitinSolution,
    net_initial_inventory,
)

# Pre-registered tolerance from phase2/future_solver_validation_protocol.md
ORACLE_ABS_TOL = 1e-8
ORACLE_REL_TOL = 1e-10
RECOMPUTE_TOL = 1e-10
BALANCE_TOL = 1e-10
ZIO_TOL = 1e-10


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Comprehensive independent audit of a Wagner-Whitin solution."""

    passed: bool
    max_balance_error: float
    min_inventory: float
    terminal_inventory: float
    terminal_ok: bool
    max_zio_product: float
    zio_ok: bool
    zero_demand_order_count: int
    cost_recompute_error: float
    dp_table_error: float
    recompute_purchase_cost: float
    recompute_fixed_cost: float
    recompute_holding_cost: float
    recompute_total_cost: float
    failure_reasons: tuple[str, ...]


def compare_objectives(
    j_dp: float,
    j_ref: float,
    *,
    abs_tol: float = ORACLE_ABS_TOL,
    rel_tol: float = ORACLE_REL_TOL,
) -> tuple[bool, float, float, float]:
    """Compare two objective values under the pre-registered Phase 2 protocol tolerance.

    Protocol condition:
        |J_1 - J_2| <= 1e-8 + 1e-10 * max(|J_1|, |J_2|)
    Relative gap denominator:
        max(1.0, |J_1|, |J_2|)

    Returns:
        (within_tolerance, abs_diff, rel_diff, allowed_tol)
    """
    abs_diff = abs(j_dp - j_ref)
    max_mag = max(abs(j_dp), abs(j_ref))
    allowed = abs_tol + rel_tol * max_mag
    rel_diff = abs_diff / max(1.0, max_mag)
    return (abs_diff <= allowed), abs_diff, rel_diff, allowed


def recompute_plan_costs(
    problem: SimplifiedLotSizing | WagnerWhitinProblem,
    order_plan: tuple[float, ...],
) -> tuple[float, float, float, float, tuple[float, ...]]:
    """Independently recompute trajectory and costs from raw problem inputs and order_plan."""
    prob = (
        WagnerWhitinProblem.from_simplified(problem)
        if isinstance(problem, SimplifiedLotSizing)
        else problem
    )
    if len(order_plan) != prob.horizon:
        raise ValueError(f"order_plan length {len(order_plan)} != horizon {prob.horizon}")

    inv: list[float] = []
    cur = prob.initial_inventory
    for q_t, d_t in zip(order_plan, prob.demand):
        cur = cur + q_t - d_t
        inv.append(cur)

    purchase = (
        fsum(c_t * q_t for c_t, q_t in zip(prob.purchase_costs, order_plan))
        if prob.include_purchase
        else 0.0
    )
    fixed = fsum(k_t for k_t, q_t in zip(prob.fixed_order_costs, order_plan) if q_t > 0.0)
    holding = fsum(h_t * i_t for h_t, i_t in zip(prob.holding_costs, inv))
    total = fsum((purchase, fixed, holding))
    return total, purchase, fixed, holding, tuple(inv)


def validate_solution(
    problem: SimplifiedLotSizing | WagnerWhitinProblem,
    solution: WagnerWhitinSolution,
    *,
    cost_tol: float = RECOMPUTE_TOL,
    balance_tol: float = BALANCE_TOL,
    zio_tol: float = ZIO_TOL,
) -> ValidationReport:
    """Independently verify feasibility, conservation, terminal stock, ZIO, and costs."""
    prob = (
        WagnerWhitinProblem.from_simplified(problem)
        if isinstance(problem, SimplifiedLotSizing)
        else problem
    )
    t_len = prob.horizon
    failures: list[str] = []

    if len(solution.order_plan) != t_len or len(solution.inventory_trajectory) != t_len:
        failures.append("length mismatch between solution vectors and problem horizon")

    if any(q_t < -balance_tol for q_t in solution.order_plan):
        failures.append("negative order quantity")

    # 1. Inventory conservation I_t = I_{t-1} + q_t - d_t >= 0
    recomp_total, recomp_purch, recomp_fixed, recomp_hold, recomp_inv = recompute_plan_costs(
        prob, solution.order_plan
    )
    balance_errors = [
        abs(sol_i - rec_i) for sol_i, rec_i in zip(solution.inventory_trajectory, recomp_inv)
    ]
    max_balance_err = max(balance_errors) if balance_errors else 0.0
    min_inv = min(recomp_inv) if recomp_inv else 0.0
    if max_balance_err > balance_tol:
        failures.append(f"inventory balance error {max_balance_err:.3e} > {balance_tol:.1e}")
    if min_inv < -balance_tol:
        failures.append(f"negative inventory detected: min I_t = {min_inv:.3e}")

    # 2. Terminal inventory consistent with contract
    expected_terminal = max(0.0, prob.initial_inventory - fsum(prob.demand))
    terminal_inv = recomp_inv[-1] if recomp_inv else prob.initial_inventory
    if prob.terminal_inventory_zero:
        terminal_ok = abs(terminal_inv) <= balance_tol
    else:
        terminal_ok = abs(terminal_inv - expected_terminal) <= balance_tol
    if not terminal_ok:
        failures.append(
            f"terminal inventory {terminal_inv:.6f} inconsistent with contract (expected {expected_terminal:.6f})"
        )

    # 3. ZIO property after netting initial inventory: net_I_{t-1} * q_t = 0
    net_d, _, _ = net_initial_inventory(prob.demand, prob.holding_costs, prob.initial_inventory)
    net_inv_prev = 0.0
    zio_products: list[float] = []
    for q_t, d_net_t in zip(solution.order_plan, net_d):
        zio_products.append(abs(net_inv_prev * q_t))
        net_inv_prev = net_inv_prev + q_t - d_net_t
        if abs(net_inv_prev) <= 1e-13:
            net_inv_prev = 0.0
    max_zio = max(zio_products) if zio_products else 0.0
    zio_ok = max_zio <= zio_tol
    if not zio_ok:
        failures.append(f"ZIO violated after I_0 netting: max |net_I_{{t-1}} * q_t| = {max_zio:.3e}")

    # 4. Zero-demand period needless order check (under stationary non-speculative costs)
    zero_demand_orders = sum(
        1 for q_t, d_net_t in zip(solution.order_plan, net_d) if d_net_t == 0.0 and q_t > 0.0
    )
    if (
        solution.is_non_speculative
        and prob.is_stationary_fixed
        and zero_demand_orders > 0
    ):
        failures.append(
            f"needless order placed in {zero_demand_orders} zero net-demand period(s)"
        )

    # 5. Independent cost recomputation consistency
    err_total = abs(solution.total_cost - recomp_total)
    err_purch = abs(solution.purchase_cost - recomp_purch)
    err_fixed = abs(solution.fixed_order_cost - recomp_fixed)
    err_hold = abs(solution.holding_cost - recomp_hold)
    err_sum = abs(
        solution.total_cost
        - fsum((solution.purchase_cost, solution.fixed_order_cost, solution.holding_cost))
    )
    cost_recompute_err = max(err_total, err_purch, err_fixed, err_hold, err_sum)
    dp_table_err = abs(solution.dp_values[-1] - recomp_total)
    scale = max(1.0, abs(recomp_total))
    if cost_recompute_err > cost_tol * scale:
        failures.append(f"cost recomputation mismatch: {cost_recompute_err:.3e}")
    if dp_table_err > cost_tol * scale:
        failures.append(f"DP final value mismatch: {dp_table_err:.3e}")

    # 6. Regeneration points consistency
    expected_regen = tuple(t + 1 for t, q_t in enumerate(solution.order_plan) if q_t > 0.0)
    if solution.regeneration_points != expected_regen:
        failures.append("regeneration_points mismatch with positive order periods")

    return ValidationReport(
        passed=(len(failures) == 0),
        max_balance_error=max_balance_err,
        min_inventory=min_inv,
        terminal_inventory=terminal_inv,
        terminal_ok=terminal_ok,
        max_zio_product=max_zio,
        zio_ok=zio_ok,
        zero_demand_order_count=zero_demand_orders,
        cost_recompute_error=cost_recompute_err,
        dp_table_error=dp_table_err,
        recompute_purchase_cost=recomp_purch,
        recompute_fixed_cost=recomp_fixed,
        recompute_holding_cost=recomp_hold,
        recompute_total_cost=recomp_total,
        failure_reasons=tuple(failures),
    )
