"""Independent small-scale enumeration oracles for validating Wagner-Whitin DP.

No MILP solver (e.g., Gurobi) is used anywhere in this module.
Two independent methods are provided:
  1. `enumerate_regeneration_plans`: Enumerates all valid order-trigger subsets
     (up to 2^T binary patterns) and directly simulates original inventory and cost.
  2. `enumerate_integer_actions`: Enumerates the FULL feasible integer action space
     q in Z_{>=0}^T without assuming the Zero-Inventory Ordering (ZIO) property,
     thereby independently verifying ZIO optimality itself on small discrete instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum

from src.simulation.offline_contracts import SimplifiedLotSizing
from .wagner_whitin import WagnerWhitinProblem, net_initial_inventory


@dataclass(frozen=True, slots=True)
class EnumerationResult:
    """Result from an independent enumeration oracle."""

    method: str
    horizon: int
    total_cost: float
    purchase_cost: float
    fixed_order_cost: float
    holding_cost: float
    order_plan: tuple[float, ...]
    inventory_trajectory: tuple[float, ...]
    regeneration_points: tuple[int, ...]
    plans_evaluated: int
    optimal_plan_count: int


def _to_problem(problem: SimplifiedLotSizing | WagnerWhitinProblem) -> WagnerWhitinProblem:
    if isinstance(problem, SimplifiedLotSizing):
        return WagnerWhitinProblem.from_simplified(problem)
    if isinstance(problem, WagnerWhitinProblem):
        return problem
    raise TypeError(f"Expected SimplifiedLotSizing or WagnerWhitinProblem, got {type(problem).__name__}")


def _simulate_cost(
    prob: WagnerWhitinProblem, orders: tuple[float, ...]
) -> tuple[float, float, float, float, tuple[float, ...]]:
    """Independently simulate original inventory trajectory and total cost from raw inputs."""
    inv: list[float] = []
    cur = prob.initial_inventory
    for q_t, d_t in zip(orders, prob.demand):
        cur = cur + q_t - d_t
        if cur < -1e-12:
            raise ValueError("Infeasible negative inventory encountered during enumeration")
        if abs(cur) <= 1e-13:
            cur = 0.0
        inv.append(cur)
    purchase = (
        fsum(c_t * q_t for c_t, q_t in zip(prob.purchase_costs, orders))
        if prob.include_purchase
        else 0.0
    )
    fixed = fsum(k_t for k_t, q_t in zip(prob.fixed_order_costs, orders) if q_t > 0.0)
    holding = fsum(h_t * i_t for h_t, i_t in zip(prob.holding_costs, inv))
    total = fsum((purchase, fixed, holding))
    return total, purchase, fixed, holding, tuple(inv)


def enumerate_regeneration_plans(
    problem: SimplifiedLotSizing | WagnerWhitinProblem,
    *,
    max_horizon: int = 14,
) -> EnumerationResult:
    """Enumerate all valid regeneration-point order plans (up to 2^T combinations).

    For a subset S of ordering periods, each order at j in S covers all net demand
    from j up to the period immediately preceding the next order period in S.
    Costs are evaluated independently via raw forward simulation of (I_0, d_t, q_t).
    """
    prob = _to_problem(problem)
    t_len = prob.horizon
    if t_len > max_horizon:
        raise ValueError(f"Horizon {t_len} exceeds enumeration limit max_horizon={max_horizon}")

    net_d, _, _ = net_initial_inventory(prob.demand, prob.holding_costs, prob.initial_inventory)
    pos_indices = [t for t, d_t in enumerate(net_d) if d_t > 0.0]

    # All-zero net demand: unique optimal plan is q = (0, ..., 0).
    if not pos_indices:
        zero_q = (0.0,) * t_len
        total, purchase, fixed, holding, inv = _simulate_cost(prob, zero_q)
        return EnumerationResult(
            method="regeneration_enumeration",
            horizon=t_len,
            total_cost=total,
            purchase_cost=purchase,
            fixed_order_cost=fixed,
            holding_cost=holding,
            order_plan=zero_q,
            inventory_trajectory=inv,
            regeneration_points=(),
            plans_evaluated=1,
            optimal_plan_count=1,
        )

    first_pos = pos_indices[0]
    best_total = float("inf")
    best_tuple: tuple[float, float, float, tuple[float, ...], tuple[float, ...]] | None = None
    best_count = 0
    evaluated = 0
    seen_plans: set[tuple[float, ...]] = set()

    # Enumerate all subsets S of {0, ..., T-1} that contain at least one element <= first_pos.
    # For stationary non-speculative costs this covers all 2^(T - first_pos - 1) standard
    # regeneration plans plus any earlier pre-buy triggers <= first_pos.
    for mask in range(1, 1 << t_len):
        # Quick feasibility check: lowest set bit must be <= first_pos
        lowest_bit = (mask & -mask).bit_length() - 1
        if lowest_bit > first_pos:
            continue

        triggers = [idx for idx in range(t_len) if (mask >> idx) & 1]
        orders_list = [0.0] * t_len
        for idx_pos, start in enumerate(triggers):
            end = triggers[idx_pos + 1] if idx_pos + 1 < len(triggers) else t_len
            qty = fsum(net_d[start:end])
            if qty > 0.0:
                orders_list[start] = qty
        orders = tuple(orders_list)
        if orders in seen_plans:
            continue
        seen_plans.add(orders)
        evaluated += 1

        total, purchase, fixed, holding, inv = _simulate_cost(prob, orders)
        tol = 1e-12 * max(1.0, abs(total), abs(best_total) if best_total < float("inf") else 0.0)
        if total < best_total - tol:
            best_total = total
            best_tuple = (purchase, fixed, holding, orders, inv)
            best_count = 1
        elif abs(total - best_total) <= tol:
            best_count += 1
            if total < best_total:
                best_total = total
                best_tuple = (purchase, fixed, holding, orders, inv)

    assert best_tuple is not None
    purchase, fixed, holding, orders, inv = best_tuple
    regen = tuple(t + 1 for t, q_t in enumerate(orders) if q_t > 0.0)
    return EnumerationResult(
        method="regeneration_enumeration",
        horizon=t_len,
        total_cost=best_total,
        purchase_cost=purchase,
        fixed_order_cost=fixed,
        holding_cost=holding,
        order_plan=orders,
        inventory_trajectory=inv,
        regeneration_points=regen,
        plans_evaluated=evaluated,
        optimal_plan_count=best_count,
    )


def enumerate_integer_actions(
    problem: SimplifiedLotSizing | WagnerWhitinProblem,
    *,
    max_states: int = 250_000,
) -> EnumerationResult:
    """Exhaustively enumerate ALL feasible integer action vectors q in Z_{>=0}^T.

    Does NOT assume Zero-Inventory Ordering (ZIO). Requires integer demands and integer
    initial inventory. Used on small discrete instances to independently verify that
    ZIO achieves the true global minimum over the entire feasible action space.
    """
    prob = _to_problem(problem)
    t_len = prob.horizon
    if prob.initial_inventory != int(prob.initial_inventory):
        raise ValueError("enumerate_integer_actions requires integer initial_inventory")
    if any(d_t != int(d_t) for d_t in prob.demand):
        raise ValueError("enumerate_integer_actions requires integer demands")

    net_d_float, _, _ = net_initial_inventory(prob.demand, prob.holding_costs, prob.initial_inventory)
    net_d = tuple(int(round(x)) for x in net_d_float)
    total_net = sum(net_d)

    # Suffix sums of net_d to prune infeasible branches while exploring ALL feasible vectors
    cum_req = [0] * t_len
    running = 0
    for t in range(t_len):
        running += net_d[t]
        cum_req[t] = running

    best_total = float("inf")
    best_tuple: tuple[float, float, float, tuple[float, ...], tuple[float, ...]] | None = None
    best_count = 0
    evaluated = 0
    current = [0] * t_len

    def dfs(t: int, cum_ordered: int) -> None:
        nonlocal best_total, best_tuple, best_count, evaluated
        if t == t_len - 1:
            # Terminal inventory constraint I_T = 0 fixes q_T = total_net - cum_ordered
            q_last = total_net - cum_ordered
            if q_last < 0:
                return
            current[t] = q_last
            evaluated += 1
            if evaluated > max_states:
                raise RuntimeError(
                    f"Integer action space exceeded max_states={max_states}; use a smaller instance"
                )
            orders = tuple(float(x) for x in current)
            total, purchase, fixed, holding, inv = _simulate_cost(prob, orders)
            tol = 1e-12 * max(1.0, abs(total), abs(best_total) if best_total < float("inf") else 0.0)
            if total < best_total - tol:
                best_total = total
                best_tuple = (purchase, fixed, holding, orders, inv)
                best_count = 1
            elif abs(total - best_total) <= tol:
                best_count += 1
                if total < best_total:
                    best_total = total
                    best_tuple = (purchase, fixed, holding, orders, inv)
            return

        min_q = max(0, cum_req[t] - cum_ordered)
        max_q = total_net - cum_ordered
        for q_t in range(min_q, max_q + 1):
            current[t] = q_t
            dfs(t + 1, cum_ordered + q_t)

    dfs(0, 0)
    assert best_tuple is not None
    purchase, fixed, holding, orders, inv = best_tuple
    regen = tuple(t + 1 for t, q_t in enumerate(orders) if q_t > 0.0)
    return EnumerationResult(
        method="full_integer_action_enumeration",
        horizon=t_len,
        total_cost=best_total,
        purchase_cost=purchase,
        fixed_order_cost=fixed,
        holding_cost=holding,
        order_plan=orders,
        inventory_trajectory=inv,
        regeneration_points=regen,
        plans_evaluated=evaluated,
        optimal_plan_count=best_count,
    )
