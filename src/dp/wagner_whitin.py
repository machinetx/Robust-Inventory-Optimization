"""Exact O(T^2) Wagner-Whitin Dynamic Programming Solver.

Strictly adapts `src.simulation.offline_contracts.SimplifiedLotSizing` and extends
it to support time-varying costs (c_t, K_t, h_t) and non-zero initial inventory I_0
with explicit non-speculative / concavity guards.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real
from typing import Sequence

from src.simulation.offline_contracts import SimplifiedLotSizing

COST_TIE_TOL = 1e-12
SPECULATIVE_TOL = 1e-12


class SpeculativeCostError(ValueError):
    """Raised when time-varying costs violate the non-speculative Wagner-Whitin condition."""


def _validate_nonneg_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
        raise ValueError(f"{name}: finite non-negative real required, got {value!r}")
    out = float(value)
    if out < 0.0:
        raise ValueError(f"{name}: must be >= 0, got {out!r}")
    return out


def _as_vector(value: float | Sequence[float], horizon: int, name: str) -> tuple[float, ...]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = _validate_nonneg_real(value, name)
        return (v,) * horizon
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != horizon:
            raise ValueError(f"{name}: expected length {horizon}, got {len(value)}")
        return tuple(_validate_nonneg_real(x, f"{name}[{i}]") for i, x in enumerate(value))
    raise ValueError(f"{name}: expected scalar or sequence of length {horizon}, got {type(value).__name__}")


def check_non_speculative(
    purchase_costs: tuple[float, ...],
    holding_costs: tuple[float, ...],
    tol: float = SPECULATIVE_TOL,
) -> tuple[bool, tuple[int, ...]]:
    """Verify the Wagner-Whitin non-speculative condition c_t + h_t >= c_{t+1}.

    Returns (is_valid, violating_periods_1based) where period t means c_t + h_t < c_{t+1} - tol.
    """
    horizon = len(purchase_costs)
    if len(holding_costs) != horizon:
        raise ValueError("purchase_costs and holding_costs must have equal length")
    violations: list[int] = []
    for t in range(horizon - 1):
        if purchase_costs[t] + holding_costs[t] < purchase_costs[t + 1] - tol:
            violations.append(t + 1)
    return (len(violations) == 0), tuple(violations)


def net_initial_inventory(
    demand: tuple[float, ...],
    holding_costs: tuple[float, ...],
    initial_inventory: float,
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Net initial inventory I_0 >= 0 against cumulative demand sequentially.

    For any feasible order plan q >= 0, the original inventory satisfies the exact identity
        I_t(q) = I_t_init + I_t_net(q)
    where I_t_init = max(0, I_0 - sum_{s=1}^t d_s) is unavoidable initial carryover and
    I_t_net(q) is the inventory trajectory for the zero-initial-inventory net demands d_net.

    Returns:
        (net_demand, init_carryover_inventory, init_holding_cost)
    """
    rem = initial_inventory
    net_d: list[float] = []
    init_inv: list[float] = []
    for d_t in demand:
        if rem >= d_t:
            rem -= d_t
            net_d.append(0.0)
            init_inv.append(rem)
        else:
            net_d.append(d_t - rem)
            rem = 0.0
            init_inv.append(0.0)
    init_hold = fsum(h_t * inv_t for h_t, inv_t in zip(holding_costs, init_inv))
    return tuple(net_d), tuple(init_inv), init_hold


@dataclass(frozen=True, slots=True)
class WagnerWhitinProblem:
    """Validated input contract for Wagner-Whitin dynamic programming."""

    demand: tuple[float, ...]
    purchase_costs: tuple[float, ...]
    fixed_order_costs: tuple[float, ...]
    holding_costs: tuple[float, ...]
    initial_inventory: float = 0.0
    include_purchase: bool = True
    terminal_inventory_zero: bool = True

    def __post_init__(self) -> None:
        if type(self.demand) is not tuple or len(self.demand) == 0:
            raise ValueError("demand must be a non-empty tuple")
        for i, d_t in enumerate(self.demand):
            _validate_nonneg_real(d_t, f"demand[{i}]")
        horizon = len(self.demand)
        for field_name in ("purchase_costs", "fixed_order_costs", "holding_costs"):
            vec = getattr(self, field_name)
            if type(vec) is not tuple or len(vec) != horizon:
                raise ValueError(f"{field_name} must be a tuple of length {horizon}")
            for i, v in enumerate(vec):
                _validate_nonneg_real(v, f"{field_name}[{i}]")
        _validate_nonneg_real(self.initial_inventory, "initial_inventory")
        if type(self.include_purchase) is not bool:
            raise ValueError("include_purchase must be bool")
        if type(self.terminal_inventory_zero) is not bool:
            raise ValueError("terminal_inventory_zero must be bool")
        if not self.include_purchase:
            if max(self.purchase_costs) - min(self.purchase_costs) > COST_TIE_TOL:
                raise ValueError(
                    "include_purchase=False requires constant purchase_costs; "
                    "time-varying purchase_costs affect optimality"
                )
        total_demand = fsum(self.demand)
        if self.terminal_inventory_zero and self.initial_inventory > total_demand + COST_TIE_TOL:
            raise ValueError(
                f"Infeasible terminal_inventory_zero=True: initial_inventory ({self.initial_inventory}) "
                f"exceeds total demand ({total_demand})"
            )

    @property
    def horizon(self) -> int:
        return len(self.demand)

    @property
    def is_stationary_purchase(self) -> bool:
        return max(self.purchase_costs) - min(self.purchase_costs) <= COST_TIE_TOL

    @property
    def is_stationary_fixed(self) -> bool:
        return max(self.fixed_order_costs) - min(self.fixed_order_costs) <= COST_TIE_TOL

    @property
    def is_stationary_holding(self) -> bool:
        return max(self.holding_costs) - min(self.holding_costs) <= COST_TIE_TOL

    @classmethod
    def create(
        cls,
        demand: Sequence[float],
        purchase_cost: float | Sequence[float],
        fixed_order_cost: float | Sequence[float],
        holding_cost: float | Sequence[float],
        initial_inventory: float = 0.0,
        include_purchase: bool = True,
        terminal_inventory_zero: bool = True,
    ) -> WagnerWhitinProblem:
        if not isinstance(demand, Sequence) or isinstance(demand, (str, bytes)) or len(demand) == 0:
            raise ValueError("demand must be a non-empty sequence")
        d_vec = tuple(_validate_nonneg_real(x, f"demand[{i}]") for i, x in enumerate(demand))
        t = len(d_vec)
        return cls(
            demand=d_vec,
            purchase_costs=_as_vector(purchase_cost, t, "purchase_cost"),
            fixed_order_costs=_as_vector(fixed_order_cost, t, "fixed_order_cost"),
            holding_costs=_as_vector(holding_cost, t, "holding_cost"),
            initial_inventory=_validate_nonneg_real(initial_inventory, "initial_inventory"),
            include_purchase=include_purchase,
            terminal_inventory_zero=terminal_inventory_zero,
        )

    @classmethod
    def from_simplified(cls, spec: SimplifiedLotSizing) -> WagnerWhitinProblem:
        if not isinstance(spec, SimplifiedLotSizing):
            raise TypeError(f"Expected SimplifiedLotSizing, got {type(spec).__name__}")
        return cls.create(
            demand=spec.demand,
            purchase_cost=spec.purchase_cost,
            fixed_order_cost=spec.fixed_order_cost,
            holding_cost=spec.holding_cost,
            initial_inventory=0.0,
            include_purchase=spec.include_purchase,
            terminal_inventory_zero=True,
        )


@dataclass(frozen=True, slots=True)
class WagnerWhitinSolution:
    """Complete auditable output of the Wagner-Whitin DP oracle."""

    horizon: int
    total_cost: float
    purchase_cost: float
    fixed_order_cost: float
    holding_cost: float
    initial_holding_cost: float
    order_plan: tuple[float, ...]
    inventory_trajectory: tuple[float, ...]
    net_demand: tuple[float, ...]
    net_inventory_trajectory: tuple[float, ...]
    regeneration_points: tuple[int, ...]
    dp_values: tuple[float, ...]
    backpointers: tuple[int, ...]
    transition_table: tuple[tuple[float | None, ...], ...] | None
    include_purchase: bool
    is_non_speculative: bool
    speculative_violations: tuple[int, ...]
    warnings: tuple[str, ...]


def solve_wagner_whitin(
    problem: SimplifiedLotSizing | WagnerWhitinProblem,
    *,
    allow_speculative: bool = False,
    record_table: bool = True,
) -> WagnerWhitinSolution:
    """Solve deterministic uncapacitated lot sizing via exact O(T^2) forward DP.

    Args:
        problem: A `SimplifiedLotSizing` contract or `WagnerWhitinProblem`.
        allow_speculative: If False (default), raises `SpeculativeCostError` whenever
            c_t + h_t < c_{t+1} (violating Wagner-Whitin non-speculative assumption).
            If True, runs the general O(T^2) concave lot-sizing DP and marks warnings.
        record_table: If True, stores the full T x T upper-triangular DP candidate table
            where `transition_table[j-1][k-1] = F(j-1) + C(j, k)` for 1 <= j <= k <= T.

    Returns:
        `WagnerWhitinSolution` containing exact costs, order plan, inventory trajectory,
        regeneration points (1-based), DP value vector, backpointers, and transition table.
    """
    if isinstance(problem, SimplifiedLotSizing):
        prob = WagnerWhitinProblem.from_simplified(problem)
    elif isinstance(problem, WagnerWhitinProblem):
        prob = problem
    else:
        raise TypeError(f"Expected SimplifiedLotSizing or WagnerWhitinProblem, got {type(problem).__name__}")

    t_len = prob.horizon
    c = prob.purchase_costs
    k_cost = prob.fixed_order_costs
    h = prob.holding_costs
    incl = prob.include_purchase

    is_non_spec, violations = check_non_speculative(c, h)
    warnings_list: list[str] = []
    if not is_non_spec:
        msg = (
            f"Non-speculative condition c_t + h_t >= c_{{t+1}} violated at 1-based period(s) "
            f"{violations}. Classical Wagner-Whitin monotonicity / ZIO-with-I0 guarantees do not apply."
        )
        if not allow_speculative:
            raise SpeculativeCostError(msg)
        warnings_list.append(msg)
        if prob.initial_inventory > 0.0:
            warnings_list.append(
                "Non-zero initial inventory under speculative costs: original I_{t-1} * q_t = 0 "
                "may not hold while netted inventory ZIO holds."
            )

    net_d, init_inv, init_hold = net_initial_inventory(prob.demand, h, prob.initial_inventory)

    # Precompute interval cost matrix C(j, k) incrementally in O(T^2) without subtraction.
    # Indices are 0-based for arrays; periods are 1-based for backpointers and regeneration points.
    # For each order period j (0..T-1) covering [j..k], accumulate Q(j, k) and holding cost.
    # dp[k] (k = 0..T) is optimal incremental cost to cover net_d[0..k-1] ending with net_I = 0.
    dp = [float("inf")] * (t_len + 1)
    dp[0] = 0.0
    back = [0] * (t_len + 1)
    # Tie-break quality key for each k: (prefer_positive_demand_at_j, j_index)
    # Specifically, among equal-cost candidates j for state k:
    #   1) Prefer NOT placing an order in a zero net-demand period (when Q(j, k) > 0).
    #   2) Next prefer larger j (later order / smaller holding inventory; yields lot-for-lot when K=h=0).
    best_tie: list[tuple[int, int]] = [(-1, -1)] * (t_len + 1)

    table_rows: list[list[float | None]] | None = (
        [[None] * t_len for _ in range(t_len)] if record_table else None
    )

    # Precompute interval costs by iterating j outer -> k inner is O(T^2),
    # but dp[k] needs dp[j] already finalized! Since j < k, if we compute interval costs
    # or iterate k outer -> j inner (backward from k down to 0), dp[j] is already known!
    # Let's check backward accumulation from j = k down to 0 for fixed k:
    # As j moves from k down to 0:
    #   When stepping from j+1 to j, every unit in Q(j+1, k) is held one extra period (period j, cost h[j])!
    #   Wait: let's verify!
    #   For j = k: Q = net_d[k], hold = 0.
    #   For j = k-1: Q_prev = net_d[k], extra hold = h[k-1] * Q_prev, Q = Q_prev + net_d[k-1].
    #   For j = k-2: extra hold = h[k-2] * Q_prev, Q = Q_prev + net_d[k-2].
    #   Let's check k=2 (3rd period, 0-based):
    #     j=2: Q = d2, hold = 0.
    #     j=1: hold = 0 + h1 * d2, Q = d1 + d2.
    #     j=0: hold = h1 * d2 + h0 * (d1 + d2) = h0*d1 + (h0 + h1)*d2, Q = d0 + d1 + d2.
    #   EXACT! ZERO subtraction, O(1) per (j, k), strictly O(T^2) total, AND single-pass forward DP!
    for k in range(t_len):
        cum_q = 0.0
        cum_hold = 0.0
        best_val = float("inf")
        best_j_1based = k + 1
        best_key = (-1, -1)

        for j in range(k, -1, -1):
            if j < k:
                cum_hold += h[j] * cum_q
            cum_q += net_d[j]

            if cum_q == 0.0:
                interval_cost = 0.0
                # No order needed for [j..k]; valid and never triggers fixed cost at zero demand.
                non_zero_flag = 1
            else:
                purchase = c[j] * cum_q if incl else 0.0
                interval_cost = k_cost[j] + purchase + cum_hold
                non_zero_flag = 1 if net_d[j] > 0.0 else 0

            cand = dp[j] + interval_cost
            if table_rows is not None:
                table_rows[j][k] = cand

            scale = max(1.0, abs(cand), abs(best_val) if isfinite(best_val) else 0.0)
            tie_tol = COST_TIE_TOL * scale
            cand_key = (non_zero_flag, j + 1)

            if cand < best_val - tie_tol:
                best_val = cand
                best_j_1based = j + 1
                best_key = cand_key
            elif abs(cand - best_val) <= tie_tol and cand_key > best_key:
                # On exact/floating-point tie, prefer ordering at positive net demand and later j.
                best_val = min(best_val, cand)
                best_j_1based = j + 1
                best_key = cand_key

        dp[k + 1] = best_val
        back[k + 1] = best_j_1based
        best_tie[k + 1] = best_key

    # Backtrack optimal order plan
    orders = [0.0] * t_len
    cursor = t_len
    while cursor > 0:
        j_1based = back[cursor]
        j0 = j_1based - 1
        qty = fsum(net_d[j0:cursor])
        if qty > 0.0:
            orders[j0] = qty
        cursor = j0

    # Forward simulate both original and netted inventory trajectories for exact accounting
    inv_orig: list[float] = []
    inv_net: list[float] = []
    cur_orig = prob.initial_inventory
    cur_net = 0.0
    for t in range(t_len):
        cur_orig = cur_orig + orders[t] - prob.demand[t]
        cur_net = cur_net + orders[t] - net_d[t]
        # Clean tiny floating-point zeros only when within 1e-13 of zero
        if abs(cur_orig) <= 1e-13:
            cur_orig = 0.0
        if abs(cur_net) <= 1e-13:
            cur_net = 0.0
        inv_orig.append(cur_orig)
        inv_net.append(cur_net)

    total_purchase = fsum(c[t] * orders[t] for t in range(t_len)) if incl else 0.0
    total_fixed = fsum(k_cost[t] for t in range(t_len) if orders[t] > 0.0)
    total_holding = fsum(h[t] * inv_orig[t] for t in range(t_len))
    total_cost = fsum((total_purchase, total_fixed, total_holding))

    regen_points = tuple(t + 1 for t in range(t_len) if orders[t] > 0.0)
    dp_with_init = [0.0]
    running_init_hold = 0.0
    for t in range(t_len):
        running_init_hold += h[t] * init_inv[t]
        dp_with_init.append(dp[t + 1] + running_init_hold)

    transition_table = (
        tuple(tuple(row) for row in table_rows) if table_rows is not None else None
    )

    return WagnerWhitinSolution(
        horizon=t_len,
        total_cost=total_cost,
        purchase_cost=total_purchase,
        fixed_order_cost=total_fixed,
        holding_cost=total_holding,
        initial_holding_cost=init_hold,
        order_plan=tuple(orders),
        inventory_trajectory=tuple(inv_orig),
        net_demand=net_d,
        net_inventory_trajectory=tuple(inv_net),
        regeneration_points=regen_points,
        dp_values=tuple(dp_with_init),
        backpointers=tuple(back),
        transition_table=transition_table,
        include_purchase=incl,
        is_non_speculative=is_non_spec,
        speculative_violations=violations,
        warnings=tuple(warnings_list),
    )
