"""Offline Perfect Information Benchmark B6 (Hindsight Theoretical Upper Bound).

STRICT ISOLATION CONTRACT:
- Uses ONLY `src.simulation.offline_contracts.OracleContext` (NEVER `DecisionContext`).
- Strictly restricted to Validation periods (Period 200-225); refuses sealed Testing
  periods (>= 226) by construction unless explicitly operating on synthetic test cases.
- Explicitly tagged as an ex-post hindsight upper bound (EVPI / VOI reference only),
  NEVER an implementable online policy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import fsum

from src.optimization.contracts import MILPProblemInput, MILPSolution, SolverConfig
from src.optimization.deterministic_milp import solve_deterministic_milp
from src.simulation.accounting import Terminal
from src.simulation.engine import Engine
from src.simulation.offline_contracts import OracleContext
from src.simulation.receiving import receive
from src.simulation.state import BACK, LOST, MONEY_EPS, Scenario, check

SEALED_TEST_START = 226


def _json_sha256(payload) -> str:
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def load_validation_period_rows(
    history,
    period: int,
    *,
    allow_synthetic_periods: bool = False,
):
    """Read a single closed validation period observation (strictly <= history.limit < 226).

    Note: `History.get_sales_history(t)` is the online decision-boundary API requiring t <= 225
    (returning closed periods < t). To reveal the final validation week (t = 225) after orders
    are committed, or to build the offline B6 `OracleContext` on Periods 200-225, this helper
    reads strictly from the frozen validation table verified by `src.freeze.load_frozen` and
    refuses any period >= 226 or non-validation split.
    """
    t = int(period)
    if not allow_synthetic_periods:
        check(
            t < SEALED_TEST_START and t <= int(history.limit),
            f"SEALED TESTING BLOCKED: period {t} exceeds validation limit {history.limit}",
        )
    if t < int(history.limit):
        one = history.get_sales_history(t + 1, 1)
    else:
        df = history._data
        one = df[
            (df.store_id == history.store)
            & (df.sku_id.isin(history.keys))
            & (df.period_id == t)
        ].sort_values("sku_id")
    check(len(one) == len(history.keys) and one.period_id.eq(t).all(), f"missing sales for period {t}")
    if not allow_synthetic_periods and "split" in one.columns:
        check(
            one.split.eq("validation").all(),
            f"period {t} is not in validation split (sealed testing protected)",
        )
    return one


def build_oracle_context(
    case: Scenario,
    history,
    periods: tuple[int, ...],
    *,
    fulfillment_mode: str = LOST,
    terminal: Terminal = Terminal(),
    allow_synthetic_periods: bool = False,
) -> OracleContext:
    """Build an immutable `OracleContext` for offline B6 benchmarking.

    Enforces sealed-testing protection: for real M5 histories, refuses any period >= 226
    or any row whose split != 'validation'.
    """
    check(fulfillment_mode in (LOST, BACK), f"invalid fulfillment_mode: {fulfillment_mode}")
    check(len(periods) >= 1, "periods must be non-empty")
    periods_tuple = tuple(int(t) for t in periods)
    check(
        periods_tuple == tuple(range(periods_tuple[0], periods_tuple[0] + len(periods_tuple))),
        "periods must be contiguous integers",
    )
    check(
        periods_tuple[0] == case.initial.period,
        f"oracle start period {periods_tuple[0]} != scenario initial period {case.initial.period}",
    )
    check(len(case.resources) >= len(periods_tuple), "scenario resources shorter than periods")

    if not allow_synthetic_periods:
        check(
            max(periods_tuple) < SEALED_TEST_START,
            f"SEALED TESTING BLOCKED: period {max(periods_tuple)} >= {SEALED_TEST_START}",
        )

    sku_ids = case.keys
    demands_by_period: list[tuple[int | float, ...]] = []
    prices_by_period: list[tuple[float, ...]] = []

    for t in periods_tuple:
        one = load_validation_period_rows(
            history, t, allow_synthetic_periods=allow_synthetic_periods
        )
        sales_map = dict(zip(one.sku_id, one.observed_sales, strict=True))
        price_map = dict(zip(one.sku_id, one.selling_price, strict=True))
        demands_by_period.append(tuple(sales_map[k] for k in sku_ids))
        prices_by_period.append(tuple(float(price_map[k]) for k in sku_ids))

    res_slice = case.resources[: len(periods_tuple)]
    scenario_hash = _json_sha256(
        dict(
            store_id=case.store_id,
            products=[asdict(p) for p in case.products],
            resources=[asdict(r) for r in res_slice],
            initial=asdict(case.initial),
        )
    )
    objective_hash = _json_sha256(
        dict(
            benchmark="B6_PERFECT_INFORMATION_ORACLE",
            fulfillment_mode=fulfillment_mode,
            offline_hindsight_only=True,
        )
    )
    initial_state_hash = _json_sha256(asdict(case.initial))
    terminal_rule_hash = _json_sha256(asdict(terminal))

    return OracleContext(
        scenario_hash=scenario_hash,
        objective_hash=objective_hash,
        initial_state_hash=initial_state_hash,
        terminal_rule_hash=terminal_rule_hash,
        sku_ids=sku_ids,
        periods=periods_tuple,
        realized_demand_by_period=tuple(demands_by_period),
        revealed_prices_by_period=tuple(prices_by_period),
    )


@dataclass(frozen=True, slots=True)
class B6OracleSolution:
    """Complete auditable result of B6 Perfect Information Oracle + Engine verification."""

    is_offline_hindsight_upper_bound: bool
    fulfillment_mode: str
    periods: tuple[int, ...]
    oracle_context: OracleContext
    milp_solution: MILPSolution
    orders_by_period: tuple[dict[str, int | float], ...]
    engine_kpis: dict[str, float | int | None]
    engine_ledger: tuple
    max_balance_error: float
    max_accounting_error: float
    max_budget_violation: float
    max_capacity_violation: float
    total_deferred_quantity: float
    milp_vs_engine_profit_diff: float


def _build_b6_milp_input(
    case: Scenario,
    oracle: OracleContext,
    *,
    fulfillment_mode: str,
    terminal: Terminal,
    enforce_arrival_capacity: bool = True,
) -> MILPProblemInput:
    """Translate `Scenario` + `OracleContext` into a single global multi-period MILP."""
    check(oracle.sku_ids == case.keys, "oracle sku_ids mismatch scenario")
    n_skus = len(case.keys)
    horizon = len(oracle.periods)
    t0 = oracle.periods[0]
    res_slice = case.resources[:horizon]
    sku_to_idx = {k: i for i, k in enumerate(case.keys)}

    # Mirror Engine.begin_period(t0) opening receipt so B6 initial state matches
    # the exact decision boundary at period t0 (no approximation).
    index = {k: i for i, k in enumerate(case.keys)}
    decision_t0, _, _, _ = receive(
        case.initial,
        case.products,
        index,
        res_slice[0].warehouse_capacity,
    )

    pipe_arr = [[0.0] * horizon for _ in range(n_skus)]
    pipe_beyond = [0.0] * n_skus
    for order in decision_t0.pipeline:
        rem = float(order.remaining_quantity)
        if rem <= 0.0:
            continue
        i = sku_to_idx[order.sku_id]
        rel = order.arrival_period - t0
        if rel <= 1:
            if horizon > 1:
                pipe_arr[i][1] += rem
            else:
                pipe_beyond[i] += rem
        elif rel < horizon:
            pipe_arr[i][rel] += rem
        else:
            pipe_beyond[i] += rem

    # Exact realized demand matrix (n_skus, horizon) from OracleContext
    demand_mat = tuple(
        tuple(float(oracle.realized_demand_by_period[tau][i]) for tau in range(horizon))
        for i in range(n_skus)
    )
    zero_dev = tuple((0.0,) * horizon for _ in range(n_skus))

    return MILPProblemInput(
        sku_ids=case.keys,
        products=case.products,
        horizon=horizon,
        nominal_demand=demand_mat,
        deviation_half_width=zero_dev,
        initial_on_hand=tuple(float(x) for x in decision_t0.on_hand),
        initial_backorders=tuple(float(x) for x in decision_t0.backorders),
        scheduled_pipeline_arrivals=tuple(tuple(row) for row in pipe_arr),
        existing_pipeline_beyond_horizon=tuple(pipe_beyond),
        purchasing_budget=tuple(float(r.purchasing_budget) for r in res_slice),
        warehouse_capacity=tuple(float(r.warehouse_capacity) for r in res_slice),
        fulfillment_mode=fulfillment_mode,
        terminal=terminal,
        allow_shortage=True,
        enforce_terminal_zero=False,
        enforce_moq_and_pack=True,
        enforce_integrality=True,
        enforce_arrival_capacity=enforce_arrival_capacity,
        capacity_slack_penalty=1e4,
        include_purchase_in_objective=False,
        use_operating_loss_objective=True,
    )


def _extract_period_plans(
    case: Scenario,
    sol: MILPSolution,
) -> tuple[dict[str, int | float], ...]:
    """Extract Engine-legal order dict for every period tau = 0..H-1."""
    plans: list[dict[str, int | float]] = []
    for tau in range(sol.horizon):
        plan: dict[str, int | float] = {}
        for i, p in enumerate(case.products):
            raw = sol.order_quantities[i][tau]
            if raw <= 1e-7:
                continue
            val: int | float = int(round(raw)) if not p.is_divisible else float(raw)
            if val > 0:
                plan[p.sku_id] = val
        plans.append(plan)
    return tuple(plans)


def execute_b6_in_engine(
    case: Scenario,
    oracle: OracleContext,
    plans: tuple[dict[str, int | float], ...],
    *,
    fulfillment_mode: str = LOST,
    terminal: Terminal = Terminal(),
) -> tuple[dict[str, float | int | None], tuple, float, float, float, float, float]:
    """Execute a pre-computed B6 hindsight plan directly through Phase 2 `Engine`.

    Does NOT use `DecisionContext` or `build_context` (offline oracle path only).
    """
    check(len(plans) == len(oracle.periods), "plans length != oracle periods length")
    eng = Engine(case, mode=fulfillment_mode, terminal=terminal)

    max_bal = 0.0
    max_acc = 0.0
    max_bud = 0.0
    max_cap = 0.0
    total_def = 0.0

    for tau, t in enumerate(oracle.periods):
        eng.begin_period(t)
        eng.submit_orders(plans[tau])
        demand_map = dict(zip(oracle.sku_ids, oracle.realized_demand_by_period[tau], strict=True))
        res = eng.settle_period(demand_map)
        max_bal = max(max_bal, float(res.audit.balance_error))
        max_acc = max(max_acc, float(res.audit.accounting_error))
        max_bud = max(max_bud, float(res.audit.budget_violation))
        max_cap = max(max_cap, float(res.audit.capacity_violation))
        total_def += fsum(f.deferred_quantity for f in res.flows)

    check(max_bal == 0.0, f"B6 Engine balance error: {max_bal}")
    check(max_bud == 0.0, f"B6 Engine budget violation: {max_bud}")
    check(max_cap == 0.0, f"B6 Engine capacity violation: {max_cap}")
    check(max_acc <= MONEY_EPS, f"B6 Engine accounting error: {max_acc}")

    kpis = eng.finalize()
    return kpis, eng.get_ledger(), max_bal, max_acc, max_bud, max_cap, total_def


def _expected_profit_from_milp(
    case: Scenario,
    oracle: OracleContext,
    sol: MILPSolution,
    *,
    fulfillment_mode: str,
    terminal: Terminal,
) -> float:
    """Compute exact Phase 2 terminal-adjusted profit implied by B6 MILP objective."""
    potential_margin = fsum(
        (case.products[i].selling_price_reference - case.products[i].purchase_cost)
        * oracle.realized_demand_by_period[tau][i]
        for tau in range(len(oracle.periods))
        for i in range(len(case.products))
    )
    if fulfillment_mode == LOST:
        # Profit* = PotentialMargin - OperatingLoss - WriteDowns
        return potential_margin - sol.diagnostics.objective_value
    # Backorder mode: add opening backlog margin + opening reserve (both 0 in baseline)
    opening_bo_margin = fsum(
        (p.selling_price_reference - p.purchase_cost) * b0
        for p, b0 in zip(case.products, case.initial.backorders, strict=True)
    )
    opening_reserve = fsum(
        b0
        * (
            p.purchase_cost + p.backorder_cost
            if terminal.terminal_backorder_reserve is None
            else terminal.terminal_backorder_reserve
        )
        for p, b0 in zip(case.products, case.initial.backorders, strict=True)
    )
    return potential_margin + opening_bo_margin + opening_reserve - sol.diagnostics.objective_value


def solve_b6_perfect_information(
    case: Scenario,
    oracle: OracleContext,
    *,
    fulfillment_mode: str = LOST,
    terminal: Terminal = Terminal(),
    solver_cfg: SolverConfig | None = None,
    enforce_arrival_capacity: bool = True,
) -> B6OracleSolution:
    """Solve global multi-period Perfect Information MILP (B6) and verify via Phase 2 Engine."""
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=1e-4, time_limit_seconds=60.0, threads=4, seed=42)
    )
    prob = _build_b6_milp_input(
        case,
        oracle,
        fulfillment_mode=fulfillment_mode,
        terminal=terminal,
        enforce_arrival_capacity=enforce_arrival_capacity,
    )
    sol = solve_deterministic_milp(prob, cfg)
    plans = _extract_period_plans(case, sol)
    kpis, ledger, max_bal, max_acc, max_bud, max_cap, total_def = execute_b6_in_engine(
        case,
        oracle,
        plans,
        fulfillment_mode=fulfillment_mode,
        terminal=terminal,
    )
    implied_profit = _expected_profit_from_milp(
        case, oracle, sol, fulfillment_mode=fulfillment_mode, terminal=terminal
    )
    actual_profit = float(kpis["terminal_adjusted_economic_profit"])
    profit_diff = abs(implied_profit - actual_profit)

    return B6OracleSolution(
        is_offline_hindsight_upper_bound=True,
        fulfillment_mode=fulfillment_mode,
        periods=oracle.periods,
        oracle_context=oracle,
        milp_solution=sol,
        orders_by_period=plans,
        engine_kpis=kpis,
        engine_ledger=ledger,
        max_balance_error=max_bal,
        max_accounting_error=max_acc,
        max_budget_violation=max_bud,
        max_capacity_violation=max_cap,
        total_deferred_quantity=total_def,
        milp_vs_engine_profit_diff=profit_diff,
    )
