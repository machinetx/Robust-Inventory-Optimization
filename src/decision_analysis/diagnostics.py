"""Shared audited 26-week rolling executor and zero-leakage validation guards for Phase 8."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import fsum
from time import perf_counter
from typing import Any

from src.decision_context import DecisionContext, build_context
from src.evaluation import run_period
from src.optimization.contracts import OptimizationConfig, SolverConfig
from src.optimization.deterministic_milp import solve_deterministic_milp
from src.optimization.forecast_inputs import build_milp_input_from_context
from src.optimization.robust_milp import solve_robust_milp
from src.optimization.rolling_policy import make_milp_policy
from src.robust_analysis.perfect_information import load_validation_period_rows
from src.simulation.accounting import Terminal, account
from src.simulation.audit import Audit
from src.simulation.engine import Engine, Flow, PeriodResult
from src.simulation.metrics import summarize
from src.simulation.receiving import receive
from src.simulation.state import EPS, LOST, MONEY_EPS, Order, Scenario, State, check
from .scenarios import VALIDATION_PERIODS

DEFAULT_PHASE8_SOLVER = SolverConfig(
    mip_gap=0.01,
    time_limit_seconds=20.0,
    threads=4,
    seed=42,
    output_flag=0,
)


@dataclass(frozen=True, slots=True)
class RolloutAuditSummary:
    """Complete audited KPI & SKU-level ledger summary from a 26-week Validation rollout."""

    policy_id: str
    gamma: float
    kappa: float
    periods: int
    economic_profit: float
    terminal_adjusted_economic_profit: float
    sales_revenue: float
    cost_of_goods_sold: float
    realized_gross_margin: float
    procurement_spending: float
    fixed_order_cost: float
    holding_cost: float
    additional_lost_sales_penalty: float
    economic_profit_ex_extra_penalty: float
    total_operating_cost_cash: float  # procurement + fixed + holding
    non_cogs_operating_cost: float  # fixed + holding
    micro_immediate_fill_rate: float
    macro_immediate_fill_rate: float
    lost_sales_quantity: int
    total_ordered_quantity: float
    total_received_quantity: float
    total_deferred_quantity: float
    deferred_receipt_rate: float
    budget_utilization: float
    capacity_utilization: float
    closing_capacity_utilization: float
    order_frequency: float
    average_on_hand_inventory: float
    all_optimal: bool
    optimal_steps: int
    max_balance_error: float
    max_accounting_error: float
    max_budget_violation: float
    max_capacity_violation: float
    wall_seconds: float
    sku_breakdown: dict[str, dict[str, float]]


def validation_demand_only(history, t: int) -> dict[str, int]:
    """Strictly sealed Validation demand oracle (Periods 200-225 ONLY; Testing 226-277 forbidden)."""
    check(t in VALIDATION_PERIODS, f"Period {t} outside Phase 8 Validation scope (200-225)")
    check(history.cut == 199 and history.limit == 225, "History window seal compromised")
    one = load_validation_period_rows(history, int(t))
    check(
        one.period_id.eq(t).all() and one.split.eq("validation").all(),
        f"Non-validation demand accessed at period {t}",
    )
    return dict(zip(one.sku_id, one.observed_sales, strict=True))


def _aggregate_sku_breakdown(
    case: Scenario,
    ledger: tuple[PeriodResult, ...],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    prod_map = {p.sku_id: p for p in case.products}
    for p in case.products:
        out[p.sku_id] = dict(
            ordered_qty=0.0,
            procurement_spend=0.0,
            fixed_cost=0.0,
            holding_cost=0.0,
            demand=0.0,
            fulfilled=0.0,
            lost_sales=0.0,
            deferred_qty=0.0,
            avg_on_hand=0.0,
        )
    n_p = len(ledger)
    for res in ledger:
        for f in res.flows:
            p = prod_map[f.sku_id]
            d = out[f.sku_id]
            d["ordered_qty"] += float(f.ordered_quantity)
            d["procurement_spend"] += p.purchase_cost * float(f.ordered_quantity)
            d["fixed_cost"] += p.fixed_order_cost if f.ordered_quantity > 0 else 0.0
            d["holding_cost"] += p.holding_cost * float(f.closing_on_hand)
            d["demand"] += float(f.new_demand)
            d["fulfilled"] += float(f.immediate_fulfillment)
            d["lost_sales"] += float(f.lost_sales)
            d["deferred_qty"] += float(f.deferred_quantity)
            d["avg_on_hand"] += float(f.closing_on_hand) / max(1, n_p)
    for sku, d in out.items():
        d["fill_rate"] = d["fulfilled"] / max(1e-9, d["demand"])
    return out


def run_validated_26w_rollout(
    case: Scenario,
    history,
    policy_id: str,
    gamma: float = 0.0,
    kappa: float = 1.0,
    *,
    horizon: int = 8,
    periods: tuple[int, ...] = VALIDATION_PERIODS,
    solver_cfg: SolverConfig = DEFAULT_PHASE8_SOLVER,
) -> RolloutAuditSummary:
    """Execute a full B4/B5 rolling backtest directly through frozen Phase 2 `Engine`."""
    opt_cfg = OptimizationConfig(
        policy_id=policy_id,
        horizon=horizon,
        fulfillment_mode=LOST,
        gamma=gamma,
        deviation_scale=kappa,
        solver=solver_cfg,
    )
    eng = Engine(case, mode=LOST)
    pol = make_milp_policy(opt_cfg)

    t0 = perf_counter()
    max_bal = max_acc = max_bud = max_cap = 0.0
    tot_sched = tot_recv = tot_def = tot_ord = 0.0
    tot_extra_pen = 0.0
    opt_steps = 0

    for t in periods:
        def reveal(period: int, _e: Engine = eng) -> dict[str, int]:
            check(_e.phase == "committed", "early demand reveal")
            return validation_demand_only(history, period)

        res = run_period(eng, int(t), history, pol, reveal)
        rec = pol.history[-1]
        if rec.solution.diagnostics.status_name == "OPTIMAL":
            opt_steps += 1
        max_bal = max(max_bal, float(res.audit.balance_error))
        max_acc = max(max_acc, float(res.audit.accounting_error))
        max_bud = max(max_bud, float(res.audit.budget_violation))
        max_cap = max(max_cap, float(res.audit.capacity_violation))
        tot_sched += fsum(f.scheduled_arrivals for f in res.flows)
        tot_recv += fsum(f.received_quantity for f in res.flows)
        tot_def += fsum(f.deferred_quantity for f in res.flows)
        tot_ord += fsum(f.ordered_quantity for f in res.flows)
        tot_extra_pen += float(res.money.additional_lost_sales_penalty)

    wall_s = perf_counter() - t0
    kpi = eng.finalize()
    ledger = eng.get_ledger()

    check(
        max_bal == 0.0 and max_bud == 0.0 and max_cap == 0.0 and max_acc <= MONEY_EPS,
        f"Phase 2 Engine audit violation: bal={max_bal}, bud={max_bud}, cap={max_cap}, acc={max_acc}",
    )

    econ_prof = float(kpi["economic_profit"])
    term_prof = float(kpi["terminal_adjusted_economic_profit"])
    proc_spend = float(kpi["procurement_spending"])
    fix_cost = float(kpi["fixed_order_cost"])
    hold_cost = float(kpi["holding_cost"])

    return RolloutAuditSummary(
        policy_id=policy_id,
        gamma=float(gamma),
        kappa=float(kappa),
        periods=len(periods),
        economic_profit=econ_prof,
        terminal_adjusted_economic_profit=term_prof,
        sales_revenue=float(kpi["sales_revenue"]),
        cost_of_goods_sold=float(kpi["cost_of_goods_sold"]),
        realized_gross_margin=float(kpi["realized_gross_margin"]),
        procurement_spending=proc_spend,
        fixed_order_cost=fix_cost,
        holding_cost=hold_cost,
        additional_lost_sales_penalty=tot_extra_pen,
        economic_profit_ex_extra_penalty=term_prof + tot_extra_pen,
        total_operating_cost_cash=proc_spend + fix_cost + hold_cost,
        non_cogs_operating_cost=fix_cost + hold_cost,
        micro_immediate_fill_rate=float(kpi["micro_immediate_fill_rate"]),
        macro_immediate_fill_rate=float(kpi["macro_immediate_fill_rate"]),
        lost_sales_quantity=int(kpi["lost_sales_quantity"]),
        total_ordered_quantity=tot_ord,
        total_received_quantity=tot_recv,
        total_deferred_quantity=tot_def,
        deferred_receipt_rate=(tot_def / tot_sched) if tot_sched > 0 else 0.0,
        budget_utilization=float(kpi["budget_utilization"]),
        capacity_utilization=float(kpi["capacity_utilization"]),
        closing_capacity_utilization=float(kpi["closing_capacity_utilization"]),
        order_frequency=float(kpi["order_frequency"]),
        average_on_hand_inventory=float(kpi["average_on_hand_inventory"]),
        all_optimal=(opt_steps == len(periods)),
        optimal_steps=opt_steps,
        max_balance_error=max_bal,
        max_accounting_error=max_acc,
        max_budget_violation=max_bud,
        max_capacity_violation=max_cap,
        wall_seconds=wall_s,
        sku_breakdown=_aggregate_sku_breakdown(case, ledger),
    )


def run_instant_lead_time_zero_rollout(
    base_case: Scenario,
    history,
    policy_id: str,
    gamma: float = 0.0,
    kappa: float = 1.0,
    *,
    horizon: int = 8,
    periods: tuple[int, ...] = VALIDATION_PERIODS,
    solver_cfg: SolverConfig = DEFAULT_PHASE8_SOLVER,
) -> RolloutAuditSummary:
    """Audited counterfactual rollout for L = 0 (instant same-week replenishment).

    Because frozen Phase 2 `Product` requires `lead_time >= 1` and `Engine` processes
    receipts prior to `submit_orders`, this counterfactual wrapper preserves 100% of
    Phase 2 accounting (`account`, `Terminal.close`), FIFO hard-capacity receiving
    (`receive`), non-anticipative `DecisionContext` (`[t-24, t-1]`), and 24-item audit
    invariants, while allowing orders placed at period `t` to arrive immediately at `t`
    (subject to BOTH period `t` purchasing budget AND period `t` hard warehouse capacity)
    prior to demand realization `D_t`.

    Steady-state opening parity with L = 1:
    - Opening on-hand at period 200 equals the L=1 post-receipt decision stock (`5,204` units),
      with ZERO opening in-transit pipeline (since L = 0 implies zero in-transit stock).
    """
    # Compute exact L=1 post-receipt opening stock so t=200 decision stock matches L=1,2,3 identically
    eng_probe = Engine(base_case, mode=LOST)
    dec0 = eng_probe.begin_period(int(periods[0]))
    check(len(dec0.pipeline) == 0, "Expected zero residual pipeline after baseline Period 200 receipt")

    case_l0 = replace(
        base_case,
        initial=State(
            period=int(periods[0]),
            on_hand=dec0.on_hand,
            backorders=dec0.backorders,
            pipeline=(),
        ),
    )

    opt_cfg = OptimizationConfig(
        policy_id=policy_id,
        horizon=horizon,
        fulfillment_mode=LOST,
        gamma=gamma,
        deviation_scale=kappa,
        solver=solver_cfg,
    )
    keys = case_l0.keys
    index = {k: j for j, k in enumerate(keys)}
    terminal = Terminal()
    state = case_l0.initial
    ledger: list[PeriodResult] = []
    seen_ids: set[str] = set()

    t0 = perf_counter()
    max_bal = max_acc = max_bud = max_cap = 0.0
    tot_sched = tot_recv = tot_def = tot_ord = 0.0
    tot_extra_pen = 0.0
    opt_steps = 0

    # Dummy read-only state holder exposing the exact interface expected by `build_context`
    class _CtxAdapter:
        def __init__(self) -> None:
            self.case = case_l0
            self.mode = LOST
            self.phase = "decision"
            self.resource = case_l0.resources[0]
            self._s = state

        def get_state(self) -> State:
            return self._s

    adapter = _CtxAdapter()

    for step_idx, t in enumerate(periods):
        res_t = case_l0.resources[step_idx]
        check(res_t.period_id == int(t), f"resource period mismatch at {t}")
        opening = state
        adapter.resource = res_t
        adapter._s = opening

        # Non-anticipative online context strictly from [t-24, t-1]
        ctx: DecisionContext = build_context(history, adapter)
        prob = build_milp_input_from_context(ctx, opt_cfg)
        lt_zero = (0,) * len(keys)
        if policy_id == "B4":
            sol = solve_deterministic_milp(prob, solver_cfg, lead_times_override=lt_zero)
        else:
            sol = solve_robust_milp(prob, gamma, solver_cfg, lead_times_override=lt_zero)
        if sol.diagnostics.status_name == "OPTIMAL":
            opt_steps += 1

        # Validate & submit orders (integral, MOQ, pack multiple, weekly variable budget)
        plan = sol.first_period_orders
        quantities = tuple(
            p.quantity(plan.get(p.sku_id, 0), True) for p in case_l0.products
        )
        spend = fsum(p.purchase_cost * q for p, q in zip(case_l0.products, quantities, strict=True))
        check(spend <= res_t.purchasing_budget + EPS, f"L=0 budget exceeded: {spend}")

        submitted = tuple(
            Order(f"p{t}/{p.sku_id}", p.sku_id, int(t), int(t), q, q)
            for p, q in zip(case_l0.products, quantities, strict=True)
            if q > 0
        )
        check(not any(o.order_id in seen_ids for o in submitted), "duplicate L=0 order_id")
        seen_ids.update(o.order_id for o in submitted)

        # Instant arrival at period t subject to Phase 2 FIFO hard warehouse capacity cap
        pre_recv = replace(opening, pipeline=opening.pipeline + submitted)
        post_recv, events, due, old_bo = receive(
            pre_recv, case_l0.products, index, res_t.warehouse_capacity
        )

        # Realized demand revelation strictly from sealed validation window
        realized = validation_demand_only(history, int(t))
        accepted = dict.fromkeys(keys, 0.0)
        deferred = dict.fromkeys(keys, 0.0)
        for ev in events:
            accepted[ev.order.sku_id] += ev.received
            deferred[ev.order.sku_id] += ev.deferred

        init_pipe = opening.transit(keys)
        rem_pipe = post_recv.transit(keys)
        rows: list[Flow] = []
        for i, p in enumerate(case_l0.products):
            d = p.quantity(realized[p.sku_id])
            fill = min(d, post_recv.on_hand[i])
            lost = d - fill
            oh_close = post_recv.on_hand[i] - fill
            rows.append(
                Flow(
                    p.sku_id,
                    opening.on_hand[i],
                    init_pipe[i],
                    opening.backorders[i],
                    due[i],
                    accepted[p.sku_id],
                    deferred[p.sku_id],
                    old_bo[i],
                    opening.on_hand[i] + init_pipe[i] - opening.backorders[i],
                    quantities[i],
                    d,
                    fill,
                    lost,
                    0,
                    oh_close,
                    rem_pipe[i],
                    0,
                    oh_close + rem_pipe[i],
                )
            )

        closing = State(
            int(t) + 1,
            tuple(r.closing_on_hand for r in rows),
            tuple(r.closing_backorders for r in rows),
            post_recv.pipeline,
        )
        flows = tuple(rows)
        money = account(case_l0.products, flows, LOST)

        # Independent L=0 conservation, lot, resource, and dual-path accounting audit
        bal_err = 0.0
        post_vol = 0.0
        close_vol = 0.0
        gross_m = 0.0
        for i, (p, x) in enumerate(zip(case_l0.products, flows, strict=True)):
            bal_err = max(
                bal_err,
                abs(x.closing_on_hand - (x.opening_on_hand + x.received_quantity - x.immediate_fulfillment)),
                abs(x.closing_pipeline - (x.opening_pipeline + x.ordered_quantity - x.received_quantity)),
                abs(x.new_demand - (x.immediate_fulfillment + x.lost_sales)),
            )
            post_vol += p.unit_volume * (x.opening_on_hand + x.received_quantity)
            close_vol += p.unit_volume * x.closing_on_hand
            gross_m += (p.selling_price_reference - p.purchase_cost) * x.immediate_fulfillment
        buy_v = fsum(p.purchase_cost * x.ordered_quantity for p, x in zip(case_l0.products, flows, strict=True))
        fix_v = fsum(p.fixed_order_cost for p, x in zip(case_l0.products, flows, strict=True) if x.ordered_quantity > 0)
        hold_v = fsum(p.holding_cost * x.closing_on_hand for p, x in zip(case_l0.products, flows, strict=True))
        ext_v = fsum(p.lost_sales_penalty * x.lost_sales for p, x in zip(case_l0.products, flows, strict=True))
        alt_profit = gross_m - fix_v - hold_v - ext_v
        acc_err = max(
            abs(money.variable_procurement_cost - buy_v),
            abs(money.fixed_order_cost - fix_v),
            abs(money.holding_cost - hold_v),
            abs(money.additional_lost_sales_penalty - ext_v),
            abs(money.realized_gross_margin - gross_m),
            abs(money.economic_profit - alt_profit),
        )
        cap_viol = max(0.0, max(post_vol, close_vol) - res_t.warehouse_capacity)
        bud_viol = max(0.0, buy_v - res_t.purchasing_budget)
        audit = Audit(bal_err, acc_err, cap_viol, bud_viol, post_vol, close_vol, alt_profit)
        check(
            audit.balance_error == 0.0
            and audit.budget_violation == 0.0
            and audit.capacity_violation == 0.0
            and audit.accounting_error <= MONEY_EPS,
            f"L=0 audit violation at period {t}: {audit}",
        )
        max_bal = max(max_bal, float(audit.balance_error))
        max_acc = max(max_acc, float(audit.accounting_error))
        max_bud = max(max_bud, float(audit.budget_violation))
        max_cap = max(max_cap, float(audit.capacity_violation))
        tot_sched += fsum(f.scheduled_arrivals for f in flows)
        tot_recv += fsum(f.received_quantity for f in flows)
        tot_def += fsum(f.deferred_quantity for f in flows)
        tot_ord += fsum(f.ordered_quantity for f in flows)
        tot_extra_pen += float(money.additional_lost_sales_penalty)

        ledger.append(
            PeriodResult(res_t, opening, post_recv, closing, events, submitted, flows, money, audit)
        )
        state = closing

    wall_s = perf_counter() - t0
    kpi: dict[str, Any] = summarize(case_l0, tuple(ledger), terminal)

    econ_prof = float(kpi["economic_profit"])
    term_prof = float(kpi["terminal_adjusted_economic_profit"])
    proc_spend = float(kpi["procurement_spending"])
    fix_cost = float(kpi["fixed_order_cost"])
    hold_cost = float(kpi["holding_cost"])

    return RolloutAuditSummary(
        policy_id=policy_id,
        gamma=float(gamma),
        kappa=float(kappa),
        periods=len(periods),
        economic_profit=econ_prof,
        terminal_adjusted_economic_profit=term_prof,
        sales_revenue=float(kpi["sales_revenue"]),
        cost_of_goods_sold=float(kpi["cost_of_goods_sold"]),
        realized_gross_margin=float(kpi["realized_gross_margin"]),
        procurement_spending=proc_spend,
        fixed_order_cost=fix_cost,
        holding_cost=hold_cost,
        additional_lost_sales_penalty=tot_extra_pen,
        economic_profit_ex_extra_penalty=term_prof + tot_extra_pen,
        total_operating_cost_cash=proc_spend + fix_cost + hold_cost,
        non_cogs_operating_cost=fix_cost + hold_cost,
        micro_immediate_fill_rate=float(kpi["micro_immediate_fill_rate"]),
        macro_immediate_fill_rate=float(kpi["macro_immediate_fill_rate"]),
        lost_sales_quantity=int(kpi["lost_sales_quantity"]),
        total_ordered_quantity=tot_ord,
        total_received_quantity=tot_recv,
        total_deferred_quantity=tot_def,
        deferred_receipt_rate=(tot_def / tot_sched) if tot_sched > 0 else 0.0,
        budget_utilization=float(kpi["budget_utilization"]),
        capacity_utilization=float(kpi["capacity_utilization"]),
        closing_capacity_utilization=float(kpi["closing_capacity_utilization"]),
        order_frequency=float(kpi["order_frequency"]),
        average_on_hand_inventory=float(kpi["average_on_hand_inventory"]),
        all_optimal=(opt_steps == len(periods)),
        optimal_steps=opt_steps,
        max_balance_error=max_bal,
        max_accounting_error=max_acc,
        max_budget_violation=max_bud,
        max_capacity_violation=max_cap,
        wall_seconds=wall_s,
        sku_breakdown=_aggregate_sku_breakdown(case_l0, tuple(ledger)),
    )
