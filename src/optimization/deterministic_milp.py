"""B4 Deterministic MILP solver and SimplifiedLotSizing degenerate verification bridge."""

from __future__ import annotations

from contextlib import contextmanager
from math import floor, fsum, isfinite
from time import perf_counter
from typing import Iterator

import gurobipy as gp
from gurobipy import GRB

from src.simulation.accounting import Terminal
from src.simulation.offline_contracts import SimplifiedLotSizing
from src.simulation.state import LOST, Product
from .contracts import MILPProblemInput, MILPSolution, SolveDiagnostics, SolverConfig

STATUS_NAMES = {
    GRB.OPTIMAL: "OPTIMAL",
    GRB.INFEASIBLE: "INFEASIBLE",
    GRB.INF_OR_UNBD: "INF_OR_UNBD",
    GRB.UNBOUNDED: "UNBOUNDED",
    GRB.TIME_LIMIT: "TIME_LIMIT",
    GRB.SUBOPTIMAL: "SUBOPTIMAL",
    GRB.NUMERIC: "NUMERIC",
}


@contextmanager
def silent_gurobi_env(solver_cfg: SolverConfig) -> Iterator[gp.Env]:
    """Create a quiet local Gurobi environment without printing any license information."""
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", solver_cfg.output_flag)
    env.start()
    try:
        yield env
    finally:
        env.dispose()


def configure_model(model: gp.Model, solver_cfg: SolverConfig) -> None:
    """Apply uniform reproducible solver settings."""
    model.setParam("OutputFlag", solver_cfg.output_flag)
    model.setParam("MIPGap", solver_cfg.mip_gap)
    model.setParam("TimeLimit", solver_cfg.time_limit_seconds)
    model.setParam("Threads", solver_cfg.threads)
    model.setParam("Seed", solver_cfg.seed)
    model.setParam("FeasibilityTol", solver_cfg.feasibility_tol)
    model.setParam("IntFeasTol", solver_cfg.int_feas_tol)
    model.setParam("OptimalityTol", solver_cfg.optimality_tol)


def _compute_order_upper_bound(
    problem: MILPProblemInput,
    i: int,
    tau: int,
    lead_time: int,
) -> float:
    """Compute a valid, tight Big-M upper bound for q_{i, tau} without cutting off any optimum."""
    p = problem.products[i]
    budget = problem.purchasing_budget[tau]
    arr_tau = tau + lead_time

    # Orders arriving strictly after the horizon earn zero margin and incur K >= 0 & write-down >= 0.
    if arr_tau >= problem.horizon:
        return 0.0

    bounds: list[float] = []

    if isfinite(budget) and p.purchase_cost > 0.0:
        b_ub = budget / p.purchase_cost
        if problem.enforce_integrality and not p.is_divisible:
            b_ub = float(floor(b_ub + 1e-12))
        bounds.append(max(0.0, b_ub))

    if not problem.allow_shortage and problem.enforce_terminal_zero:
        rem_d = fsum(problem.nominal_demand[i][arr_tau:])
        bounds.append(rem_d)
    else:
        # Tight exact bound: at most remaining worst-case demand from arrival onward + initial backlog,
        # lifted to MOQ (if MOQ > remaining demand, ordering 1 MOQ batch might still beat lost sales).
        rem_max_d = problem.initial_backorders[i] + fsum(
            problem.nominal_demand[i][s] + problem.deviation_half_width[i][s]
            for s in range(arr_tau, problem.horizon)
        )
        moq = float(p.minimum_order_quantity) if problem.enforce_moq_and_pack else 0.0
        demand_ub = max(rem_max_d, moq)
        if problem.enforce_integrality and not p.is_divisible:
            from math import ceil

            mult = float(p.order_multiple) if (problem.enforce_moq_and_pack and p.order_multiple > 0) else 1.0
            demand_ub = float(ceil(demand_ub / mult - 1e-12)) * mult
        bounds.append(demand_ub)

    ub = min(bounds) if bounds else 1e6
    if problem.enforce_moq_and_pack and p.order_multiple > 0.0 and problem.enforce_integrality and not p.is_divisible:
        mult = float(p.order_multiple)
        ub = float(floor(ub / mult + 1e-12)) * mult
    return max(0.0, ub)


def _extract_first_period_orders(
    problem: MILPProblemInput,
    q_vals: list[list[float]],
) -> dict[str, int | float]:
    """Convert period-0 order quantities into exact Engine-legal types."""
    out: dict[str, int | float] = {}
    for i, sku in enumerate(problem.sku_ids):
        p = problem.products[i]
        raw = q_vals[i][0]
        if raw <= 1e-7:
            val: int | float = 0 if not p.is_divisible else 0.0
        elif not p.is_divisible and problem.enforce_integrality:
            val = int(round(raw))
        else:
            val = float(raw)
        if val > 0:
            out[sku] = val
    return out


def build_base_model(
    env: gp.Env,
    problem: MILPProblemInput,
    model_name: str,
    lead_times: tuple[int, ...] | None = None,
) -> tuple[gp.Model, dict]:
    """Build core deterministic inventory, resource, MOQ, pack, and accounting structure.

    Shared between B4 (deterministic) and B5 (robust) so gamma=0 degeneration is exact by design.
    """
    m = gp.Model(model_name, env=env)
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    l_vec = (
        lead_times
        if lead_times is not None
        else tuple(int(p.lead_time) for p in problem.products)
    )

    q: dict[tuple[int, int], gp.Var] = {}
    y: dict[tuple[int, int], gp.Var] = {}
    on_hand: dict[tuple[int, int], gp.Var] = {}
    shortage: dict[tuple[int, int], gp.Var] = {}  # lost_sales (LOST) or backorders (BACK)
    cap_slack: dict[int, gp.Var] = {}

    for i in range(n_skus):
        p = problem.products[i]
        li = l_vec[i]
        for tau in range(h):
            ub = _compute_order_upper_bound(problem, i, tau, li)
            moq = float(p.minimum_order_quantity) if problem.enforce_moq_and_pack else 0.0
            can_order = (ub >= moq - 1e-12) and (ub > 0.0)
            y_ub = 1.0 if can_order else 0.0

            y[i, tau] = m.addVar(lb=0.0, ub=y_ub, vtype=GRB.BINARY, name=f"y_{i}_{tau}")

            if problem.enforce_integrality and not p.is_divisible:
                if problem.enforce_moq_and_pack and p.order_multiple > 1:
                    mult = float(p.order_multiple)
                    n_ub = floor(ub / mult + 1e-12) if can_order else 0
                    n_var = m.addVar(
                        lb=0.0, ub=float(n_ub), vtype=GRB.INTEGER, name=f"n_{i}_{tau}"
                    )
                    q[i, tau] = m.addVar(
                        lb=0.0, ub=ub if can_order else 0.0, vtype=GRB.CONTINUOUS, name=f"q_{i}_{tau}"
                    )
                    m.addConstr(q[i, tau] == mult * n_var, name=f"pack_{i}_{tau}")
                else:
                    q[i, tau] = m.addVar(
                        lb=0.0, ub=ub if can_order else 0.0, vtype=GRB.INTEGER, name=f"q_{i}_{tau}"
                    )
            else:
                q[i, tau] = m.addVar(
                    lb=0.0, ub=ub if can_order else 0.0, vtype=GRB.CONTINUOUS, name=f"q_{i}_{tau}"
                )

            # MOQ and Big-M linking constraints
            if can_order:
                if moq > 0.0:
                    m.addConstr(q[i, tau] >= moq * y[i, tau], name=f"moq_{i}_{tau}")
                m.addConstr(q[i, tau] <= ub * y[i, tau], name=f"bigm_{i}_{tau}")

            oh_ub = 0.0 if (problem.enforce_terminal_zero and tau == h - 1) else GRB.INFINITY
            on_hand[i, tau] = m.addVar(lb=0.0, ub=oh_ub, vtype=GRB.CONTINUOUS, name=f"H_{i}_{tau}")

            if problem.allow_shortage:
                s_ub = (
                    problem.nominal_demand[i][tau]
                    if problem.fulfillment_mode == LOST
                    else GRB.INFINITY
                )
                shortage[i, tau] = m.addVar(
                    lb=0.0, ub=s_ub, vtype=GRB.CONTINUOUS, name=f"S_{i}_{tau}"
                )
            else:
                shortage[i, tau] = m.addVar(lb=0.0, ub=0.0, vtype=GRB.CONTINUOUS, name=f"S_{i}_{tau}")

    # Arrival expressions a_{i, tau}
    arrivals: dict[tuple[int, int], gp.LinExpr] = {}
    for i in range(n_skus):
        li = l_vec[i]
        for tau in range(h):
            expr = gp.LinExpr(problem.scheduled_pipeline_arrivals[i][tau])
            src_tau = tau - li
            if src_tau >= 0:
                expr += q[i, src_tau]
            arrivals[i, tau] = expr

    # Inventory conservation constraints
    for i in range(n_skus):
        h_init = problem.initial_on_hand[i]
        u_init = problem.initial_backorders[i]
        for tau in range(h):
            d_nom = problem.nominal_demand[i][tau]
            if problem.fulfillment_mode == LOST:
                prev_h = h_init if tau == 0 else on_hand[i, tau - 1]
                m.addConstr(
                    on_hand[i, tau] == prev_h + arrivals[i, tau] - d_nom + shortage[i, tau],
                    name=f"bal_ls_{i}_{tau}",
                )
            else:
                # Backorder: H_tau - U_tau = (H_{tau-1} - U_{tau-1}) + a_tau - d_nom
                prev_net = (h_init - u_init) if tau == 0 else (on_hand[i, tau - 1] - shortage[i, tau - 1])
                m.addConstr(
                    on_hand[i, tau] - shortage[i, tau] == prev_net + arrivals[i, tau] - d_nom,
                    name=f"bal_bo_{i}_{tau}",
                )

    # Shared purchasing budget per period (variable procurement cost ONLY; fixed cost K excluded)
    for tau in range(h):
        bud = problem.purchasing_budget[tau]
        if isfinite(bud):
            m.addConstr(
                gp.quicksum(problem.products[i].purchase_cost * q[i, tau] for i in range(n_skus))
                <= bud,
                name=f"budget_{tau}",
            )

    # Shared warehouse capacity per period
    for tau in range(h):
        cap = problem.warehouse_capacity[tau]
        cap_slack[tau] = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"cap_slack_{tau}")
        if isfinite(cap):
            # End-of-period on-hand capacity (hard up to emergency slack)
            m.addConstr(
                gp.quicksum(problem.products[i].unit_volume * on_hand[i, tau] for i in range(n_skus))
                <= cap + cap_slack[tau],
                name=f"cap_close_{tau}",
            )
            # Pre-demand arrival peak capacity (mirrors Phase 2 FIFO receiving hard cap)
            if problem.enforce_arrival_capacity and tau >= 1:
                m.addConstr(
                    gp.quicksum(
                        problem.products[i].unit_volume * (on_hand[i, tau - 1] + arrivals[i, tau])
                        for i in range(n_skus)
                    )
                    <= cap + cap_slack[tau],
                    name=f"cap_peak_{tau}",
                )
        else:
            cap_slack[tau].ub = 0.0

    # Closing pipeline expressions I_{i, H-1}^{pipe} for terminal write-down accounting
    closing_pipeline: dict[int, gp.LinExpr] = {}
    for i in range(n_skus):
        li = l_vec[i]
        expr = gp.LinExpr(problem.existing_pipeline_beyond_horizon[i])
        for tau in range(h):
            if tau + li >= h:
                expr += q[i, tau]
        closing_pipeline[i] = expr

    handles = dict(
        q=q,
        y=y,
        on_hand=on_hand,
        shortage=shortage,
        cap_slack=cap_slack,
        arrivals=arrivals,
        closing_pipeline=closing_pipeline,
        lead_times=l_vec,
    )
    return m, handles


def _objective_terms(
    problem: MILPProblemInput,
    handles: dict,
    shortage_vars: dict[tuple[int, int], gp.Var],
) -> tuple[gp.LinExpr, gp.LinExpr, gp.LinExpr, gp.LinExpr, gp.LinExpr, gp.LinExpr]:
    """Build exact Phase 2 aligned cost components (fixed, holding, shortage, purchase, terminal, slack)."""
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q = handles["q"]
    y = handles["y"]
    on_hand = handles["on_hand"]
    cap_slack = handles["cap_slack"]
    closing_pipeline = handles["closing_pipeline"]

    fixed_expr = gp.quicksum(
        problem.products[i].fixed_order_cost * y[i, tau]
        for i in range(n_skus)
        for tau in range(h)
    )
    holding_expr = gp.quicksum(
        problem.products[i].holding_cost * on_hand[i, tau]
        for i in range(n_skus)
        for tau in range(h)
    )
    purchase_expr = (
        gp.quicksum(
            problem.products[i].purchase_cost * q[i, tau]
            for i in range(n_skus)
            for tau in range(h)
        )
        if problem.include_purchase_in_objective
        else gp.LinExpr(0.0)
    )

    if problem.use_operating_loss_objective:
        if problem.fulfillment_mode == LOST:
            shortage_expr = gp.quicksum(
                (
                    (problem.products[i].selling_price_reference - problem.products[i].purchase_cost)
                    + problem.products[i].lost_sales_penalty
                )
                * shortage_vars[i, tau]
                for i in range(n_skus)
                for tau in range(h)
            )
            term_bo_expr = gp.LinExpr(0.0)
        else:
            shortage_expr = gp.quicksum(
                problem.products[i].backorder_cost * shortage_vars[i, tau]
                for i in range(n_skus)
                for tau in range(h)
            )
            # Exact Phase 2 backorder terminal adjustment:
            # missed margin m_i * U_{i, H-1} + terminal reserve z_i * U_{i, H-1}
            term_bo_expr = gp.quicksum(
                (
                    (problem.products[i].selling_price_reference - problem.products[i].purchase_cost)
                    + (
                        problem.products[i].purchase_cost + problem.products[i].backorder_cost
                        if problem.terminal.terminal_backorder_reserve is None
                        else problem.terminal.terminal_backorder_reserve
                    )
                )
                * shortage_vars[i, h - 1]
                for i in range(n_skus)
            )

        rho_h = problem.terminal.terminal_on_hand_recovery_rate
        rho_i = problem.terminal.terminal_pipeline_recovery_rate
        term_write_down = gp.quicksum(
            (1.0 - rho_h) * problem.products[i].purchase_cost * on_hand[i, h - 1]
            + (1.0 - rho_i) * problem.products[i].purchase_cost * closing_pipeline[i]
            for i in range(n_skus)
        )
        terminal_expr = term_bo_expr + term_write_down
    else:
        shortage_expr = gp.LinExpr(0.0)
        terminal_expr = gp.LinExpr(0.0)

    slack_expr = gp.quicksum(problem.capacity_slack_penalty * cap_slack[tau] for tau in range(h))
    return fixed_expr, holding_expr, shortage_expr, purchase_expr, terminal_expr, slack_expr


def extract_solution(
    model: gp.Model,
    problem: MILPProblemInput,
    handles: dict,
    shortage_vars: dict[tuple[int, int], gp.Var],
    exprs: tuple[gp.LinExpr, gp.LinExpr, gp.LinExpr, gp.LinExpr, gp.LinExpr, gp.LinExpr],
    model_type: str,
    gamma: float,
    runtime_seconds: float,
) -> MILPSolution:
    """Extract auditable `MILPSolution` and `SolveDiagnostics` from an optimized Gurobi model."""
    status = int(model.Status)
    status_name = STATUS_NAMES.get(status, f"STATUS_{status}")
    if model.SolCount == 0:
        raise RuntimeError(f"{model_type} failed to find a feasible solution (status={status_name})")

    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q = handles["q"]
    y = handles["y"]
    on_hand = handles["on_hand"]
    shortage = handles["shortage"]
    cap_slack = handles["cap_slack"]

    q_vals = [[max(0.0, float(q[i, tau].X)) for tau in range(h)] for i in range(n_skus)]
    y_vals = [[int(round(float(y[i, tau].X))) for tau in range(h)] for i in range(n_skus)]
    oh_vals = [[max(0.0, float(on_hand[i, tau].X)) for tau in range(h)] for i in range(n_skus)]
    sh_vals = [[max(0.0, float(shortage[i, tau].X)) for tau in range(h)] for i in range(n_skus)]
    rsh_vals = [[max(0.0, float(shortage_vars[i, tau].X)) for tau in range(h)] for i in range(n_skus)]
    slk_vals = [max(0.0, float(cap_slack[tau].X)) for tau in range(h)]

    first_orders = _extract_first_period_orders(problem, q_vals)
    first_spend = fsum(
        problem.products[i].purchase_cost * first_orders.get(sku, 0.0)
        for i, sku in enumerate(problem.sku_ids)
    )
    first_fixed = fsum(
        problem.products[i].fixed_order_cost
        for i, sku in enumerate(problem.sku_ids)
        if first_orders.get(sku, 0.0) > 0.0
    )

    fixed_expr, holding_expr, shortage_expr, purchase_expr, terminal_expr, slack_expr = exprs
    obj_val = float(model.ObjVal)
    obj_bound = float(model.ObjBound) if model.IsMIP else obj_val
    mip_gap = float(model.MIPGap) if model.IsMIP else 0.0
    node_count = float(model.NodeCount) if model.IsMIP else 0.0

    diag = SolveDiagnostics(
        model_type=model_type,
        status_code=status,
        status_name=status_name,
        objective_value=obj_val,
        objective_bound=obj_bound,
        mip_gap=mip_gap,
        runtime_seconds=runtime_seconds,
        num_vars=int(model.NumVars),
        num_bin_vars=int(model.NumBinVars),
        num_int_vars=int(model.NumIntVars),
        num_constrs=int(model.NumConstrs),
        node_count=node_count,
        gamma=gamma,
    )

    return MILPSolution(
        sku_ids=problem.sku_ids,
        horizon=h,
        fulfillment_mode=problem.fulfillment_mode,
        gamma=gamma,
        diagnostics=diag,
        order_quantities=tuple(tuple(row) for row in q_vals),
        order_indicators=tuple(tuple(row) for row in y_vals),
        on_hand_trajectory=tuple(tuple(row) for row in oh_vals),
        shortage_trajectory=tuple(tuple(row) for row in sh_vals),
        robust_shortage_trajectory=tuple(tuple(row) for row in rsh_vals),
        capacity_slack=tuple(slk_vals),
        first_period_orders=first_orders,
        first_period_spending=first_spend,
        first_period_fixed_cost=first_fixed,
        total_horizon_fixed_cost=float(fixed_expr.getValue()),
        total_horizon_holding_cost=float(holding_expr.getValue()),
        total_horizon_shortage_cost=float(shortage_expr.getValue()),
        total_horizon_purchase_cost=float(purchase_expr.getValue()),
        terminal_adjustment_cost=float(terminal_expr.getValue()),
        capacity_slack_cost=float(slack_expr.getValue()),
    )


def solve_deterministic_milp(
    problem: MILPProblemInput,
    solver_cfg: SolverConfig = SolverConfig(),
    *,
    lead_times_override: tuple[int, ...] | None = None,
) -> MILPSolution:
    """Solve B4 Deterministic Multi-SKU Multi-Period MILP via Gurobi."""
    t0 = perf_counter()
    with silent_gurobi_env(solver_cfg) as env:
        model, handles = build_base_model(env, problem, "B4_Deterministic_MILP", lead_times_override)
        configure_model(model, solver_cfg)
        exprs = _objective_terms(problem, handles, handles["shortage"])
        model.setObjective(
            exprs[0] + exprs[1] + exprs[2] + exprs[3] + exprs[4] + exprs[5],
            GRB.MINIMIZE,
        )
        model.optimize()
        elapsed = perf_counter() - t0
        return extract_solution(
            model,
            problem,
            handles,
            handles["shortage"],
            exprs,
            model_type="B4_Deterministic_MILP",
            gamma=0.0,
            runtime_seconds=elapsed,
        )


def solve_simplified_lot_sizing_milp(
    spec: SimplifiedLotSizing,
    solver_cfg: SolverConfig | None = None,
) -> MILPSolution:
    """Degenerate B4 MILP to the exact Phase 3C SimplifiedLotSizing contract for WW Oracle verification.

    Single SKU, L=0, I_0=I_T=0, no shortage, no shared budget/capacity/MOQ/pack/integrality.
    Uses the exact same `solve_deterministic_milp` builder with tight zero-gap solver settings.
    """
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
    )
    t_len = len(spec.demand)
    # Product requires positive purchase_cost and selling_price_reference; handle c=0 cleanly
    p_cost = spec.purchase_cost if spec.purchase_cost > 0.0 else 1.0
    prod = Product(
        sku_id="ORACLE_SKU",
        purchase_cost=p_cost,
        selling_price_reference=p_cost + 1.0,
        holding_cost=spec.holding_cost,
        backorder_cost=0.0,
        lost_sales_penalty=0.0,
        fixed_order_cost=spec.fixed_order_cost,
        minimum_order_quantity=0.0,
        order_multiple=1.0,
        lead_time=1,  # overridden to 0 via lead_times_override
        unit_volume=1.0,
        is_divisible=True,
    )
    prob = MILPProblemInput(
        sku_ids=("ORACLE_SKU",),
        products=(prod,),
        horizon=t_len,
        nominal_demand=(spec.demand,),
        deviation_half_width=((0.0,) * t_len,),
        initial_on_hand=(0.0,),
        initial_backorders=(0.0,),
        scheduled_pipeline_arrivals=((0.0,) * t_len,),
        existing_pipeline_beyond_horizon=(0.0,),
        purchasing_budget=(float("inf"),) * t_len,
        warehouse_capacity=(float("inf"),) * t_len,
        fulfillment_mode=LOST,
        terminal=Terminal(1.0, 1.0, None),
        allow_shortage=False,
        enforce_terminal_zero=True,
        enforce_moq_and_pack=False,
        enforce_integrality=False,
        enforce_arrival_capacity=False,
        include_purchase_in_objective=(spec.include_purchase and spec.purchase_cost > 0.0),
        use_operating_loss_objective=False,
    )
    return solve_deterministic_milp(prob, cfg, lead_times_override=(0,))
