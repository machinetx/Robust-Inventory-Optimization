"""Exact Conservatism Gap analysis for Bertsimas-Sim Robust Inventory Optimization.

Quantifies the exact gap between:
  1. Nominal cost:                    C_nom(q*)   = K(y*) + sum_{i,t} f_{i,t}(0; q*)
  2. Joint worst-case cost:           C_joint(q*) = K(y*) + max_{z in U} sum_{i,t} f_{i,t}(z; q*)
  3. Per-constraint independent bound: C_indep(q*) = K(y*) + sum_{i,t} max_{z in U} f_{i,t}(z; q*)
  4. B5 LP-dual robust counterpart:   J_B5(q*)    (cumulative robust counterpart objective)

Guarantees mathematically:
    C_indep(q*) >= C_joint(q*) >= C_nom(q*)
with exact global optimality via MILP complementarity representation of inventory
transitions (supporting both Lost Sales non-linear reset and Backorder trajectories,
under either per-SKU temporal budget U_sku(Gamma) or cross-SKU global budget U_global(Gamma)).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum

import gurobipy as gp
from gurobipy import GRB

from src.optimization.contracts import MILPProblemInput, MILPSolution, SolverConfig
from src.optimization.deterministic_milp import configure_model, silent_gurobi_env
from src.simulation.state import LOST, check, scalar


@dataclass(frozen=True, slots=True)
class ConservatismEvaluation:
    """Exact conservatism gap metrics for a fixed ordering plan q*."""

    uncertainty_scope: str  # "per_sku_temporal" or "cross_sku_global"
    uncertainty_sign: str  # "symmetric" ([-1,1]) or "upside_only" ([0,1])
    fulfillment_mode: str
    gamma: float
    fixed_order_cost: float
    nominal_variable_cost: float
    nominal_total_cost: float
    joint_worst_variable_cost: float
    joint_worst_total_cost: float
    independent_worst_variable_cost: float
    independent_worst_total_cost: float
    b5_dual_objective: float
    conservatism_gap: float  # C_indep - C_joint >= 0
    conservatism_gap_ratio_vs_joint: float  # (C_indep - C_joint) / max(C_joint, 1e-9)
    conservatism_gap_ratio_vs_var: float  # (C_indep - C_joint) / max(joint_var, 1e-9)
    b5_vs_joint_gap: float  # J_B5 - C_joint
    extra_conservatism_vs_nominal: float  # C_joint - C_nom >= 0
    inequality_holds: bool  # C_indep >= C_joint >= C_nom within 1e-7
    joint_worst_z: tuple[tuple[float, ...], ...]  # (n_skus, horizon)


def _shortage_unit_cost(problem: MILPProblemInput, i: int, tau: int) -> float:
    p = problem.products[i]
    if problem.fulfillment_mode == LOST:
        return (p.selling_price_reference - p.purchase_cost) + p.lost_sales_penalty
    base = p.backorder_cost
    if tau == problem.horizon - 1:
        z_term = (
            p.purchase_cost + p.backorder_cost
            if problem.terminal.terminal_backorder_reserve is None
            else problem.terminal.terminal_backorder_reserve
        )
        base += (p.selling_price_reference - p.purchase_cost) + z_term
    return base


def _fixed_arrivals(
    problem: MILPProblemInput,
    order_quantities: tuple[tuple[float, ...], ...],
    lead_times: tuple[int, ...] | None = None,
) -> tuple[tuple[float, ...], ...]:
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    l_vec = lead_times if lead_times is not None else tuple(int(p.lead_time) for p in problem.products)
    arr: list[tuple[float, ...]] = []
    for i in range(n_skus):
        li = l_vec[i]
        row = []
        for tau in range(h):
            val = float(problem.scheduled_pipeline_arrivals[i][tau])
            if tau - li >= 0:
                val += float(order_quantities[i][tau - li])
            row.append(val)
        arr.append(tuple(row))
    return tuple(arr)


def _fixed_order_cost(
    problem: MILPProblemInput,
    order_quantities: tuple[tuple[float, ...], ...],
) -> float:
    return fsum(
        problem.products[i].fixed_order_cost
        for i in range(len(problem.sku_ids))
        for tau in range(problem.horizon)
        if order_quantities[i][tau] > 1e-7
    )


def simulate_trajectory_cost(
    problem: MILPProblemInput,
    order_quantities: tuple[tuple[float, ...], ...],
    realized_demands: tuple[tuple[float, ...], ...],
    *,
    lead_times: tuple[int, ...] | None = None,
) -> tuple[float, float, tuple[tuple[float, ...], ...]]:
    """Exactly evaluate period-by-period cost f_{i,t}(d) for fixed q* and realized demand d.

    Returns (fixed_cost, variable_operating_cost, cost_matrix[i][tau]).
    """
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    arr = _fixed_arrivals(problem, order_quantities, lead_times)
    k_cost = _fixed_order_cost(problem, order_quantities)
    rho_h = problem.terminal.terminal_on_hand_recovery_rate

    cost_mat: list[tuple[float, ...]] = []
    var_total = 0.0

    for i in range(n_skus):
        p = problem.products[i]
        oh = float(problem.initial_on_hand[i])
        bo = float(problem.initial_backorders[i])
        row: list[float] = []
        for tau in range(h):
            d = float(realized_demands[i][tau])
            avail = oh + arr[i][tau]
            if problem.fulfillment_mode == LOST:
                fill = min(d, avail)
                oh = avail - fill
                short = d - fill
            else:
                net = (oh - bo) + arr[i][tau] - d
                oh = max(0.0, net)
                bo = max(0.0, -net)
                short = bo
            c_tau = p.holding_cost * oh + _shortage_unit_cost(problem, i, tau) * short
            if tau == h - 1 and rho_h < 1.0:
                c_tau += (1.0 - rho_h) * p.purchase_cost * oh
            row.append(c_tau)
            var_total += c_tau
        cost_mat.append(tuple(row))

    return k_cost, var_total, tuple(cost_mat)


def _solve_single_sku_adversary(
    env: gp.Env,
    problem: MILPProblemInput,
    arrivals_i: tuple[float, ...],
    i: int,
    gamma: float,
    *,
    target_tau: int | None,
    symmetric: bool,
    solver_cfg: SolverConfig,
) -> tuple[float, tuple[float, ...]]:
    """Exact adversarial MILP for SKU i: max_{z_i in U_i(Gamma)} sum_t f_{i,t}(z_i) (or single tau).

    Uses exact big-M complementarity with H binary variables (H <= 8 -> solves in ~1-2 ms).
    """
    h = problem.horizon
    p = problem.products[i]
    d_bar = problem.nominal_demand[i]
    d_hat = problem.deviation_half_width[i]
    h0 = float(problem.initial_on_hand[i])
    u0 = float(problem.initial_backorders[i])
    rho_h = problem.terminal.terminal_on_hand_recovery_rate

    m = gp.Model(f"adv_sku_{i}_{target_tau}", env=env)
    configure_model(m, solver_cfg)

    z_pos = [m.addVar(lb=0.0, ub=1.0, name=f"zp_{s}") for s in range(h)]
    if symmetric:
        z_neg = []
        for s in range(h):
            # Enforce non-negative perturbed demand: d_bar - d_hat * z_neg >= 0
            ub_neg = min(1.0, d_bar[s] / d_hat[s]) if d_hat[s] > 1e-12 else 0.0
            z_neg.append(m.addVar(lb=0.0, ub=ub_neg, name=f"zn_{s}"))
            m.addConstr(z_pos[s] + z_neg[s] <= 1.0, name=f"zabs_{s}")
        m.addConstr(
            gp.quicksum(z_pos[s] + z_neg[s] for s in range(h)) <= gamma,
            name="budget",
        )
    else:
        z_neg = [None] * h
        m.addConstr(gp.quicksum(z_pos[s] for s in range(h)) <= gamma, name="budget")

    # Tight safe upper bounds for complementarity big-M
    max_supply = h0 + fsum(arrivals_i)
    max_demand = u0 + fsum(d_bar[s] + d_hat[s] for s in range(h))
    big_m_h = max(1.0, max_supply + 10.0)
    big_m_s = max(1.0, max_demand + 10.0)

    oh = [m.addVar(lb=0.0, ub=big_m_h, name=f"H_{s}") for s in range(h)]
    sh = [m.addVar(lb=0.0, ub=big_m_s, name=f"S_{s}") for s in range(h)]
    om = [m.addVar(vtype=GRB.BINARY, name=f"om_{s}") for s in range(h)]

    for tau in range(h):
        d_expr = d_bar[tau] + d_hat[tau] * z_pos[tau]
        if symmetric:
            d_expr = d_expr - d_hat[tau] * z_neg[tau]

        if problem.fulfillment_mode == LOST:
            prev_h = h0 if tau == 0 else oh[tau - 1]
            m.addConstr(oh[tau] - sh[tau] == prev_h + arrivals_i[tau] - d_expr, name=f"bal_{tau}")
        else:
            prev_net = (h0 - u0) if tau == 0 else (oh[tau - 1] - sh[tau - 1])
            m.addConstr(oh[tau] - sh[tau] == prev_net + arrivals_i[tau] - d_expr, name=f"bal_{tau}")

        m.addConstr(oh[tau] <= big_m_h * (1.0 - om[tau]), name=f"cmpl_h_{tau}")
        m.addConstr(sh[tau] <= big_m_s * om[tau], name=f"cmpl_s_{tau}")

    def period_cost(tau: int) -> gp.LinExpr:
        c_h = p.holding_cost + ((1.0 - rho_h) * p.purchase_cost if tau == h - 1 else 0.0)
        c_s = _shortage_unit_cost(problem, i, tau)
        return c_h * oh[tau] + c_s * sh[tau]

    if target_tau is None:
        obj = gp.quicksum(period_cost(tau) for tau in range(h))
    else:
        obj = period_cost(target_tau)

    m.setObjective(obj, GRB.MAXIMIZE)
    m.optimize()
    check(m.Status == GRB.OPTIMAL, f"Adversary MILP not optimal (status={m.Status})")

    z_sol = tuple(
        float(z_pos[s].X - (z_neg[s].X if symmetric else 0.0)) for s in range(h)
    )
    return float(m.ObjVal), z_sol


def evaluate_conservatism_gap_per_sku(
    problem: MILPProblemInput,
    solution: MILPSolution,
    gamma: float,
    *,
    symmetric: bool = True,
    lead_times: tuple[int, ...] | None = None,
    solver_cfg: SolverConfig | None = None,
) -> ConservatismEvaluation:
    """Evaluate exact Conservatism Gap under B5's per-SKU temporal uncertainty set U_sku(Gamma).

    Because U_sku(Gamma) = prod_i U_i(Gamma) is SKU-separable:
    - C_joint(q*) = K(y*) + sum_i max_{z_i in U_i(Gamma)} sum_t f_{i,t}(z_i; q*)
    - C_indep(q*) = K(y*) + sum_i sum_t max_{z_i in U_i(Gamma)} f_{i,t}(z_i; q*)
    """
    scalar(gamma, "gamma")
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=20.0, threads=1, seed=42)
    )
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q_mat = solution.order_quantities
    arr = _fixed_arrivals(problem, q_mat, lead_times)

    k_cost, nom_var, _ = simulate_trajectory_cost(
        problem, q_mat, problem.nominal_demand, lead_times=lead_times
    )
    nom_total = k_cost + nom_var

    joint_var = 0.0
    indep_var = 0.0
    joint_z_rows: list[tuple[float, ...]] = []

    with silent_gurobi_env(cfg) as env:
        for i in range(n_skus):
            j_val, z_i = _solve_single_sku_adversary(
                env,
                problem,
                arr[i],
                i,
                gamma,
                target_tau=None,
                symmetric=symmetric,
                solver_cfg=cfg,
            )
            joint_var += j_val
            joint_z_rows.append(z_i)

            for tau in range(h):
                t_val, _ = _solve_single_sku_adversary(
                    env,
                    problem,
                    arr[i],
                    i,
                    gamma,
                    target_tau=tau,
                    symmetric=symmetric,
                    solver_cfg=cfg,
                )
                indep_var += t_val

    joint_total = k_cost + joint_var
    indep_total = k_cost + indep_var
    gap = indep_total - joint_total
    tol = 1e-6
    ineq_ok = (indep_total + tol >= joint_total) and (joint_total + tol >= nom_total)

    return ConservatismEvaluation(
        uncertainty_scope="per_sku_temporal",
        uncertainty_sign="symmetric" if symmetric else "upside_only",
        fulfillment_mode=problem.fulfillment_mode,
        gamma=float(gamma),
        fixed_order_cost=k_cost,
        nominal_variable_cost=nom_var,
        nominal_total_cost=nom_total,
        joint_worst_variable_cost=joint_var,
        joint_worst_total_cost=joint_total,
        independent_worst_variable_cost=indep_var,
        independent_worst_total_cost=indep_total,
        b5_dual_objective=float(solution.diagnostics.objective_value),
        conservatism_gap=max(0.0, gap) if abs(gap) <= tol else gap,
        conservatism_gap_ratio_vs_joint=gap / max(joint_total, 1e-9),
        conservatism_gap_ratio_vs_var=gap / max(joint_var, 1e-9),
        b5_vs_joint_gap=float(solution.diagnostics.objective_value) - joint_total,
        extra_conservatism_vs_nominal=joint_total - nom_total,
        inequality_holds=ineq_ok,
        joint_worst_z=tuple(joint_z_rows),
    )


def evaluate_conservatism_gap_cross_sku(
    problem: MILPProblemInput,
    solution: MILPSolution,
    gamma_global: float,
    *,
    symmetric: bool = True,
    lead_times: tuple[int, ...] | None = None,
    solver_cfg: SolverConfig | None = None,
) -> ConservatismEvaluation:
    """Evaluate exact Conservatism Gap under a Cross-SKU Global Budget U_global(Gamma_tot).

    U_global(Gamma_tot) = { z in [-1, 1]^{|I|xH} : sum_{i,s} |z_{i,s}| <= Gamma_tot }.
    - C_indep(q*) = K(y*) + sum_{i,t} max_{z in U_global} f_{i,t}(z; q*)
      (note: for a single (i,t), all budget Gamma_tot can concentrate on SKU i!)
    - C_joint(q*) = K(y*) + max_{z in U_global} sum_{i,t} f_{i,t}(z; q*)
      (the adversary must split Gamma_tot across all SKUs and periods simultaneously!)
    """
    scalar(gamma_global, "gamma_global")
    cfg = (
        solver_cfg
        if solver_cfg is not None
        else SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=4, seed=42)
    )
    n_skus = len(problem.sku_ids)
    h = problem.horizon
    q_mat = solution.order_quantities
    arr = _fixed_arrivals(problem, q_mat, lead_times)
    rho_h = problem.terminal.terminal_on_hand_recovery_rate

    k_cost, nom_var, _ = simulate_trajectory_cost(
        problem, q_mat, problem.nominal_demand, lead_times=lead_times
    )
    nom_total = k_cost + nom_var

    with silent_gurobi_env(cfg) as env:
        # 1. Per-(i, tau) independent worst-case (SKU i can use up to min(H, gamma_global))
        eff_sku_gamma = min(float(h), float(gamma_global))
        indep_var = 0.0
        for i in range(n_skus):
            for tau in range(h):
                t_val, _ = _solve_single_sku_adversary(
                    env,
                    problem,
                    arr[i],
                    i,
                    eff_sku_gamma,
                    target_tau=tau,
                    symmetric=symmetric,
                    solver_cfg=cfg,
                )
                indep_var += t_val

        # 2. Joint cross-SKU adversary MILP
        m = gp.Model("adv_cross_sku_joint", env=env)
        configure_model(m, cfg)

        z_pos: dict[tuple[int, int], gp.Var] = {}
        z_neg: dict[tuple[int, int], gp.Var] = {}
        oh: dict[tuple[int, int], gp.Var] = {}
        sh: dict[tuple[int, int], gp.Var] = {}
        om: dict[tuple[int, int], gp.Var] = {}
        obj_terms = []
        budget_terms = []

        for i in range(n_skus):
            p = problem.products[i]
            d_bar = problem.nominal_demand[i]
            d_hat = problem.deviation_half_width[i]
            h0 = float(problem.initial_on_hand[i])
            u0 = float(problem.initial_backorders[i])
            big_m_h = max(1.0, h0 + fsum(arr[i]) + 10.0)
            big_m_s = max(1.0, u0 + fsum(d_bar[s] + d_hat[s] for s in range(h)) + 10.0)

            for tau in range(h):
                z_pos[i, tau] = m.addVar(lb=0.0, ub=1.0, name=f"zp_{i}_{tau}")
                if symmetric:
                    ub_neg = min(1.0, d_bar[tau] / d_hat[tau]) if d_hat[tau] > 1e-12 else 0.0
                    z_neg[i, tau] = m.addVar(lb=0.0, ub=ub_neg, name=f"zn_{i}_{tau}")
                    m.addConstr(z_pos[i, tau] + z_neg[i, tau] <= 1.0, name=f"zabs_{i}_{tau}")
                    budget_terms.append(z_pos[i, tau] + z_neg[i, tau])
                    d_expr = d_bar[tau] + d_hat[tau] * z_pos[i, tau] - d_hat[tau] * z_neg[i, tau]
                else:
                    budget_terms.append(z_pos[i, tau])
                    d_expr = d_bar[tau] + d_hat[tau] * z_pos[i, tau]

                oh[i, tau] = m.addVar(lb=0.0, ub=big_m_h, name=f"H_{i}_{tau}")
                sh[i, tau] = m.addVar(lb=0.0, ub=big_m_s, name=f"S_{i}_{tau}")
                om[i, tau] = m.addVar(vtype=GRB.BINARY, name=f"om_{i}_{tau}")

                if problem.fulfillment_mode == LOST:
                    prev_h = h0 if tau == 0 else oh[i, tau - 1]
                    m.addConstr(
                        oh[i, tau] - sh[i, tau] == prev_h + arr[i][tau] - d_expr,
                        name=f"bal_{i}_{tau}",
                    )
                else:
                    prev_net = (h0 - u0) if tau == 0 else (oh[i, tau - 1] - sh[i, tau - 1])
                    m.addConstr(
                        oh[i, tau] - sh[i, tau] == prev_net + arr[i][tau] - d_expr,
                        name=f"bal_{i}_{tau}",
                    )
                m.addConstr(oh[i, tau] <= big_m_h * (1.0 - om[i, tau]), name=f"ch_{i}_{tau}")
                m.addConstr(sh[i, tau] <= big_m_s * om[i, tau], name=f"cs_{i}_{tau}")

                c_h = p.holding_cost + ((1.0 - rho_h) * p.purchase_cost if tau == h - 1 else 0.0)
                c_s = _shortage_unit_cost(problem, i, tau)
                obj_terms.append(c_h * oh[i, tau] + c_s * sh[i, tau])

        m.addConstr(gp.quicksum(budget_terms) <= gamma_global, name="global_budget")
        m.setObjective(gp.quicksum(obj_terms), GRB.MAXIMIZE)
        m.optimize()
        check(m.Status == GRB.OPTIMAL, f"Cross-SKU adversary MILP not optimal (status={m.Status})")

        joint_var = float(m.ObjVal)
        joint_z_rows = tuple(
            tuple(
                float(z_pos[i, tau].X - (z_neg[i, tau].X if symmetric else 0.0))
                for tau in range(h)
            )
            for i in range(n_skus)
        )

    joint_total = k_cost + joint_var
    indep_total = k_cost + indep_var
    gap = indep_total - joint_total
    tol = 1e-6
    ineq_ok = (indep_total + tol >= joint_total) and (joint_total + tol >= nom_total)

    return ConservatismEvaluation(
        uncertainty_scope="cross_sku_global",
        uncertainty_sign="symmetric" if symmetric else "upside_only",
        fulfillment_mode=problem.fulfillment_mode,
        gamma=float(gamma_global),
        fixed_order_cost=k_cost,
        nominal_variable_cost=nom_var,
        nominal_total_cost=nom_total,
        joint_worst_variable_cost=joint_var,
        joint_worst_total_cost=joint_total,
        independent_worst_variable_cost=indep_var,
        independent_worst_total_cost=indep_total,
        b5_dual_objective=float(solution.diagnostics.objective_value),
        conservatism_gap=max(0.0, gap) if abs(gap) <= tol else gap,
        conservatism_gap_ratio_vs_joint=gap / max(joint_total, 1e-9),
        conservatism_gap_ratio_vs_var=gap / max(joint_var, 1e-9),
        b5_vs_joint_gap=float(solution.diagnostics.objective_value) - joint_total,
        extra_conservatism_vs_nominal=joint_total - nom_total,
        inequality_holds=ineq_ok,
        joint_worst_z=joint_z_rows,
    )
