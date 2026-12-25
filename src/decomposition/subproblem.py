"""Persistent single-SKU MILP subproblem builder & coefficient-only updater (Phase 6 & 7 ready).

KEY ENGINEERING REQUIREMENT:
- Each SKU i builds its Gurobi MILP model ONCE per solve horizon.
- Across all subgradient iterations, ONLY the linear `.Obj` coefficients on `q_{i,tau}`
  and `H_{i,tau}` are updated in-place; the model is NEVER rebuilt during iterations.
- Supports both B4 (deterministic, gamma=0) and B5 (per-SKU temporal Bertsimas-Sim robust
  with dedicated dual variables (p_{i,tau}, pi_{i,tau,s})), Lost Sales & Backorder,
  MOQ, pack multiples, integrality, and Phase 3C WW degeneration.
"""

from __future__ import annotations

from math import floor, fsum, isfinite
from time import perf_counter

import gurobipy as gp
from gurobipy import GRB

from src.optimization.contracts import MILPProblemInput, SolverConfig
from src.optimization.deterministic_milp import (
    STATUS_NAMES,
    _compute_order_upper_bound,
    configure_model,
    silent_gurobi_env,
)
from src.optimization.robust_milp import _window_start
from src.simulation.state import LOST, check, scalar
from .contracts import Multipliers, SubproblemResult


class SKUSubproblemSolver:
    """Persistent single-SKU MILP solver for Lagrangian decomposition.

    Models SKU `sku_index` in isolation (all cross-SKU budget and warehouse capacity
    constraints are relaxed into linear objective penalties via `Multipliers`).
    """

    def __init__(
        self,
        env: gp.Env,
        problem: MILPProblemInput,
        sku_index: int,
        gamma: float,
        solver_cfg: SolverConfig,
        *,
        lead_time_override: int | None = None,
    ) -> None:
        scalar(gamma, "gamma")
        check(gamma <= problem.horizon + 1e-12, f"gamma ({gamma}) > horizon ({problem.horizon})")
        self.problem = problem
        self.sku_index = int(sku_index)
        self.sku_id = problem.sku_ids[sku_index]
        self.product = problem.products[sku_index]
        self.horizon = problem.horizon
        self.gamma = float(gamma)
        self.lead_time = (
            int(lead_time_override) if lead_time_override is not None else int(self.product.lead_time)
        )
        self.is_robust = self.gamma > 1e-12

        t0 = perf_counter()
        self.model = gp.Model(f"sku_sub_{self.sku_id}", env=env)
        configure_model(self.model, solver_cfg)

        self.q: list[gp.Var] = []
        self.y: list[gp.Var] = []
        self.on_hand: list[gp.Var] = []
        self.shortage: list[gp.Var] = []
        self.rob_shortage: list[gp.Var] = []
        self._base_q_obj: list[float] = []
        self._base_h_obj: list[float] = []
        self._obj_const: float = 0.0

        self._build()
        self.build_time_seconds = perf_counter() - t0
        self.solve_count = 0
        self.coeff_update_count = 0

    def _build(self) -> None:
        m = self.model
        prob = self.problem
        i = self.sku_index
        p = self.product
        h = self.horizon
        li = self.lead_time

        rho_h = prob.terminal.terminal_on_hand_recovery_rate
        rho_i = prob.terminal.terminal_pipeline_recovery_rate

        # Base constant from pre-existing pipeline arriving beyond horizon
        if prob.use_operating_loss_objective and rho_i < 1.0:
            self._obj_const = (1.0 - rho_i) * p.purchase_cost * prob.existing_pipeline_beyond_horizon[i]

        for tau in range(h):
            ub = _compute_order_upper_bound(prob, i, tau, li)
            moq = float(p.minimum_order_quantity) if prob.enforce_moq_and_pack else 0.0
            can_order = (ub >= moq - 1e-12) and (ub > 0.0)
            y_ub = 1.0 if can_order else 0.0

            y_var = m.addVar(
                lb=0.0,
                ub=y_ub,
                obj=float(p.fixed_order_cost),
                vtype=GRB.BINARY,
                name=f"y_{tau}",
            )
            self.y.append(y_var)

            # Base linear objective coefficient for q_{i, tau}
            base_q = float(p.purchase_cost) if prob.include_purchase_in_objective else 0.0
            if prob.use_operating_loss_objective and (tau + li >= h) and rho_i < 1.0:
                base_q += (1.0 - rho_i) * float(p.purchase_cost)
            self._base_q_obj.append(base_q)

            if prob.enforce_integrality and not p.is_divisible:
                if prob.enforce_moq_and_pack and p.order_multiple > 1:
                    mult = float(p.order_multiple)
                    n_ub = floor(ub / mult + 1e-12) if can_order else 0
                    n_var = m.addVar(lb=0.0, ub=float(n_ub), vtype=GRB.INTEGER, name=f"n_{tau}")
                    q_var = m.addVar(
                        lb=0.0,
                        ub=ub if can_order else 0.0,
                        obj=base_q,
                        vtype=GRB.CONTINUOUS,
                        name=f"q_{tau}",
                    )
                    m.addConstr(q_var == mult * n_var, name=f"pack_{tau}")
                else:
                    q_var = m.addVar(
                        lb=0.0,
                        ub=ub if can_order else 0.0,
                        obj=base_q,
                        vtype=GRB.INTEGER,
                        name=f"q_{tau}",
                    )
            else:
                q_var = m.addVar(
                    lb=0.0,
                    ub=ub if can_order else 0.0,
                    obj=base_q,
                    vtype=GRB.CONTINUOUS,
                    name=f"q_{tau}",
                )
            self.q.append(q_var)

            if can_order:
                if moq > 0.0:
                    m.addConstr(q_var >= moq * y_var, name=f"moq_{tau}")
                m.addConstr(q_var <= ub * y_var, name=f"bigm_{tau}")

            # Base linear objective coefficient for H_{i, tau}
            base_h = float(p.holding_cost)
            if prob.use_operating_loss_objective and tau == h - 1 and rho_h < 1.0:
                base_h += (1.0 - rho_h) * float(p.purchase_cost)
            self._base_h_obj.append(base_h)

            oh_ub = 0.0 if (prob.enforce_terminal_zero and tau == h - 1) else GRB.INFINITY
            oh_var = m.addVar(
                lb=0.0,
                ub=oh_ub,
                obj=base_h,
                vtype=GRB.CONTINUOUS,
                name=f"H_{tau}",
            )
            self.on_hand.append(oh_var)

            # Shortage cost coefficient (applied to S_tau in B4, or R_tau in B5)
            short_obj = 0.0
            if prob.use_operating_loss_objective:
                if prob.fulfillment_mode == LOST:
                    short_obj = (p.selling_price_reference - p.purchase_cost) + p.lost_sales_penalty
                else:
                    short_obj = p.backorder_cost
                    if tau == h - 1:
                        z_term = (
                            p.purchase_cost + p.backorder_cost
                            if prob.terminal.terminal_backorder_reserve is None
                            else prob.terminal.terminal_backorder_reserve
                        )
                        short_obj += (p.selling_price_reference - p.purchase_cost) + z_term

            if prob.allow_shortage:
                s_ub = prob.nominal_demand[i][tau] if prob.fulfillment_mode == LOST else GRB.INFINITY
            else:
                s_ub = 0.0

            s_var = m.addVar(
                lb=0.0,
                ub=s_ub,
                obj=0.0 if self.is_robust else short_obj,
                vtype=GRB.CONTINUOUS,
                name=f"S_{tau}",
            )
            self.shortage.append(s_var)

            if self.is_robust:
                r_var = m.addVar(
                    lb=0.0,
                    ub=GRB.INFINITY,
                    obj=short_obj,
                    vtype=GRB.CONTINUOUS,
                    name=f"R_{tau}",
                )
                m.addConstr(r_var >= s_var, name=f"rob_ge_nom_{tau}")
                self.rob_shortage.append(r_var)
            else:
                self.rob_shortage.append(s_var)

        # Arrivals expressions a_{i, tau}
        arrivals: list[gp.LinExpr] = []
        for tau in range(h):
            expr = gp.LinExpr(prob.scheduled_pipeline_arrivals[i][tau])
            src_tau = tau - li
            if src_tau >= 0:
                expr += self.q[src_tau]
            arrivals.append(expr)

        # Inventory balance constraints
        h_init = prob.initial_on_hand[i]
        u_init = prob.initial_backorders[i]
        for tau in range(h):
            d_nom = prob.nominal_demand[i][tau]
            if prob.fulfillment_mode == LOST:
                prev_h = h_init if tau == 0 else self.on_hand[tau - 1]
                m.addConstr(
                    self.on_hand[tau] == prev_h + arrivals[tau] - d_nom + self.shortage[tau],
                    name=f"bal_ls_{tau}",
                )
            else:
                prev_net = (
                    (h_init - u_init)
                    if tau == 0
                    else (self.on_hand[tau - 1] - self.shortage[tau - 1])
                )
                m.addConstr(
                    self.on_hand[tau] - self.shortage[tau] == prev_net + arrivals[tau] - d_nom,
                    name=f"bal_bo_{tau}",
                )

        # B5 Bertsimas-Sim LP strong-duality robust counterpart (strictly local to SKU i)
        if self.is_robust:
            for tau in range(h):
                r0 = _window_start(prob, li, tau)
                p_var = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"p_{tau}")
                pi_terms = []
                for s in range(r0, tau + 1):
                    d_hat = prob.deviation_half_width[i][s]
                    pi_var = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"pi_{tau}_{s}")
                    m.addConstr(p_var + pi_var >= d_hat, name=f"dual_cap_{tau}_{s}")
                    pi_terms.append(pi_var)

                dual_prot = self.gamma * p_var + gp.quicksum(pi_terms)
                if prob.fulfillment_mode == LOST:
                    prev_h = h_init if r0 == 0 else self.on_hand[r0 - 1]
                    cum_nom_d = fsum(prob.nominal_demand[i][s] for s in range(r0, tau + 1))
                    cum_arr = gp.quicksum(arrivals[s] for s in range(r0, tau + 1))
                    cum_rob = gp.quicksum(self.rob_shortage[s] for s in range(r0, tau + 1))
                    m.addConstr(
                        cum_rob >= dual_prot + cum_nom_d - prev_h - cum_arr,
                        name=f"rob_ls_{tau}",
                    )
                else:
                    m.addConstr(
                        self.rob_shortage[tau] >= dual_prot - (self.on_hand[tau] - self.shortage[tau]),
                        name=f"rob_bo_{tau}",
                    )

        m.ModelSense = GRB.MINIMIZE
        m.ObjCon = self._obj_const
        m.update()

    def update_multipliers(self, multipliers: Multipliers) -> float:
        """Update ONLY linear `.Obj` coefficients for `q` and `H` in-place (no model rebuild)."""
        t0 = perf_counter()
        p = self.product
        h = self.horizon
        li = self.lead_time
        c_i = float(p.purchase_cost)
        v_i = float(p.unit_volume)
        enf_peak = self.problem.enforce_arrival_capacity

        for tau in range(h):
            # q_{i, tau} penalty: budget at tau + arrival peak capacity at tau + L_i
            q_obj = self._base_q_obj[tau] + multipliers.budget[tau] * c_i
            arr_tau = tau + li
            if enf_peak and 1 <= arr_tau < h:
                q_obj += multipliers.cap_peak[arr_tau] * v_i
            self.q[tau].Obj = q_obj

            # H_{i, tau} penalty: closing capacity at tau + arrival peak capacity at tau + 1
            h_obj = self._base_h_obj[tau] + multipliers.cap_end[tau] * v_i
            if enf_peak and (tau + 1) < h:
                h_obj += multipliers.cap_peak[tau + 1] * v_i
            self.on_hand[tau].Obj = h_obj

        self.coeff_update_count += 1
        return perf_counter() - t0

    def solve(self, multipliers: Multipliers | None = None) -> tuple[SubproblemResult, float]:
        """Update objective coefficients (if multipliers given) and solve persistent SKU model."""
        upd_t = 0.0
        if multipliers is not None:
            upd_t = self.update_multipliers(multipliers)

        t0 = perf_counter()
        self.model.optimize()
        solve_t = perf_counter() - t0
        self.solve_count += 1

        status = int(self.model.Status)
        status_name = STATUS_NAMES.get(status, f"STATUS_{status}")
        if self.model.SolCount == 0:
            raise RuntimeError(f"SKU subproblem {self.sku_id} failed (status={status_name})")

        q_vals = tuple(max(0.0, float(v.X)) for v in self.q)
        y_vals = tuple(int(round(float(v.X))) for v in self.y)
        oh_vals = tuple(max(0.0, float(v.X)) for v in self.on_hand)
        sh_vals = tuple(max(0.0, float(v.X)) for v in self.shortage)
        rsh_vals = tuple(max(0.0, float(v.X)) for v in self.rob_shortage)
        obj_val = float(self.model.ObjVal)
        obj_bound = float(self.model.ObjBound) if self.model.IsMIP else obj_val

        return (
            SubproblemResult(
                sku_index=self.sku_index,
                sku_id=self.sku_id,
                status_code=status,
                status_name=status_name,
                objective_value=obj_val,
                objective_bound=obj_bound,
                order_quantities=q_vals,
                order_indicators=y_vals,
                on_hand=oh_vals,
                shortage=sh_vals,
                robust_shortage=rsh_vals,
                solve_time_seconds=solve_t,
            ),
            upd_t,
        )

    def dispose(self) -> None:
        self.model.dispose()


def compute_lagrangian_constant(
    problem: MILPProblemInput,
    multipliers: Multipliers,
) -> float:
    """Compute exact constant term Phi(lambda) in L(lambda) = Phi(lambda) + sum_i L_i(lambda)."""
    h = problem.horizon
    phi = 0.0
    for tau in range(h):
        b_tau = problem.purchasing_budget[tau]
        if isfinite(b_tau):
            phi -= multipliers.budget[tau] * b_tau
        c_tau = problem.warehouse_capacity[tau]
        if isfinite(c_tau):
            phi -= multipliers.cap_end[tau] * c_tau
            if problem.enforce_arrival_capacity and tau >= 1:
                pipe_vol = fsum(
                    problem.products[i].unit_volume * problem.scheduled_pipeline_arrivals[i][tau]
                    for i in range(len(problem.sku_ids))
                )
                phi += multipliers.cap_peak[tau] * (pipe_vol - c_tau)
    return phi


class SKUSubproblemPool:
    """Serial manager of persistent single-SKU MILP models sharing one quiet Gurobi Env.

    Cleanly encapsulates build-once / update-only lifecycle so Phase 7 can provide a
    multiprocessing worker pool with identical calling semantics.
    """

    def __init__(
        self,
        problem: MILPProblemInput,
        gamma: float,
        solver_cfg: SolverConfig,
        *,
        lead_times_override: tuple[int, ...] | None = None,
    ) -> None:
        self.problem = problem
        self.gamma = float(gamma)
        self.solver_cfg = solver_cfg
        self.lead_times_override = lead_times_override
        self._env_cm = None
        self._env: gp.Env | None = None
        self.solvers: list[SKUSubproblemSolver] = []
        self.total_build_seconds: float = 0.0

    def __enter__(self) -> SKUSubproblemPool:
        self._env_cm = silent_gurobi_env(self.solver_cfg)
        self._env = self._env_cm.__enter__()
        t0 = perf_counter()
        self.solvers = [
            SKUSubproblemSolver(
                self._env,
                self.problem,
                i,
                self.gamma,
                self.solver_cfg,
                lead_time_override=(
                    self.lead_times_override[i] if self.lead_times_override is not None else None
                ),
            )
            for i in range(len(self.problem.sku_ids))
        ]
        self.total_build_seconds = perf_counter() - t0
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for s in self.solvers:
            s.dispose()
        self.solvers.clear()
        if self._env_cm is not None:
            self._env_cm.__exit__(exc_type, exc, tb)
            self._env_cm = None
            self._env = None

    def solve_all(
        self,
        multipliers: Multipliers,
    ) -> tuple[float, float, list[SubproblemResult], float, float]:
        """Solve all |I| SKU subproblems at `multipliers` by updating `.Obj` coefficients only.

        Returns:
            dual_lb_bound: Rigorous lower bound using sum_i ObjBound_i + Phi(lambda)
            dual_lb_val:   Primal subproblem sum sum_i ObjVal_i + Phi(lambda)
            results:       List of `SubproblemResult`
            upd_seconds:   Total coefficient update time
            solve_seconds: Total Gurobi optimize time
        """
        results: list[SubproblemResult] = []
        upd_tot = 0.0
        solve_tot = 0.0
        for solver in self.solvers:
            res, upd_t = solver.solve(multipliers)
            results.append(res)
            upd_tot += upd_t
            solve_tot += res.solve_time_seconds

        phi = compute_lagrangian_constant(self.problem, multipliers)
        dual_lb_bound = phi + fsum(r.objective_bound for r in results)
        dual_lb_val = phi + fsum(r.objective_value for r in results)
        return dual_lb_bound, dual_lb_val, results, upd_tot, solve_tot
