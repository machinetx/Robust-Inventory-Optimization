"""B5 Bertsimas-Sim Robust MILP solver (LP Strong Duality & Independent Vertex Enumeration)."""

from __future__ import annotations

from itertools import combinations
from math import floor
from time import perf_counter

import gurobipy as gp
from gurobipy import GRB

from src.simulation.state import LOST, check, scalar
from .contracts import MILPProblemInput, MILPSolution, SolverConfig
from .deterministic_milp import (
    _objective_terms,
    build_base_model,
    configure_model,
    extract_solution,
    silent_gurobi_env,
)


def enumerate_budget_vertices(window_len: int, gamma: float) -> tuple[tuple[float, ...], ...]:
    """Enumerate all maximal extreme vertices of {z in [0, 1]^m : sum(z) <= gamma}.

    Since deviation half-widths d_hat >= 0, maximizing sum(d_hat_s * z_s) over the
    Bertsimas-Sim uncertainty set {z in [-1, 1]^m : sum(|z_s|) <= gamma} always attains
    its maximum at one of these non-negative maximal budget vertices.
    """
    check(window_len >= 1, "window_len >= 1 required")
    scalar(gamma, "gamma")
    eff_gamma = min(float(window_len), float(gamma))
    if eff_gamma <= 1e-12:
        return ((0.0,) * window_len,)

    k_full = int(floor(eff_gamma + 1e-12))
    frac = eff_gamma - k_full
    if frac < 1e-12:
        frac = 0.0
    if k_full >= window_len:
        return ((1.0,) * window_len,)

    vertices: list[tuple[float, ...]] = []
    for full_idx in combinations(range(window_len), k_full):
        if frac == 0.0:
            v = [0.0] * window_len
            for idx in full_idx:
                v[idx] = 1.0
            vertices.append(tuple(v))
        else:
            full_set = set(full_idx)
            for frac_idx in range(window_len):
                if frac_idx in full_set:
                    continue
                v = [0.0] * window_len
                for idx in full_idx:
                    v[idx] = 1.0
                v[frac_idx] = frac
                vertices.append(tuple(v))
    return tuple(vertices)


def _window_start(problem: MILPProblemInput, li: int, tau: int) -> int:
    """Protection window start index r_{i, tau}.

    - In backorder mode: cumulative [0, tau] (backlog persists across periods).
    - In lost_sales mode: [0, tau] for uncontrollable periods tau < L_i, and
      [L_i, tau] for controllable periods tau >= L_i so unavoidable period-0 shortages
      cannot mask safety-stock requirements on controllable arrival periods.
    """
    if problem.fulfillment_mode == LOST and tau >= li:
        return li
    return 0


def solve_robust_milp(
    problem: MILPProblemInput,
    gamma: float,
    solver_cfg: SolverConfig = SolverConfig(),
    *,
    lead_times_override: tuple[int, ...] | None = None,
) -> MILPSolution:
    """Solve B5 Bertsimas-Sim Robust MILP via LP Strong Duality (Robust Counterpart).

    Per-SKU temporal budget uncertainty set:
        U_i(Gamma) = { z_i in [-1, 1]^H : sum_{s=0}^{H-1} |z_{i,s}| <= Gamma }, 0 <= Gamma <= H
        d_tilde_{i,s}(z) = d_bar_{i,s} + d_hat_{i,s} * z_{i,s}

    By LP strong duality for each (i, tau) over window W_{i, tau} = [r_{i, tau}, tau]:
        max_{z in U_i(Gamma)} sum_{s in W} d_hat_{i,s} z_{i,s}
        = min_{p >= 0, pi_s >= 0 : p + pi_s >= d_hat_{i,s}} (Gamma * p + sum_{s in W} pi_s).
    """
    scalar(gamma, "gamma")
    check(gamma <= problem.horizon + 1e-12, f"gamma ({gamma}) > horizon ({problem.horizon})")

    t0 = perf_counter()
    with silent_gurobi_env(solver_cfg) as env:
        model, handles = build_base_model(env, problem, "B5_Robust_MILP", lead_times_override)
        configure_model(model, solver_cfg)

        n_skus = len(problem.sku_ids)
        h = problem.horizon
        l_vec = handles["lead_times"]
        on_hand = handles["on_hand"]
        shortage = handles["shortage"]
        arrivals = handles["arrivals"]

        rob_shortage: dict[tuple[int, int], gp.Var] = {}
        p_dual: dict[tuple[int, int], gp.Var] = {}
        pi_dual: dict[tuple[int, int, int], gp.Var] = {}

        for i in range(n_skus):
            li = l_vec[i]
            for tau in range(h):
                rob_shortage[i, tau] = model.addVar(
                    lb=0.0, vtype=GRB.CONTINUOUS, name=f"R_{i}_{tau}"
                )
                model.addConstr(
                    rob_shortage[i, tau] >= shortage[i, tau],
                    name=f"rob_ge_nom_{i}_{tau}",
                )

                r0 = _window_start(problem, li, tau)
                p_dual[i, tau] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"p_{i}_{tau}")
                pi_terms = []
                for s in range(r0, tau + 1):
                    d_hat = problem.deviation_half_width[i][s]
                    pi_var = model.addVar(
                        lb=0.0, vtype=GRB.CONTINUOUS, name=f"pi_{i}_{tau}_{s}"
                    )
                    pi_dual[i, tau, s] = pi_var
                    model.addConstr(
                        p_dual[i, tau] + pi_var >= d_hat,
                        name=f"dual_cap_{i}_{tau}_{s}",
                    )
                    pi_terms.append(pi_var)

                dual_protection = gamma * p_dual[i, tau] + gp.quicksum(pi_terms)

                if problem.fulfillment_mode == LOST:
                    prev_h = problem.initial_on_hand[i] if r0 == 0 else on_hand[i, r0 - 1]
                    cum_nom_d = sum(problem.nominal_demand[i][s] for s in range(r0, tau + 1))
                    cum_arr = gp.quicksum(arrivals[i, s] for s in range(r0, tau + 1))
                    cum_rob = gp.quicksum(rob_shortage[i, s] for s in range(r0, tau + 1))
                    model.addConstr(
                        cum_rob >= dual_protection + cum_nom_d - prev_h - cum_arr,
                        name=f"rob_ls_{i}_{tau}",
                    )
                else:
                    # Backorder: R_{i, tau} >= dual_protection - N_{i, tau} = dual_protection - (H - U)
                    model.addConstr(
                        rob_shortage[i, tau] >= dual_protection - (on_hand[i, tau] - shortage[i, tau]),
                        name=f"rob_bo_{i}_{tau}",
                    )

        exprs = _objective_terms(problem, handles, rob_shortage)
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
            rob_shortage,
            exprs,
            model_type="B5_Robust_MILP",
            gamma=float(gamma),
            runtime_seconds=elapsed,
        )


def solve_robust_milp_vertex_enumeration(
    problem: MILPProblemInput,
    gamma: float,
    solver_cfg: SolverConfig = SolverConfig(),
    *,
    lead_times_override: tuple[int, ...] | None = None,
    max_horizon: int = 6,
) -> tuple[MILPSolution, int]:
    """Independent primal extreme-vertex MILP for verifying B5 LP Strong Duality (Task 3).

    Does NOT introduce any dual variables (p, pi). Instead, directly enumerates all
    maximal extreme vertices of U_i(Gamma) on each window W_{i, tau} and enforces every
    worst-case vertex constraint explicitly. Returns (solution, total_vertex_constraints).
    """
    check(problem.horizon <= max_horizon, f"horizon {problem.horizon} > max_horizon={max_horizon}")
    scalar(gamma, "gamma")
    check(gamma <= problem.horizon + 1e-12, f"gamma ({gamma}) > horizon ({problem.horizon})")

    t0 = perf_counter()
    total_vertex_constrs = 0
    with silent_gurobi_env(solver_cfg) as env:
        model, handles = build_base_model(env, problem, "B5_Vertex_Enum_MILP", lead_times_override)
        configure_model(model, solver_cfg)

        n_skus = len(problem.sku_ids)
        h = problem.horizon
        l_vec = handles["lead_times"]
        on_hand = handles["on_hand"]
        shortage = handles["shortage"]
        arrivals = handles["arrivals"]

        rob_shortage: dict[tuple[int, int], gp.Var] = {}
        for i in range(n_skus):
            li = l_vec[i]
            for tau in range(h):
                rob_shortage[i, tau] = model.addVar(
                    lb=0.0, vtype=GRB.CONTINUOUS, name=f"R_{i}_{tau}"
                )
                model.addConstr(
                    rob_shortage[i, tau] >= shortage[i, tau],
                    name=f"rob_ge_nom_{i}_{tau}",
                )

                r0 = _window_start(problem, li, tau)
                w_len = tau - r0 + 1
                vertices = enumerate_budget_vertices(w_len, gamma)
                d_hats = problem.deviation_half_width[i][r0 : tau + 1]

                if problem.fulfillment_mode == LOST:
                    prev_h = problem.initial_on_hand[i] if r0 == 0 else on_hand[i, r0 - 1]
                    cum_nom_d = sum(problem.nominal_demand[i][s] for s in range(r0, tau + 1))
                    cum_arr = gp.quicksum(arrivals[i, s] for s in range(r0, tau + 1))
                    cum_rob = gp.quicksum(rob_shortage[i, s] for s in range(r0, tau + 1))
                    for v_idx, v in enumerate(vertices):
                        shock = sum(dh * z for dh, z in zip(d_hats, v))
                        model.addConstr(
                            cum_rob >= shock + cum_nom_d - prev_h - cum_arr,
                            name=f"vtx_ls_{i}_{tau}_{v_idx}",
                        )
                        total_vertex_constrs += 1
                else:
                    for v_idx, v in enumerate(vertices):
                        shock = sum(dh * z for dh, z in zip(d_hats, v))
                        model.addConstr(
                            rob_shortage[i, tau] >= shock - (on_hand[i, tau] - shortage[i, tau]),
                            name=f"vtx_bo_{i}_{tau}_{v_idx}",
                        )
                        total_vertex_constrs += 1

        exprs = _objective_terms(problem, handles, rob_shortage)
        model.setObjective(
            exprs[0] + exprs[1] + exprs[2] + exprs[3] + exprs[4] + exprs[5],
            GRB.MINIMIZE,
        )
        model.optimize()
        elapsed = perf_counter() - t0
        sol = extract_solution(
            model,
            problem,
            handles,
            rob_shortage,
            exprs,
            model_type="B5_Vertex_Enum_MILP",
            gamma=float(gamma),
            runtime_seconds=elapsed,
        )
        return sol, total_vertex_constrs
