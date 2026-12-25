"""Fair Benchmarking Harness, Equivalence Verifier & Memory Profiler (Phase 7 Tasks 2 & 4).

Provides:
1. `verify_serial_vs_parallel_equivalence`: Bit-level numerical equivalence audit (<= 1e-10)
   between frozen Phase 6 serial `solve_lagrangian_decomposition` and Phase 7 persistent
   multi-process `solve_lagrangian_parallel` (W = 2, 4).
2. `RSSMemoryMonitor`: Background `psutil` sampler tracking aggregate RSS (master + all
   child processes) at 15ms resolution.
3. `run_monolithic_benchmark`, `run_serial_lr_benchmark`, `run_parallel_lr_benchmark` and
   `run_cell_isolated`: Clean, memory-isolated execution of Monolithic Gurobi vs Serial LR
   vs Parallel LR under equal thread budgets and identical TimeLimit/MIPGap settings.
4. Independent feasibility & weak-duality auditor for every benchmark cell.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import multiprocessing as mp
import os
import threading
from time import perf_counter
from typing import Any, Iterator

import psutil

from src.decomposition.contracts import LagrangianConfig
from src.decomposition.lagrangian import solve_lagrangian_decomposition
from src.decomposition.recovery import evaluate_primal_solution, precompute_beta_table
from src.optimization.contracts import MILPProblemInput, SolverConfig
from src.optimization.deterministic_milp import solve_deterministic_milp
from src.optimization.robust_milp import solve_robust_milp
from .parallel_pool import ParallelLagrangianConfig, solve_lagrangian_parallel
from .scaling_generator import SyntheticScaleConfig, generate_scaled_instance


class RSSMemoryMonitor:
    """High-resolution aggregate RSS monitor (process + recursive children) using `psutil`."""

    def __init__(self, interval_seconds: float = 0.015) -> None:
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process(os.getpid())
        self.baseline_rss_mb: float = 0.0
        self.peak_total_rss_mb: float = 0.0
        self.peak_master_rss_mb: float = 0.0
        self.peak_children_rss_mb: float = 0.0
        self.sample_count: int = 0

    def _sample_once(self) -> None:
        try:
            master_b = self._proc.memory_info().rss
        except psutil.Error:
            return
        child_b = 0
        try:
            for ch in self._proc.children(recursive=True):
                try:
                    child_b += ch.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        m_mb = master_b / (1024.0 * 1024.0)
        c_mb = child_b / (1024.0 * 1024.0)
        tot_mb = m_mb + c_mb
        if tot_mb > self.peak_total_rss_mb:
            self.peak_total_rss_mb = tot_mb
        if m_mb > self.peak_master_rss_mb:
            self.peak_master_rss_mb = m_mb
        if c_mb > self.peak_children_rss_mb:
            self.peak_children_rss_mb = c_mb
        self.sample_count += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> RSSMemoryMonitor:
        self._sample_once()
        self.baseline_rss_mb = self.peak_total_rss_mb
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()


@contextmanager
def measure_rss(interval_seconds: float = 0.015) -> Iterator[RSSMemoryMonitor]:
    mon = RSSMemoryMonitor(interval_seconds=interval_seconds)
    with mon:
        yield mon


def verify_primal_constraints_exact(
    problem: MILPProblemInput,
    q_mat: tuple[tuple[float, ...], ...],
    gamma: float,
) -> dict[str, float | bool]:
    """Independently audit 100% constraint satisfaction of any primal order matrix."""
    beta_table = precompute_beta_table(problem, gamma)
    res = evaluate_primal_solution(
        problem,
        [list(row) for row in q_mat],
        beta_table,
        gamma,
    )
    return dict(
        is_feasible=res.is_feasible,
        evaluated_objective=res.objective_value,
        max_budget_violation=res.max_budget_violation,
        max_cap_end_violation=res.max_cap_end_violation,
        max_cap_peak_violation=res.max_cap_peak_violation,
    )


def verify_serial_vs_parallel_equivalence(
    problem: MILPProblemInput,
    gamma: float,
    policy_label: str,
    worker_counts: tuple[int, ...] = (2, 4),
    lag_cfg: LagrangianConfig | None = None,
    tol: float = 1e-10,
) -> list[dict[str, Any]]:
    """Verify exact per-iteration numerical equivalence (<= tol) between Phase 6 Serial LR
    and Phase 7 Persistent Multi-Process Parallel LR (W = 2, 4).
    """
    base_cfg = lag_cfg if lag_cfg is not None else LagrangianConfig()
    serial_sol = solve_lagrangian_decomposition(problem, gamma, base_cfg)

    rows: list[dict[str, Any]] = []
    for w in worker_counts:
        par_cfg = ParallelLagrangianConfig(
            base=base_cfg,
            n_workers=w,
            use_multiprocessing=True,
            time_limit_seconds=300.0,
            recovery_mode="phase6_exact",
            final_recovery_at_best=False,
        )
        par_sol = solve_lagrangian_parallel(problem, gamma, par_cfg)

        iter_match = len(serial_sol.history) == len(par_sol.history)
        max_dual_diff = 0.0
        max_best_dual_diff = 0.0
        max_primal_ub_diff = 0.0
        max_iter_mult_diff = 0.0

        if iter_match:
            for rs, rp in zip(serial_sol.history, par_sol.history, strict=True):
                max_dual_diff = max(max_dual_diff, abs(rs.dual_lb - rp.dual_lb))
                max_best_dual_diff = max(max_best_dual_diff, abs(rs.best_dual_lb - rp.best_dual_lb))
                max_primal_ub_diff = max(max_primal_ub_diff, abs(rs.best_primal_ub - rp.best_primal_ub))
                for a_vec, b_vec in (
                    (rs.lambda_budget, rp.lambda_budget),
                    (rs.lambda_cap_end, rp.lambda_cap_end),
                    (rs.lambda_cap_peak, rp.lambda_cap_peak),
                ):
                    for a, b in zip(a_vec, b_vec, strict=True):
                        max_iter_mult_diff = max(max_iter_mult_diff, abs(a - b))
        else:
            max_dual_diff = float("inf")
            max_best_dual_diff = float("inf")
            max_primal_ub_diff = float("inf")
            max_iter_mult_diff = float("inf")

        best_mult_diff = 0.0
        for a_vec, b_vec in (
            (serial_sol.best_multipliers.budget, par_sol.best_multipliers.budget),
            (serial_sol.best_multipliers.cap_end, par_sol.best_multipliers.cap_end),
            (serial_sol.best_multipliers.cap_peak, par_sol.best_multipliers.cap_peak),
        ):
            for a, b in zip(a_vec, b_vec, strict=True):
                best_mult_diff = max(best_mult_diff, abs(a - b))

        order_plan_diff = 0.0
        for row_s, row_p in zip(
            serial_sol.primal.order_quantities, par_sol.primal.order_quantities, strict=True
        ):
            for qs, qp in zip(row_s, row_p, strict=True):
                order_plan_diff = max(order_plan_diff, abs(qs - qp))

        first_period_exact = serial_sol.first_period_orders == par_sol.first_period_orders
        max_overall = max(
            max_dual_diff,
            max_best_dual_diff,
            max_primal_ub_diff,
            max_iter_mult_diff,
            best_mult_diff,
            order_plan_diff,
        )
        passed = (
            iter_match
            and max_overall <= tol
            and first_period_exact
            and par_sol.diagnostics.reused_subproblem_models
            and par_sol.primal.is_feasible
        )

        rows.append(
            dict(
                instance_id=f"M5_P200_{policy_label}_{problem.fulfillment_mode}",
                policy_label=policy_label,
                gamma=float(gamma),
                n_skus=len(problem.sku_ids),
                horizon=problem.horizon,
                n_workers=int(w),
                serial_iterations=len(serial_sol.history),
                parallel_iterations=len(par_sol.history),
                iterations_match=iter_match,
                serial_dual_lb=serial_sol.diagnostics.best_dual_lb,
                parallel_dual_lb=par_sol.diagnostics.best_dual_lb,
                serial_primal_ub=serial_sol.diagnostics.best_primal_ub,
                parallel_primal_ub=par_sol.diagnostics.best_primal_ub,
                max_iter_dual_lb_diff=max_dual_diff,
                max_iter_best_dual_lb_diff=max_best_dual_diff,
                max_iter_primal_ub_diff=max_primal_ub_diff,
                max_iter_multiplier_diff=max_iter_mult_diff,
                max_best_multiplier_diff=best_mult_diff,
                max_order_plan_diff=order_plan_diff,
                first_period_orders_exact=first_period_exact,
                max_overall_abs_error=max_overall,
                reused_subproblem_models=par_sol.diagnostics.reused_subproblem_models,
                serial_wall_seconds=serial_sol.diagnostics.total_wall_seconds,
                parallel_wall_seconds=par_sol.diagnostics.total_wall_seconds,
                status="PASS" if passed else "FAIL",
            )
        )
    return rows


@dataclass(frozen=True, slots=True)
class BenchmarkCellSpec:
    """Self-contained specification for one isolated benchmark cell."""

    model_label: str  # "B4" or "B5"
    gamma: float
    method: str  # "Monolithic_Gurobi", "Lagrangian_Serial", "Lagrangian_Parallel"
    scale_cfg: SyntheticScaleConfig
    n_workers: int = 4  # Threads for monolithic, workers for parallel LR
    time_limit_seconds: float = 60.0
    mip_gap: float = 0.01
    max_iterations: int = 60
    recovery_interval: int = 4
    recovery_mode: str = "auto"
    subproblem_mip_gap: float = 1e-4
    subproblem_time_limit: float = 5.0
    root: str = "."


def _execute_cell_in_process(spec: BenchmarkCellSpec) -> dict[str, Any]:
    """Execute one benchmark cell inside a dedicated clean process for uncontaminated RSS."""
    inst = generate_scaled_instance(spec.scale_cfg, root=spec.root)
    prob = inst.problem
    n_skus = len(prob.sku_ids)

    if spec.method == "Monolithic_Gurobi":
        solver_cfg = SolverConfig(
            mip_gap=spec.mip_gap,
            time_limit_seconds=spec.time_limit_seconds,
            threads=spec.n_workers,
            seed=42,
            output_flag=0,
        )
        with measure_rss() as mon:
            t0 = perf_counter()
            sol = (
                solve_deterministic_milp(prob, solver_cfg)
                if spec.gamma <= 1e-12
                else solve_robust_milp(prob, spec.gamma, solver_cfg)
            )
            wall_s = perf_counter() - t0
        d = sol.diagnostics
        feas = verify_primal_constraints_exact(prob, sol.order_quantities, spec.gamma)
        hit_tl = d.status_name == "TIME_LIMIT"
        return dict(
            instance_id=inst.instance_id,
            provenance=inst.provenance,
            model_label=spec.model_label,
            gamma=float(spec.gamma),
            n_skus=n_skus,
            horizon=prob.horizon,
            method=spec.method,
            n_workers_or_threads=int(spec.n_workers),
            time_limit_seconds=float(spec.time_limit_seconds),
            status=d.status_name,
            hit_time_limit=hit_tl,
            iterations=0,
            dual_lb=float(d.objective_bound),
            primal_ub=float(d.objective_value),
            method_gap_pct=100.0 * float(d.mip_gap),
            primal_feasible=bool(feas["is_feasible"]),
            max_budget_violation=float(feas["max_budget_violation"]),
            max_cap_end_violation=float(feas["max_cap_end_violation"]),
            max_cap_peak_violation=float(feas["max_cap_peak_violation"]),
            max_lambda_budget=float("nan"),
            max_lambda_cap_end=float("nan"),
            max_lambda_cap_peak=float("nan"),
            total_wall_seconds=float(wall_s),
            process_startup_seconds=0.0,
            model_build_seconds=0.0,
            coeff_update_seconds=0.0,
            subproblem_solve_seconds=float(wall_s),
            ipc_sync_seconds=0.0,
            recovery_seconds=0.0,
            coordinator_overhead_seconds=0.0,
            worker_cpu_solve_seconds=float(wall_s),
            reused_subproblem_models=False,
            baseline_rss_mb=float(mon.baseline_rss_mb),
            peak_total_rss_mb=float(mon.peak_total_rss_mb),
            peak_master_rss_mb=float(mon.peak_master_rss_mb),
            peak_children_rss_mb=float(mon.peak_children_rss_mb),
            delta_rss_mb=max(0.0, float(mon.peak_total_rss_mb - mon.baseline_rss_mb)),
            num_vars=int(d.num_vars),
            num_bin_vars=int(d.num_bin_vars),
            num_constrs=int(d.num_constrs),
            node_count=float(d.node_count),
            weak_duality_self_ok=(float(d.objective_bound) <= float(d.objective_value) + 1e-5),
            ipc_bytes_per_iter_out=0,
            ipc_bytes_per_iter_in=0,
        )

    use_mp = spec.method == "Lagrangian_Parallel"
    eff_w = spec.n_workers if use_mp else 1
    base_cfg = LagrangianConfig(
        max_iterations=spec.max_iterations,
        target_gap=spec.mip_gap,
        recovery_interval=spec.recovery_interval,
        subproblem_solver=SolverConfig(
            mip_gap=spec.subproblem_mip_gap,
            time_limit_seconds=spec.subproblem_time_limit,
            threads=1,
            seed=42,
            output_flag=0,
        ),
    )
    par_cfg = ParallelLagrangianConfig(
        base=base_cfg,
        n_workers=eff_w,
        use_multiprocessing=use_mp,
        time_limit_seconds=spec.time_limit_seconds,
        recovery_mode=spec.recovery_mode,
        final_recovery_at_best=True,
    )

    with measure_rss() as mon:
        sol = solve_lagrangian_parallel(prob, spec.gamma, par_cfg)
    d = sol.diagnostics
    feas = verify_primal_constraints_exact(prob, sol.primal.order_quantities, spec.gamma)
    max_self_dual_viol = max(
        (rec.dual_lb - rec.best_primal_ub for rec in sol.history),
        default=d.best_dual_lb - d.best_primal_ub,
    )
    # Use the maximum of sampler peak and internal worker+master RSS sum so short spikes are never missed
    peak_total = max(mon.peak_total_rss_mb, d.peak_master_rss_mb + d.peak_worker_rss_sum_mb)
    peak_children = max(mon.peak_children_rss_mb, d.peak_worker_rss_sum_mb)
    return dict(
        instance_id=inst.instance_id,
        provenance=inst.provenance,
        model_label=spec.model_label,
        gamma=float(spec.gamma),
        n_skus=n_skus,
        horizon=prob.horizon,
        method=spec.method,
        n_workers_or_threads=int(d.n_workers),
        time_limit_seconds=float(spec.time_limit_seconds),
        status=d.stop_reason,
        hit_time_limit=bool(d.hit_time_limit),
        iterations=int(d.iterations),
        dual_lb=float(d.best_dual_lb),
        primal_ub=float(d.best_primal_ub),
        method_gap_pct=100.0 * float(d.relative_gap),
        primal_feasible=bool(feas["is_feasible"] and sol.primal.is_feasible),
        max_budget_violation=float(feas["max_budget_violation"]),
        max_cap_end_violation=float(feas["max_cap_end_violation"]),
        max_cap_peak_violation=float(feas["max_cap_peak_violation"]),
        max_lambda_budget=float(d.max_lambda_budget),
        max_lambda_cap_end=float(d.max_lambda_cap_end),
        max_lambda_cap_peak=float(d.max_lambda_cap_peak),
        total_wall_seconds=float(d.total_wall_seconds),
        process_startup_seconds=float(d.process_startup_seconds),
        model_build_seconds=float(d.model_build_seconds),
        coeff_update_seconds=float(d.coeff_update_seconds),
        subproblem_solve_seconds=float(d.subproblem_solve_seconds),
        ipc_sync_seconds=float(d.ipc_sync_seconds),
        recovery_seconds=float(d.recovery_seconds),
        coordinator_overhead_seconds=float(d.coordinator_overhead_seconds),
        worker_cpu_solve_seconds=float(d.worker_cpu_solve_seconds),
        reused_subproblem_models=bool(d.reused_subproblem_models),
        baseline_rss_mb=float(mon.baseline_rss_mb),
        peak_total_rss_mb=float(peak_total),
        peak_master_rss_mb=float(max(mon.peak_master_rss_mb, d.peak_master_rss_mb)),
        peak_children_rss_mb=float(peak_children),
        delta_rss_mb=max(0.0, float(peak_total - mon.baseline_rss_mb)),
        num_vars=0,
        num_bin_vars=n_skus * (prob.horizon - 1),
        num_constrs=0,
        node_count=0.0,
        weak_duality_self_ok=(max_self_dual_viol <= 1e-5 and d.best_dual_lb <= d.best_primal_ub + 1e-5),
        ipc_bytes_per_iter_out=int(d.ipc_bytes_per_iter_out),
        ipc_bytes_per_iter_in=int(d.ipc_bytes_per_iter_in),
    )


def _isolated_runner_target(conn: Any, spec: BenchmarkCellSpec) -> None:
    try:
        res = _execute_cell_in_process(spec)
        conn.send(("OK", res))
    except BaseException as exc:  # pragma: no cover
        conn.send(("ERR", repr(exc)))
    finally:
        conn.close()


def run_benchmark_cell_isolated(spec: BenchmarkCellSpec) -> dict[str, Any]:
    """Run one benchmark cell in a fresh spawned process so RSS peaks never contaminate siblings."""
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_isolated_runner_target, args=(child_conn, spec))
    proc.start()
    child_conn.close()
    try:
        tag, payload = parent_conn.recv()
    finally:
        parent_conn.close()
        proc.join(timeout=10.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
    if tag != "OK":
        raise RuntimeError(f"Isolated benchmark cell failed ({spec.method} N={spec.scale_cfg.n_skus}): {payload}")
    return payload
