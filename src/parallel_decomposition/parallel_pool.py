"""Persistent Multi-Process Worker Pool & Parallel Lagrangian Coordinator (Phase 7 Task 1).

KEY ENGINEERING GUARANTEES:
1. Windows `spawn`-safe persistent worker pool: W workers are spawned ONCE per solve.
2. Strict process isolation: each worker initializes ONE local `gurobipy.Env` (`Threads=1`,
   silent `OutputFlag=0`) and builds its sharded `SKUSubproblemSolver` models ONCE.
3. Minimal IPC payload:
   - Outbound (master -> workers): flat tuple of `3*H` floats (budget, cap_end, cap_peak).
   - Inbound  (workers -> master): scalar shard sums (`bound_sum`, `val_sum`) plus compact
     float64 `(q, H)` numpy arrays of shape `(n_shard, H)` and timing/RSS scalars.
   - NEVER pickles or transmits Gurobi Env/Model/Var objects across processes.
   - NEVER rebuilds subproblem models across subgradient iterations.
4. Clean context-manager (`with`) teardown: explicitly disposes Gurobi models/env in workers,
   joins processes, and force-terminates on timeout/error so zero zombie processes remain.
5. Adaptive recovery frequency (`recovery_interval`) & final deep polish at `best_multipliers`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from time import perf_counter
from typing import Any

import numpy as np
import psutil

from src.decomposition.contracts import (
    IterationRecord,
    LagrangianConfig,
    Multipliers,
    PrimalRecoveryResult,
    SubproblemResult,
)
from src.decomposition.recovery import precompute_beta_table
from src.decomposition.subgradient import compute_subgradient, polyak_multiplier_update
from src.decomposition.subproblem import (
    SKUSubproblemPool,
    SKUSubproblemSolver,
    compute_lagrangian_constant,
)
from src.optimization.contracts import MILPProblemInput, SolverConfig
from src.optimization.deterministic_milp import silent_gurobi_env
from src.simulation.state import check, scalar
from .fast_recovery import recover_feasible_solution_scalable


@dataclass(frozen=True, slots=True)
class ParallelLagrangianConfig:
    """Configuration for Phase 7 Persistent Multi-Process (or Timed Serial) Lagrangian Solver."""

    base: LagrangianConfig = LagrangianConfig()
    n_workers: int = 4
    use_multiprocessing: bool = True
    time_limit_seconds: float = 60.0
    recovery_mode: str = "auto"  # "phase6_exact", "scalable", or "auto"
    final_recovery_at_best: bool = True

    def __post_init__(self) -> None:
        check(isinstance(self.n_workers, int) and self.n_workers >= 1, "n_workers >= 1")
        scalar(self.time_limit_seconds, "time_limit_seconds", positive=True)
        check(
            self.recovery_mode in ("phase6_exact", "scalable", "auto"),
            f"invalid recovery_mode: {self.recovery_mode}",
        )


@dataclass(frozen=True, slots=True)
class ParallelLagrangianDiagnostics:
    """Comprehensive solver diagnostics with additive wall-clock timing & memory profile."""

    model_type: str
    solver_mode: str  # "Lagrangian_Parallel" or "Lagrangian_Serial"
    n_workers: int
    gamma: float
    n_skus: int
    horizon: int
    iterations: int
    stop_reason: str
    hit_time_limit: bool
    best_dual_lb: float
    best_primal_ub: float
    absolute_gap: float
    relative_gap: float
    max_lambda_budget: float
    max_lambda_cap_end: float
    max_lambda_cap_peak: float
    # Additive wall-clock breakdown (sum == total_wall_seconds)
    process_startup_seconds: float
    model_build_seconds: float
    coeff_update_seconds: float
    subproblem_solve_seconds: float
    ipc_sync_seconds: float
    recovery_seconds: float
    coordinator_overhead_seconds: float
    total_wall_seconds: float
    # Aggregate CPU work across all workers (for efficiency & imbalance inspection)
    worker_cpu_solve_seconds: float
    worker_cpu_build_seconds: float
    reused_subproblem_models: bool
    ipc_bytes_per_iter_out: int
    ipc_bytes_per_iter_in: int
    peak_worker_rss_sum_mb: float
    peak_master_rss_mb: float


@dataclass(frozen=True, slots=True)
class ParallelLagrangianSolution:
    """Complete solution of Phase 7 Parallel (or Timed Serial) Lagrangian Decomposition."""

    sku_ids: tuple[str, ...]
    horizon: int
    fulfillment_mode: str
    gamma: float
    diagnostics: ParallelLagrangianDiagnostics
    best_multipliers: Multipliers
    final_multipliers: Multipliers
    primal: PrimalRecoveryResult
    first_period_orders: dict[str, int | float]
    first_period_spending: float
    first_period_fixed_cost: float
    history: tuple[IterationRecord, ...]


def _slice_problem_shard(
    problem: MILPProblemInput,
    indices: tuple[int, ...],
) -> MILPProblemInput:
    """Construct an exact single-shard `MILPProblemInput` preserving every SKU's exact bounds.

    Keeping `purchasing_budget` and `warehouse_capacity` unchanged ensures
    `_compute_order_upper_bound` inside `SKUSubproblemSolver` produces the EXACT
    bit-for-bit identical single-SKU Gurobi MILP model as on the full problem.
    """
    return MILPProblemInput(
        sku_ids=tuple(problem.sku_ids[i] for i in indices),
        products=tuple(problem.products[i] for i in indices),
        horizon=problem.horizon,
        nominal_demand=tuple(problem.nominal_demand[i] for i in indices),
        deviation_half_width=tuple(problem.deviation_half_width[i] for i in indices),
        initial_on_hand=tuple(problem.initial_on_hand[i] for i in indices),
        initial_backorders=tuple(problem.initial_backorders[i] for i in indices),
        scheduled_pipeline_arrivals=tuple(problem.scheduled_pipeline_arrivals[i] for i in indices),
        existing_pipeline_beyond_horizon=tuple(problem.existing_pipeline_beyond_horizon[i] for i in indices),
        purchasing_budget=problem.purchasing_budget,
        warehouse_capacity=problem.warehouse_capacity,
        fulfillment_mode=problem.fulfillment_mode,
        terminal=problem.terminal,
        allow_shortage=problem.allow_shortage,
        enforce_terminal_zero=problem.enforce_terminal_zero,
        enforce_moq_and_pack=problem.enforce_moq_and_pack,
        enforce_integrality=problem.enforce_integrality,
        enforce_arrival_capacity=problem.enforce_arrival_capacity,
        capacity_slack_penalty=problem.capacity_slack_penalty,
        include_purchase_in_objective=problem.include_purchase_in_objective,
        use_operating_loss_objective=problem.use_operating_loss_objective,
    )


def _compute_balanced_shards(n_skus: int, n_workers: int) -> list[tuple[int, ...]]:
    """Partition `0..n_skus-1` into up to `n_workers` contiguous balanced non-empty shards."""
    eff_w = min(n_workers, n_skus)
    base, rem = divmod(n_skus, eff_w)
    shards: list[tuple[int, ...]] = []
    cur = 0
    for w in range(eff_w):
        sz = base + (1 if w < rem else 0)
        shards.append(tuple(range(cur, cur + sz)))
        cur += sz
    return shards


def _worker_main(
    conn: Connection,
    shard_problem: MILPProblemInput,
    gamma: float,
    solver_cfg: SolverConfig,
    lead_times_shard: tuple[int, ...] | None,
) -> None:
    """Top-level Windows `spawn`-safe persistent worker loop.

    Holds ONE isolated `gurobipy.Env` (`Threads=1`) and builds its sharded
    `SKUSubproblemSolver` models ONCE. On each iteration receives a flat `3*H` float tuple
    and returns `(bound_sum, val_sum, q_arr, oh_arr, upd_s, solve_s, rss_mb)`.
    """
    proc = psutil.Process(os.getpid())
    h = shard_problem.horizon
    n_local = len(shard_problem.sku_ids)

    # Guarantee strict single-threaded Gurobi inside every worker process
    worker_solver_cfg = SolverConfig(
        mip_gap=solver_cfg.mip_gap,
        time_limit_seconds=solver_cfg.time_limit_seconds,
        threads=1,
        seed=solver_cfg.seed,
        output_flag=0,
        feasibility_tol=solver_cfg.feasibility_tol,
        int_feas_tol=solver_cfg.int_feas_tol,
        optimality_tol=solver_cfg.optimality_tol,
    )

    solvers: list[SKUSubproblemSolver] = []
    try:
        with silent_gurobi_env(worker_solver_cfg) as env:
            t_b0 = perf_counter()
            for local_i in range(n_local):
                solvers.append(
                    SKUSubproblemSolver(
                        env,
                        shard_problem,
                        local_i,
                        gamma,
                        worker_solver_cfg,
                        lead_time_override=(
                            lead_times_shard[local_i] if lead_times_shard is not None else None
                        ),
                    )
                )
            build_s = perf_counter() - t_b0
            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            conn.send(("READY", build_s, rss_mb))

            while True:
                msg = conn.recv()
                cmd = msg[0]
                if cmd == "STOP":
                    counts = tuple(s.solve_count for s in solvers)
                    conn.send(("STOPPED", counts))
                    break
                if cmd == "SOLVE":
                    flat_lam: tuple[float, ...] = msg[1]
                    mult = Multipliers(
                        budget=flat_lam[0:h],
                        cap_end=flat_lam[h : 2 * h],
                        cap_peak=flat_lam[2 * h : 3 * h],
                    )
                    q_arr = np.empty((n_local, h), dtype=np.float64)
                    oh_arr = np.empty((n_local, h), dtype=np.float64)
                    bounds = np.empty(n_local, dtype=np.float64)
                    vals = np.empty(n_local, dtype=np.float64)
                    upd_tot = 0.0
                    solve_tot = 0.0
                    for local_i, solver in enumerate(solvers):
                        res, upd_t = solver.solve(mult)
                        upd_tot += upd_t
                        solve_tot += res.solve_time_seconds
                        bounds[local_i] = res.objective_bound
                        vals[local_i] = res.objective_value
                        q_arr[local_i, :] = res.order_quantities
                        oh_arr[local_i, :] = res.on_hand
                    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
                    # Return compact 1D bound/val vectors + (q, H) float64 arrays only (ZERO Gurobi objects)
                    conn.send(
                        (
                            "RESULT",
                            bounds,
                            vals,
                            q_arr,
                            oh_arr,
                            upd_tot,
                            solve_tot,
                            rss_mb,
                        )
                    )
                else:
                    raise ValueError(f"Unknown worker command: {cmd}")
    except BaseException as exc:  # pragma: no cover - defensive error propagation
        try:
            conn.send(("ERROR", repr(exc)))
        except Exception:
            pass
    finally:
        for s in solvers:
            try:
                s.dispose()
            except Exception:
                pass
        solvers.clear()
        try:
            conn.close()
        except Exception:
            pass


class PersistentWorkerPool:
    """Context-managed persistent multiprocessing pool for SKU-level Lagrangian subproblems.

    Spawns `eff_workers = min(n_workers, n_skus)` persistent child processes using Windows-safe
    `spawn` start method. Guarantees zero zombie processes on normal exit or exception.
    """

    def __init__(
        self,
        problem: MILPProblemInput,
        gamma: float,
        solver_cfg: SolverConfig,
        n_workers: int,
        *,
        lead_times_override: tuple[int, ...] | None = None,
    ) -> None:
        self.problem = problem
        self.gamma = float(gamma)
        self.solver_cfg = solver_cfg
        self.requested_workers = int(n_workers)
        self.lead_times_override = lead_times_override
        self.shards = _compute_balanced_shards(len(problem.sku_ids), self.requested_workers)
        self.effective_workers = len(self.shards)

        self._ctx = mp.get_context("spawn")
        self._procs: list[Any] = []
        self._conns: list[Connection] = []
        self._entered = False

        self.process_startup_seconds: float = 0.0
        self.model_build_wall_seconds: float = 0.0
        self.worker_cpu_build_seconds: float = 0.0
        self.peak_worker_rss_sum_mb: float = 0.0
        self.worker_solve_counts: list[int] = []
        self.ipc_bytes_out_per_iter: int = 3 * problem.horizon * 8 * self.effective_workers
        self.ipc_bytes_in_per_iter: int = (
            len(problem.sku_ids) * (problem.horizon * 2 + 2) * 8 + self.effective_workers * 3 * 8
        )

    @property
    def active_pids(self) -> list[int]:
        return [p.pid for p in self._procs if p.pid is not None and p.is_alive()]

    def __enter__(self) -> PersistentWorkerPool:
        t0 = perf_counter()
        try:
            for shard in self.shards:
                shard_prob = _slice_problem_shard(self.problem, shard)
                lt_shard = (
                    tuple(self.lead_times_override[i] for i in shard)
                    if self.lead_times_override is not None
                    else None
                )
                parent_conn, child_conn = self._ctx.Pipe(duplex=True)
                proc = self._ctx.Process(
                    target=_worker_main,
                    args=(child_conn, shard_prob, self.gamma, self.solver_cfg, lt_shard),
                    daemon=False,
                )
                proc.start()
                child_conn.close()
                self._procs.append(proc)
                self._conns.append(parent_conn)

            build_times: list[float] = []
            rss_vals: list[float] = []
            for conn in self._conns:
                reply = conn.recv()
                if reply[0] == "ERROR":
                    raise RuntimeError(f"Worker startup failed: {reply[1]}")
                check(reply[0] == "READY", f"Unexpected worker handshake: {reply[0]}")
                build_times.append(float(reply[1]))
                rss_vals.append(float(reply[2]))

            total_init_wall = perf_counter() - t0
            self.worker_cpu_build_seconds = fsum(build_times)
            self.model_build_wall_seconds = min(total_init_wall, max(build_times))
            self.process_startup_seconds = max(0.0, total_init_wall - self.model_build_wall_seconds)
            self.peak_worker_rss_sum_mb = max(self.peak_worker_rss_sum_mb, fsum(rss_vals))
            self._entered = True
            return self
        except BaseException:
            self._shutdown(graceful=False)
            raise

    def solve_all(
        self,
        multipliers: Multipliers,
    ) -> tuple[float, float, np.ndarray, np.ndarray, float, float, float, float]:
        """Broadcast `3*H` float multipliers to all workers and gather compact `(q, H)` arrays.

        Returns:
            (dual_lb_bound, dual_lb_val, q_mat_np, oh_mat_np,
             crit_upd_s, crit_solve_s, ipc_sync_s, worker_cpu_solve_s)
        """
        check(self._entered, "PersistentWorkerPool must be entered via context manager")
        flat_lam: tuple[float, ...] = (
            *multipliers.budget,
            *multipliers.cap_end,
            *multipliers.cap_peak,
        )

        t0 = perf_counter()
        for conn in self._conns:
            conn.send(("SOLVE", flat_lam))

        bound_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
        q_chunks: list[np.ndarray] = []
        oh_chunks: list[np.ndarray] = []
        upd_list: list[float] = []
        solve_list: list[float] = []
        rss_list: list[float] = []

        for conn in self._conns:
            reply = conn.recv()
            if reply[0] == "ERROR":
                raise RuntimeError(f"Worker solve failed: {reply[1]}")
            check(reply[0] == "RESULT", f"Unexpected worker reply: {reply[0]}")
            bound_chunks.append(reply[1])
            val_chunks.append(reply[2])
            q_chunks.append(reply[3])
            oh_chunks.append(reply[4])
            upd_list.append(float(reply[5]))
            solve_list.append(float(reply[6]))
            rss_list.append(float(reply[7]))

        iter_wall = perf_counter() - t0
        self.peak_worker_rss_sum_mb = max(self.peak_worker_rss_sum_mb, fsum(rss_list))

        # Critical-path worker timing decomposition (additive: crit_upd + crit_solve + ipc == iter_wall)
        totals = [u + s for u, s in zip(upd_list, solve_list, strict=True)]
        slow_idx = max(range(len(totals)), key=lambda idx: totals[idx])
        slow_tot = totals[slow_idx]
        if slow_tot > iter_wall and slow_tot > 0.0:
            scale = iter_wall / slow_tot
            crit_upd_s = upd_list[slow_idx] * scale
            crit_solve_s = solve_list[slow_idx] * scale
            ipc_sync_s = 0.0
        else:
            crit_upd_s = upd_list[slow_idx]
            crit_solve_s = solve_list[slow_idx]
            ipc_sync_s = max(0.0, iter_wall - slow_tot)

        q_full = np.vstack(q_chunks)
        oh_full = np.vstack(oh_chunks)

        # Canonical-order fsum guarantees bit-exact IEEE-754 parity with serial SKUSubproblemPool
        phi = compute_lagrangian_constant(self.problem, multipliers)
        dual_lb_bound = phi + fsum(np.concatenate(bound_chunks).tolist())
        dual_lb_val = phi + fsum(np.concatenate(val_chunks).tolist())
        worker_cpu_solve_s = fsum(solve_list)
        return (
            dual_lb_bound,
            dual_lb_val,
            q_full,
            oh_full,
            crit_upd_s,
            crit_solve_s,
            ipc_sync_s,
            worker_cpu_solve_s,
        )

    def _shutdown(self, *, graceful: bool) -> None:
        self.worker_solve_counts = []
        if graceful:
            for conn in self._conns:
                try:
                    conn.send(("STOP", None))
                except Exception:
                    pass
            for conn in self._conns:
                try:
                    if conn.poll(5.0):
                        reply = conn.recv()
                        if reply[0] == "STOPPED":
                            self.worker_solve_counts.extend(int(c) for c in reply[1])
                except Exception:
                    pass

        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()

        for proc in self._procs:
            try:
                proc.join(timeout=5.0 if graceful else 1.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1.0)
            except Exception:
                pass
        self._procs.clear()
        self._entered = False

    def __exit__(self, exc_type, exc, tb) -> None:
        self._shutdown(graceful=(exc_type is None))


def _extract_first_period_orders(
    problem: MILPProblemInput,
    q_mat: tuple[tuple[float, ...], ...],
) -> tuple[dict[str, int | float], float, float]:
    plan: dict[str, int | float] = {}
    spend = 0.0
    fixed = 0.0
    for i, sku in enumerate(problem.sku_ids):
        p = problem.products[i]
        raw = q_mat[i][0]
        if raw <= 1e-7:
            continue
        val: int | float = (
            int(round(raw)) if (problem.enforce_integrality and not p.is_divisible) else float(raw)
        )
        if val > 0:
            plan[sku] = val
            spend += p.purchase_cost * val
            fixed += p.fixed_order_cost
    return plan, spend, fixed


def _wrap_compact_subresults(
    problem: MILPProblemInput,
    q_arr: np.ndarray,
    oh_arr: np.ndarray,
) -> list[SubproblemResult]:
    """Reconstruct minimal `SubproblemResult` containers for Phase 6 `compute_subgradient` reuse."""
    zeros_h = (0.0,) * problem.horizon
    zeros_int = (0,) * problem.horizon
    q_list = q_arr.tolist()
    oh_list = oh_arr.tolist()
    return [
        SubproblemResult(
            sku_index=i,
            sku_id=problem.sku_ids[i],
            status_code=2,
            status_name="OPTIMAL",
            objective_value=0.0,
            objective_bound=0.0,
            order_quantities=tuple(q_list[i]),
            order_indicators=zeros_int,
            on_hand=tuple(oh_list[i]),
            shortage=zeros_h,
            robust_shortage=zeros_h,
            solve_time_seconds=0.0,
        )
        for i in range(len(problem.sku_ids))
    ]


def solve_lagrangian_parallel(
    problem: MILPProblemInput,
    gamma: float = 0.0,
    cfg: ParallelLagrangianConfig = ParallelLagrangianConfig(),
    *,
    initial_multipliers: Multipliers | None = None,
    lead_times_override: tuple[int, ...] | None = None,
) -> ParallelLagrangianSolution:
    """Solve B4 (gamma=0) or B5 (gamma>0) via persistent multi-process or timed serial LR.

    When `cfg.use_multiprocessing=True`, launches `min(cfg.n_workers, N)` persistent Gurobi
    worker processes (`Threads=1` each). When `cfg.use_multiprocessing=False`, executes single-
    process serial `SKUSubproblemPool` (`Threads=1`) under the exact same iteration loop,
    time limit, adaptive recovery policy, and diagnostic schema for 100% fair comparison.
    """
    t_wall0 = perf_counter()
    master_proc = psutil.Process(os.getpid())
    peak_master_rss_mb = master_proc.memory_info().rss / (1024.0 * 1024.0)

    base_cfg = cfg.base
    h = problem.horizon
    n_skus = len(problem.sku_ids)
    l_vec = (
        lead_times_override
        if lead_times_override is not None
        else tuple(int(p.lead_time) for p in problem.products)
    )
    beta_table = precompute_beta_table(problem, gamma, l_vec)

    multipliers = initial_multipliers if initial_multipliers is not None else Multipliers.zeros(h)
    best_multipliers = multipliers
    best_dual_lb = float("-inf")
    best_primal: PrimalRecoveryResult | None = None
    best_q_cand: list[list[float]] | None = None

    beta = base_cfg.initial_beta
    no_improve = 0
    prev_dir = None

    process_startup_s = 0.0
    model_build_s = 0.0
    worker_cpu_build_s = 0.0
    total_coeff_update_s = 0.0
    total_solve_s = 0.0
    total_ipc_sync_s = 0.0
    total_recovery_s = 0.0
    worker_cpu_solve_s = 0.0
    peak_worker_rss_sum_mb = 0.0
    ipc_bytes_out = 0
    ipc_bytes_in = 0
    reused_ok = False
    hit_time_limit = False

    records: list[IterationRecord] = []
    stop_reason = "max_iterations"

    if cfg.use_multiprocessing:
        pool_cm: Any = PersistentWorkerPool(
            problem,
            gamma,
            base_cfg.subproblem_solver,
            cfg.n_workers,
            lead_times_override=lead_times_override,
        )
    else:
        serial_solver_cfg = SolverConfig(
            mip_gap=base_cfg.subproblem_solver.mip_gap,
            time_limit_seconds=base_cfg.subproblem_solver.time_limit_seconds,
            threads=1,
            seed=base_cfg.subproblem_solver.seed,
            output_flag=0,
            feasibility_tol=base_cfg.subproblem_solver.feasibility_tol,
            int_feas_tol=base_cfg.subproblem_solver.int_feas_tol,
            optimality_tol=base_cfg.subproblem_solver.optimality_tol,
        )
        pool_cm = SKUSubproblemPool(
            problem,
            gamma,
            serial_solver_cfg,
            lead_times_override=lead_times_override,
        )

    with pool_cm as pool:
        if cfg.use_multiprocessing:
            process_startup_s = pool.process_startup_seconds
            model_build_s = pool.model_build_wall_seconds
            worker_cpu_build_s = pool.worker_cpu_build_seconds
            ipc_bytes_out = pool.ipc_bytes_out_per_iter
            ipc_bytes_in = pool.ipc_bytes_in_per_iter
        else:
            model_build_s = pool.total_build_seconds
            worker_cpu_build_s = pool.total_build_seconds

        for k in range(1, base_cfg.max_iterations + 1):
            if k > 1 and (perf_counter() - t_wall0) >= cfg.time_limit_seconds:
                stop_reason = "time_limit"
                hit_time_limit = True
                break

            if cfg.use_multiprocessing:
                (
                    dual_lb,
                    _dual_val,
                    q_arr,
                    oh_arr,
                    upd_t,
                    solve_t,
                    ipc_t,
                    w_cpu_s,
                ) = pool.solve_all(multipliers)
                total_coeff_update_s += upd_t
                total_solve_s += solve_t
                total_ipc_sync_s += ipc_t
                worker_cpu_solve_s += w_cpu_s
                sub_res = _wrap_compact_subresults(problem, q_arr, oh_arr)
                cand_q = q_arr.tolist()
            else:
                dual_lb, _dual_val, sub_res, upd_t, solve_t = pool.solve_all(multipliers)
                ipc_t = 0.0
                total_coeff_update_s += upd_t
                total_solve_s += solve_t
                worker_cpu_solve_s += solve_t
                cand_q = [list(r.order_quantities) for r in sub_res]

            subgrad = compute_subgradient(problem, sub_res, multipliers, lead_times=l_vec)

            if dual_lb > best_dual_lb + 1e-8:
                best_dual_lb = dual_lb
                best_multipliers = multipliers
                best_q_cand = cand_q
                no_improve = 0
            else:
                no_improve += 1

            run_rec = (
                (k == 1)
                or (k % base_cfg.recovery_interval == 0)
                or (subgrad.max_coupling_violation <= 1e-7)
            )
            rec_ub: float | None = None
            rec_t = 0.0
            if run_rec:
                primal_k = recover_feasible_solution_scalable(
                    problem,
                    cand_q,
                    beta_table,
                    gamma,
                    multipliers,
                    lead_times=l_vec,
                    enable_polish=base_cfg.enable_local_polish,
                    mode=cfg.recovery_mode,
                    deep=False,
                )
                rec_t = primal_k.recovery_time_seconds
                total_recovery_s += rec_t
                rec_ub = primal_k.objective_value
                if primal_k.is_feasible and (
                    best_primal is None or primal_k.objective_value < best_primal.objective_value
                ):
                    best_primal = primal_k

            peak_master_rss_mb = max(
                peak_master_rss_mb, master_proc.memory_info().rss / (1024.0 * 1024.0)
            )

            assert best_primal is not None
            best_ub = best_primal.objective_value
            rel_gap = max(0.0, best_ub - best_dual_lb) / max(1.0, abs(best_ub))

            if (
                subgrad.max_coupling_violation <= 1e-7
                and subgrad.complementary_slackness_err <= 1e-5
            ):
                records.append(
                    IterationRecord(
                        iteration=k,
                        dual_lb=dual_lb,
                        best_dual_lb=best_dual_lb,
                        primal_ub=rec_ub,
                        best_primal_ub=best_ub,
                        optimality_gap=rel_gap,
                        max_budget_violation=subgrad.max_budget_violation,
                        max_cap_end_violation=subgrad.max_cap_end_violation,
                        max_cap_peak_violation=subgrad.max_cap_peak_violation,
                        max_coupling_violation=subgrad.max_coupling_violation,
                        subgradient_norm=subgrad.raw_norm,
                        active_subgradient_norm=subgrad.active_norm,
                        beta=beta,
                        step_size=0.0,
                        lambda_budget=multipliers.budget,
                        lambda_cap_end=multipliers.cap_end,
                        lambda_cap_peak=multipliers.cap_peak,
                        iter_solve_seconds=solve_t + upd_t + ipc_t,
                        iter_recovery_seconds=rec_t,
                    )
                )
                stop_reason = "exact_complementary_slackness"
                break

            if rel_gap <= base_cfg.target_gap:
                records.append(
                    IterationRecord(
                        iteration=k,
                        dual_lb=dual_lb,
                        best_dual_lb=best_dual_lb,
                        primal_ub=rec_ub,
                        best_primal_ub=best_ub,
                        optimality_gap=rel_gap,
                        max_budget_violation=subgrad.max_budget_violation,
                        max_cap_end_violation=subgrad.max_cap_end_violation,
                        max_cap_peak_violation=subgrad.max_cap_peak_violation,
                        max_coupling_violation=subgrad.max_coupling_violation,
                        subgradient_norm=subgrad.raw_norm,
                        active_subgradient_norm=subgrad.active_norm,
                        beta=beta,
                        step_size=0.0,
                        lambda_budget=multipliers.budget,
                        lambda_cap_end=multipliers.cap_end,
                        lambda_cap_peak=multipliers.cap_peak,
                        iter_solve_seconds=solve_t + upd_t + ipc_t,
                        iter_recovery_seconds=rec_t,
                    )
                )
                stop_reason = "target_gap_reached"
                break

            if no_improve >= base_cfg.no_improve_limit:
                beta = max(base_cfg.min_beta, beta * base_cfg.beta_decay)
                no_improve = 0

            next_mult, step_sz, prev_dir = polyak_multiplier_update(
                problem,
                multipliers,
                subgrad,
                dual_lb,
                best_ub,
                beta,
                base_cfg,
                prev_dir,
            )

            records.append(
                IterationRecord(
                    iteration=k,
                    dual_lb=dual_lb,
                    best_dual_lb=best_dual_lb,
                    primal_ub=rec_ub,
                    best_primal_ub=best_ub,
                    optimality_gap=rel_gap,
                    max_budget_violation=subgrad.max_budget_violation,
                    max_cap_end_violation=subgrad.max_cap_end_violation,
                    max_cap_peak_violation=subgrad.max_cap_peak_violation,
                    max_coupling_violation=subgrad.max_coupling_violation,
                    subgradient_norm=subgrad.raw_norm,
                    active_subgradient_norm=subgrad.active_norm,
                    beta=beta,
                    step_size=step_sz,
                    lambda_budget=multipliers.budget,
                    lambda_cap_end=multipliers.cap_end,
                    lambda_cap_peak=multipliers.cap_peak,
                    iter_solve_seconds=solve_t + upd_t + ipc_t,
                    iter_recovery_seconds=rec_t,
                )
            )

            multipliers = next_mult
            if step_sz <= base_cfg.min_step_size and k >= 5:
                stop_reason = "step_size_below_threshold"
                break

        if not cfg.use_multiprocessing:
            reused_ok = all(s.solve_count == len(records) for s in pool.solvers)
        else:
            peak_worker_rss_sum_mb = pool.peak_worker_rss_sum_mb

    if cfg.use_multiprocessing:
        reused_ok = (
            len(pool_cm.worker_solve_counts) == n_skus
            and all(c == len(records) for c in pool_cm.worker_solve_counts)
        )

    # Final primal polish at best_multipliers (Task 1 item 4)
    rem_time = cfg.time_limit_seconds - (perf_counter() - t_wall0)
    if (
        cfg.final_recovery_at_best
        and best_q_cand is not None
        and stop_reason not in ("exact_complementary_slackness", "target_gap_reached")
    ):
        final_primal = recover_feasible_solution_scalable(
            problem,
            best_q_cand,
            beta_table,
            gamma,
            best_multipliers,
            lead_times=l_vec,
            enable_polish=base_cfg.enable_local_polish,
            mode=cfg.recovery_mode,
            deep=(not hit_time_limit and rem_time > 3.0),
        )
        total_recovery_s += final_primal.recovery_time_seconds
        if final_primal.is_feasible and (
            best_primal is None or final_primal.objective_value < best_primal.objective_value
        ):
            best_primal = final_primal

    assert best_primal is not None
    peak_master_rss_mb = max(
        peak_master_rss_mb, master_proc.memory_info().rss / (1024.0 * 1024.0)
    )
    total_wall_s = perf_counter() - t_wall0

    accounted = (
        process_startup_s
        + model_build_s
        + total_coeff_update_s
        + total_solve_s
        + total_ipc_sync_s
        + total_recovery_s
    )
    coord_overhead_s = max(0.0, total_wall_s - accounted)

    first_orders, first_spend, first_fixed = _extract_first_period_orders(
        problem, best_primal.order_quantities
    )
    abs_gap = max(0.0, best_primal.objective_value - best_dual_lb)
    rel_gap_final = abs_gap / max(1.0, abs(best_primal.objective_value))

    eff_workers = (
        min(cfg.n_workers, n_skus) if cfg.use_multiprocessing else 1
    )
    diag = ParallelLagrangianDiagnostics(
        model_type="Lagrangian_B5" if gamma > 1e-12 else "Lagrangian_B4",
        solver_mode="Lagrangian_Parallel" if cfg.use_multiprocessing else "Lagrangian_Serial",
        n_workers=eff_workers,
        gamma=float(gamma),
        n_skus=n_skus,
        horizon=h,
        iterations=len(records),
        stop_reason=stop_reason,
        hit_time_limit=hit_time_limit,
        best_dual_lb=best_dual_lb,
        best_primal_ub=best_primal.objective_value,
        absolute_gap=abs_gap,
        relative_gap=rel_gap_final,
        max_lambda_budget=max(best_multipliers.budget),
        max_lambda_cap_end=max(best_multipliers.cap_end),
        max_lambda_cap_peak=max(best_multipliers.cap_peak),
        process_startup_seconds=process_startup_s,
        model_build_seconds=model_build_s,
        coeff_update_seconds=total_coeff_update_s,
        subproblem_solve_seconds=total_solve_s,
        ipc_sync_seconds=total_ipc_sync_s,
        recovery_seconds=total_recovery_s,
        coordinator_overhead_seconds=coord_overhead_s,
        total_wall_seconds=total_wall_s,
        worker_cpu_solve_seconds=worker_cpu_solve_s,
        worker_cpu_build_seconds=worker_cpu_build_s,
        reused_subproblem_models=reused_ok,
        ipc_bytes_per_iter_out=ipc_bytes_out,
        ipc_bytes_per_iter_in=ipc_bytes_in,
        peak_worker_rss_sum_mb=peak_worker_rss_sum_mb,
        peak_master_rss_mb=peak_master_rss_mb,
    )

    return ParallelLagrangianSolution(
        sku_ids=problem.sku_ids,
        horizon=h,
        fulfillment_mode=problem.fulfillment_mode,
        gamma=float(gamma),
        diagnostics=diag,
        best_multipliers=best_multipliers,
        final_multipliers=multipliers,
        primal=best_primal,
        first_period_orders=first_orders,
        first_period_spending=first_spend,
        first_period_fixed_cost=first_fixed,
        history=tuple(records),
    )
