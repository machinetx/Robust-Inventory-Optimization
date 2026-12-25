"""Phase 7 Automated Unit & Property Tests (Persistent Multi-Process Parallel Decomposition).

Covers:
1. Serial vs Parallel bit-exact numerical equivalence (<= 1e-10) on Period 200 12-SKU B4 & B5.
2. PersistentWorkerPool clean context-manager teardown & zero zombie processes (normal & exception).
3. Model build-once reuse invariance & minimal IPC payload contract (zero Gurobi objects over IPC).
4. Fast O(H) prefix-sum SKU evaluator exact mathematical parity vs Phase 6 `evaluate_sku_exact`.
5. Synthetic multi-scale generator reproducibility, heterogeneity, active MOQ/fixed-cost binaries,
   and genuine tight coupling verification at lambda = 0.
6. Multi-scale weak duality zero-violation & 100% primal constraint satisfaction (B4 & B5).
7. Adaptive recovery_interval, final recovery at best_multipliers, and global time_limit handling.
8. Strict Testing-period seal (zero access to Periods 226-277).
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

import psutil

from src.decision_context import build_context
from src.decomposition.contracts import LagrangianConfig
from src.decomposition.recovery import evaluate_sku_exact, precompute_beta_table
from src.freeze import load_frozen
from src.optimization.contracts import OptimizationConfig, SolverConfig
from src.optimization.deterministic_milp import solve_deterministic_milp
from src.optimization.forecast_inputs import build_milp_input_from_context
from src.optimization.robust_milp import solve_robust_milp
from src.parallel_decomposition import (
    ParallelLagrangianConfig,
    PersistentWorkerPool,
    SyntheticScaleConfig,
    generate_scaled_instance,
    load_ca1_empirical_parent_pool,
    solve_lagrangian_parallel,
    verify_instance_tightness,
    verify_primal_constraints_exact,
    verify_serial_vs_parallel_equivalence,
)
from src.parallel_decomposition.fast_recovery import _FastSKUEval
from src.simulation.engine import Engine
from src.simulation.state import LOST, Scenario

ROOT = Path(__file__).resolve().parent.parent


class Phase7ParallelDecompositionTests(unittest.TestCase):
    """Comprehensive verification suite for Phase 7 parallel decomposition & scalability."""

    @classmethod
    def setUpClass(cls) -> None:
        snap, history = load_frozen(ROOT)
        cls.case = Scenario.from_snapshot(snap)
        cls.history = history
        eng = Engine(cls.case, mode=LOST)
        eng.begin_period(200)
        cls.ctx200 = build_context(history, eng)
        cls.prob_b4_p200 = build_milp_input_from_context(
            cls.ctx200,
            OptimizationConfig(policy_id="B4", horizon=8, fulfillment_mode=LOST, gamma=0.0),
        )
        cls.prob_b5_p200 = build_milp_input_from_context(
            cls.ctx200,
            OptimizationConfig(
                policy_id="B5", horizon=8, fulfillment_mode=LOST, gamma=1.0, deviation_scale=1.0
            ),
        )
        cls.parent_pool = load_ca1_empirical_parent_pool(ROOT)

    def test_01_serial_vs_parallel_exact_equivalence_b4(self) -> None:
        """B4 Period 200 12-SKU: Serial vs Parallel (W=2, 4) exact equivalence <= 1e-10."""
        cfg = LagrangianConfig(max_iterations=20)
        rows = verify_serial_vs_parallel_equivalence(
            self.prob_b4_p200, 0.0, "B4", worker_counts=(2, 4), lag_cfg=cfg, tol=1e-10
        )
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(r["status"], "PASS", msg=f"Failed B4 equiv W={r['n_workers']}: {r}")
            self.assertLessEqual(r["max_overall_abs_error"], 1e-10)
            self.assertTrue(r["iterations_match"])
            self.assertTrue(r["first_period_orders_exact"])
            self.assertTrue(r["reused_subproblem_models"])

    def test_02_serial_vs_parallel_exact_equivalence_b5(self) -> None:
        """B5 (G=1.0, k=1.0) Period 200 12-SKU: Serial vs Parallel (W=2, 4) <= 1e-10."""
        cfg = LagrangianConfig(max_iterations=15)
        rows = verify_serial_vs_parallel_equivalence(
            self.prob_b5_p200, 1.0, "B5_G1.0_K1.0", worker_counts=(2, 4), lag_cfg=cfg, tol=1e-10
        )
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(r["status"], "PASS", msg=f"Failed B5 equiv W={r['n_workers']}: {r}")
            self.assertLessEqual(r["max_overall_abs_error"], 1e-10)
            self.assertTrue(r["iterations_match"])
            self.assertTrue(r["first_period_orders_exact"])
            self.assertTrue(r["reused_subproblem_models"])

    def test_03_worker_pool_clean_teardown_normal_and_exception(self) -> None:
        """PersistentWorkerPool leaves zero live/zombie child processes on normal & error exit."""
        solver_cfg = SolverConfig(mip_gap=1e-4, time_limit_seconds=5.0, threads=1, seed=42)
        proc = psutil.Process(os.getpid())
        before_pids = {c.pid for c in proc.children(recursive=True)}

        # Normal exit
        with PersistentWorkerPool(self.prob_b4_p200, 0.0, solver_cfg, n_workers=3) as pool:
            worker_pids = set(pool.active_pids)
            self.assertEqual(len(worker_pids), 3)
            self.assertEqual(pool.ipc_bytes_out_per_iter, 3 * 8 * 8 * 3)
        for pid in worker_pids:
            self.assertFalse(psutil.pid_exists(pid), f"Worker PID {pid} survived normal exit")

        # Exception inside context manager
        worker_pids_err: set[int] = set()
        with self.assertRaises(RuntimeError):
            with PersistentWorkerPool(self.prob_b4_p200, 0.0, solver_cfg, n_workers=2) as pool:
                worker_pids_err = set(pool.active_pids)
                self.assertEqual(len(worker_pids_err), 2)
                raise RuntimeError("simulated coordinator failure")
        for pid in worker_pids_err:
            self.assertFalse(psutil.pid_exists(pid), f"Worker PID {pid} survived exception exit")

        after_pids = {c.pid for c in proc.children(recursive=True)}
        self.assertEqual(after_pids - before_pids, set())

    def test_04_fast_sku_evaluator_exact_parity_with_phase6(self) -> None:
        """Fast O(H) prefix-sum SKU evaluator matches Phase 6 evaluate_sku_exact <= 1e-11."""
        for gamma, prob in ((0.0, self.prob_b4_p200), (1.0, self.prob_b5_p200)):
            beta_table = precompute_beta_table(prob, gamma)
            for i in range(len(prob.sku_ids)):
                li = int(prob.products[i].lead_time)
                ev = _FastSKUEval(prob, i, beta_table[i], gamma, li)
                d0 = prob.nominal_demand[i][0]
                test_plans = [
                    [0.0] * 8,
                    [round(d0 * 2.0), 0.0, round(d0 * 2.5), 0.0, round(d0 * 1.5), 0.0, 0.0, 0.0],
                    [round(d0 * 0.8), round(d0 * 1.1), 0.0, round(d0 * 2.0), 0.0, round(d0 * 1.2), 0.0, 0.0],
                ]
                for q_i in test_plans:
                    ref = evaluate_sku_exact(prob, i, q_i, beta_table[i], gamma, lead_time=li)
                    fast_obj, fast_oh = ev.eval_obj_and_oh(q_i)
                    self.assertLessEqual(abs(fast_obj - ref[0]), 1e-11)
                    for a, b in zip(fast_oh, ref[7], strict=True):
                        self.assertLessEqual(abs(a - b), 1e-11)

    def test_05_synthetic_generator_reproducibility_and_tight_coupling(self) -> None:
        """Synthetic multi-scale generator is deterministic, heterogeneous, and tightly coupled."""
        for n in (12, 50, 100):
            cfg = SyntheticScaleConfig(n_skus=n, horizon=8, seed=202607)
            inst1 = generate_scaled_instance(cfg, parent_pool=self.parent_pool, root=ROOT)
            inst2 = generate_scaled_instance(cfg, parent_pool=self.parent_pool, root=ROOT)
            self.assertEqual(inst1.problem, inst2.problem)
            self.assertIn("synthetic_scalability_benchmark", inst1.provenance)
            self.assertEqual(inst1.active_binary_vars, n * 7)
            self.assertGreater(inst1.max_cv, inst1.min_cv)
            self.assertLessEqual(inst1.opening_capacity_utilization, 0.85)

            tight = verify_instance_tightness(inst1, gamma=0.0)
            self.assertTrue(tight["tight_coupling_verified"], msg=f"Tightness failed N={n}: {tight}")
            self.assertTrue(tight["all_fixed_costs_positive"])
            self.assertTrue(tight["all_moq_positive"])
            self.assertGreater(tight["uncoupled_max_budget_ratio"], 1.5)

    def test_06_multiscale_weak_duality_and_primal_feasibility_vs_monolithic(self) -> None:
        """Zero weak-duality violations & 100% constraint satisfaction vs Monolithic on synthetic B4/B5."""
        mono_cfg = SolverConfig(mip_gap=0.01, time_limit_seconds=20.0, threads=2, seed=42)
        for n in (12, 24):
            inst = generate_scaled_instance(
                SyntheticScaleConfig(n_skus=n, horizon=8, seed=202607),
                parent_pool=self.parent_pool,
                root=ROOT,
            )
            prob = inst.problem
            for g in (0.0, 1.0):
                mono = (
                    solve_deterministic_milp(prob, mono_cfg)
                    if g == 0.0
                    else solve_robust_milp(prob, g, mono_cfg)
                )
                par_cfg = ParallelLagrangianConfig(
                    base=LagrangianConfig(max_iterations=18, recovery_interval=4),
                    n_workers=2,
                    use_multiprocessing=True,
                    time_limit_seconds=30.0,
                    recovery_mode="scalable",
                    final_recovery_at_best=True,
                )
                par = solve_lagrangian_parallel(prob, g, par_cfg)
                d = par.diagnostics

                # Weak duality: every iteration dual LB <= monolithic UB and <= own primal UB
                for rec in par.history:
                    self.assertLessEqual(rec.dual_lb, mono.diagnostics.objective_value + 1e-4)
                    self.assertLessEqual(rec.dual_lb, rec.best_primal_ub + 1e-4)
                self.assertLessEqual(mono.diagnostics.objective_bound, d.best_primal_ub + 1e-4)
                self.assertTrue(d.reused_subproblem_models)

                # Independent 100% constraint verification (MOQ, pack, integer, budget, closing & peak cap)
                feas = verify_primal_constraints_exact(prob, par.primal.order_quantities, g)
                self.assertTrue(feas["is_feasible"])
                self.assertLessEqual(feas["max_budget_violation"], 1e-7)
                self.assertLessEqual(feas["max_cap_end_violation"], 1e-7)
                self.assertLessEqual(feas["max_cap_peak_violation"], 1e-7)

    def test_07_larger_scale_scalable_recovery_and_adaptive_interval(self) -> None:
        """60-SKU Parallel LR with adaptive recovery_interval maintains feasibility, reuse & additive timing."""
        inst = generate_scaled_instance(
            SyntheticScaleConfig(n_skus=60, horizon=8, seed=202607),
            parent_pool=self.parent_pool,
            root=ROOT,
        )
        par_cfg = ParallelLagrangianConfig(
            base=LagrangianConfig(max_iterations=12, recovery_interval=6),
            n_workers=2,
            use_multiprocessing=True,
            time_limit_seconds=30.0,
            recovery_mode="scalable",
            final_recovery_at_best=True,
        )
        sol = solve_lagrangian_parallel(inst.problem, 1.0, par_cfg)
        d = sol.diagnostics
        self.assertTrue(d.reused_subproblem_models)
        self.assertTrue(sol.primal.is_feasible)
        self.assertLessEqual(d.best_dual_lb, d.best_primal_ub + 1e-5)

        # Additive wall-clock timing audit: components sum to total_wall_seconds
        sum_parts = (
            d.process_startup_seconds
            + d.model_build_seconds
            + d.coeff_update_seconds
            + d.subproblem_solve_seconds
            + d.ipc_sync_seconds
            + d.recovery_seconds
            + d.coordinator_overhead_seconds
        )
        self.assertAlmostEqual(sum_parts, d.total_wall_seconds, delta=1e-6)

        feas = verify_primal_constraints_exact(inst.problem, sol.primal.order_quantities, 1.0)
        self.assertTrue(feas["is_feasible"])

    def test_08_global_time_limit_and_sealed_testing_boundary(self) -> None:
        """Global time_limit stops cleanly without hanging, and parent pool stays within Training freeze."""
        # Confirm history object keeps Testing periods 226-277 strictly sealed
        self.assertEqual(self.history.cut, 199)
        self.assertEqual(self.history.limit, 225)
        self.assertEqual(len(self.parent_pool), 12)

        # Confirm tight time_limit cleanly triggers stop_reason="time_limit"
        par_cfg = ParallelLagrangianConfig(
            base=LagrangianConfig(max_iterations=50, recovery_interval=5),
            n_workers=2,
            use_multiprocessing=True,
            time_limit_seconds=2.5,
            recovery_mode="phase6_exact",
            final_recovery_at_best=False,
        )
        sol = solve_lagrangian_parallel(self.prob_b5_p200, 1.0, par_cfg)
        self.assertTrue(sol.diagnostics.hit_time_limit)
        self.assertEqual(sol.diagnostics.stop_reason, "time_limit")
        self.assertLess(sol.diagnostics.iterations, 50)
        self.assertTrue(sol.primal.is_feasible)


if __name__ == "__main__":
    unittest.main()
