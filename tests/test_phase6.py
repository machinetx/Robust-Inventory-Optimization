"""Phase 6 Unit, Duality, Feasibility, Reuse, and Anti-Leakage Tests.

Covers Task 5 requirements:
1. Zero-multiplier separability (lambda=0) for B4 & B5 + Phase 3C WW Oracle degeneration.
2. Weak duality (0 violations across all iterations) & shadow price economic consistency.
3. Pure-heuristic Primal Feasibility Recovery (100% feasible, zero Gurobi/monolithic import).
4. Persistent subproblem model reuse invariance (`.Obj` update matches fresh model rebuild).
5. Zero future leakage under Period >= 200 sales & price perturbations.
6. Period 200 orders pass Phase 2 `Engine.submit_orders` and 24-item audit checks.
7. Phase 6 deliverable CSV integrity check.
"""

from __future__ import annotations

from copy import copy
import inspect
from pathlib import Path
import unittest

import pandas as pd

from src.decision_context import build_context
from src.decomposition import (
    LagrangianConfig,
    Multipliers,
    make_lagrangian_policy,
    recovery,
    solve_lagrangian_decomposition,
    verify_model_reuse_invariance,
    verify_subproblem_ww_degeneration,
    verify_weak_duality_against_monolithic,
    verify_zero_multiplier_separability,
)
from src.evaluation import run_period
from src.freeze import load_frozen
from src.optimization import (
    MILPProblemInput,
    OptimizationConfig,
    SolverConfig,
)
from src.simulation.engine import Engine
from src.simulation.offline_contracts import SimplifiedLotSizing
from src.simulation.state import BACK, LOST, MONEY_EPS, Product, Scenario

ROOT = Path(__file__).resolve().parent.parent


def _small_multi_sku_problem(
    budget: float = 150.0,
    capacity: float = 180.0,
    mode: str = LOST,
) -> MILPProblemInput:
    p_a = Product("SKU_A", 3.0, 4.5, 0.02, 0.25, 0.0, 12.0, 4, 1, 1, 1.0, False)
    p_b = Product("SKU_B", 5.0, 7.2, 0.03, 0.25, 0.0, 18.0, 4, 2, 1, 1.0, False)
    return MILPProblemInput(
        sku_ids=("SKU_A", "SKU_B"),
        products=(p_a, p_b),
        horizon=4,
        nominal_demand=((16.0, 18.0, 15.0, 16.0), (10.0, 12.0, 10.0, 11.0)),
        deviation_half_width=((4.0, 6.0, 5.0, 4.0), (3.0, 5.0, 4.0, 3.0)),
        initial_on_hand=(16.0, 10.0),
        initial_backorders=(0.0, 0.0),
        scheduled_pipeline_arrivals=((0.0,) * 4, (0.0,) * 4),
        existing_pipeline_beyond_horizon=(0.0, 0.0),
        purchasing_budget=(budget,) * 4,
        warehouse_capacity=(capacity,) * 4,
        fulfillment_mode=mode,
    )


class SeparabilityAndReuseTests(unittest.TestCase):
    def test_zero_multiplier_separability_b4_and_b5(self) -> None:
        """At lambda=0 (uncoupled), sum_i L_i(0) == monolithic objective within 1e-8."""
        exact = SolverConfig(mip_gap=0.0, time_limit_seconds=20.0, threads=1, seed=42)
        for mode in (LOST, BACK):
            prob = _small_multi_sku_problem(mode=mode)
            for gamma in (0.0, 1.5):
                res = verify_zero_multiplier_separability(prob, gamma, exact, tol=1e-8)
                self.assertEqual(res["status"], "PASS")
                self.assertLessEqual(res["abs_diff"], 1e-8)

    def test_subproblem_wagner_whitin_degeneration(self) -> None:
        """Single-SKU B4 subproblem must match Phase 3C Wagner-Whitin DP to oracle tolerance."""
        spec = SimplifiedLotSizing((12.0, 28.0, 6.0, 32.0, 15.0, 20.0), 4.0, 35.0, 0.15, True)
        res = verify_subproblem_ww_degeneration(spec)
        self.assertEqual(res["status"], "PASS")
        self.assertLessEqual(res["abs_diff"], 1e-8)

    def test_persistent_model_reuse_invariance(self) -> None:
        """Updating `.Obj` in-place on persistent SKU models must equal fresh model rebuilds."""
        prob = _small_multi_sku_problem(mode=LOST)
        lam_seq = [
            Multipliers.zeros(4),
            Multipliers((0.08, 0.05, 0.02, 0.0), (0.01, 0.0, 0.0, 0.0), (0.0, 0.04, 0.02, 0.0)),
            Multipliers((0.0, 0.15, 0.0, 0.0), (0.0, 0.0, 0.05, 0.0), (0.0, 0.0, 0.0, 0.03)),
        ]
        for gamma in (0.0, 1.0):
            ok, max_diff = verify_model_reuse_invariance(prob, gamma, lam_seq, tol=1e-8)
            self.assertTrue(ok, f"Model reuse mismatch for gamma={gamma}: {max_diff}")


class DualityAndRecoveryTests(unittest.TestCase):
    def test_recovery_is_pure_heuristic_no_gurobi_fallback(self) -> None:
        """Primal Feasibility Recovery must NEVER import gurobipy or call a monolithic MILP."""
        src_text = inspect.getsource(recovery)
        self.assertNotIn("gurobipy", src_text)
        self.assertNotIn("solve_deterministic_milp", src_text)
        self.assertNotIn("solve_robust_milp", src_text)

    def test_weak_duality_and_shadow_price_consistency(self) -> None:
        """Zero weak-duality violations across loose, tight-budget, and tight-capacity regimes."""
        lag_cfg = LagrangianConfig(max_iterations=35, recovery_interval=2)
        exact = SolverConfig(mip_gap=0.0, time_limit_seconds=20.0, threads=2, seed=42)

        # Loose resources -> zero shadow prices & exact 0% gap
        r_loose = verify_weak_duality_against_monolithic(
            _small_multi_sku_problem(budget=600.0, capacity=500.0, mode=LOST), 0.0, lag_cfg, exact
        )
        self.assertTrue(r_loose["weak_duality_ok"])
        self.assertEqual(r_loose["max_lambda_budget"], 0.0)
        self.assertEqual(r_loose["max_lambda_cap_peak"], 0.0)
        self.assertLessEqual(r_loose["true_gap_vs_mono"], 1e-7)

        # Tight budget -> positive budget shadow price, zero capacity multiplier
        r_bud = verify_weak_duality_against_monolithic(
            _small_multi_sku_problem(budget=115.0, capacity=500.0, mode=LOST), 1.0, lag_cfg, exact
        )
        self.assertTrue(r_bud["weak_duality_ok"])
        self.assertTrue(r_bud["primal_feasible"])
        self.assertGreater(r_bud["max_lambda_budget"], 1e-4)
        self.assertEqual(r_bud["max_lambda_cap_peak"], 0.0)
        self.assertTrue(r_bud["lag_solution"].diagnostics.reused_subproblem_models)

        # Tight capacity -> positive capacity shadow price, zero budget multiplier
        r_cap = verify_weak_duality_against_monolithic(
            _small_multi_sku_problem(budget=600.0, capacity=42.0, mode=LOST), 0.0, lag_cfg, exact
        )
        self.assertTrue(r_cap["weak_duality_ok"])
        self.assertTrue(r_cap["primal_feasible"])
        self.assertEqual(r_cap["max_lambda_budget"], 0.0)
        self.assertGreater(r_cap["max_lambda_cap_peak"] + r_cap["max_lambda_cap_end"], 1e-4)

    def test_primal_recovery_strict_feasibility_with_pack_and_moq(self) -> None:
        """Recovered primal plans must satisfy integrality, MOQ, pack multiple, budget & capacity."""
        prob = _small_multi_sku_problem(budget=105.0, capacity=50.0, mode=BACK)
        lag_cfg = LagrangianConfig(max_iterations=25, recovery_interval=2)
        sol = solve_lagrangian_decomposition(prob, gamma=1.0, cfg=lag_cfg)
        pr = sol.primal
        self.assertTrue(pr.is_feasible)
        self.assertLessEqual(pr.max_budget_violation, 1e-7)
        self.assertLessEqual(pr.max_cap_end_violation, 1e-7)
        self.assertLessEqual(pr.max_cap_peak_violation, 1e-7)
        for i, p in enumerate(prob.products):
            for tau in range(prob.horizon):
                q = pr.order_quantities[i][tau]
                if q > 1e-7:
                    self.assertGreaterEqual(q, p.minimum_order_quantity - 1e-7)
                    self.assertEqual(int(round(q)) % int(p.order_multiple), 0)


class EngineIntegrationAndAntiLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snap, cls.history = load_frozen(ROOT)
        cls.case = Scenario.from_snapshot(cls.snap)

    def test_period200_engine_legality_and_zero_future_leakage(self) -> None:
        """Lagrangian policy at Period 200 passes Phase 2 Engine audit and has zero future leakage."""
        eng = Engine(self.case, mode=LOST)
        eng.begin_period(200)
        ctx_base = build_context(self.history, eng)

        # Perturb all sales & selling prices for Period >= 200
        altered = copy(self.history)
        altered._data = self.history._data.copy()
        mask = altered._data.period_id >= 200
        self.assertTrue(mask.any())
        altered._data.loc[mask, "observed_sales"] = 999999
        altered._data.loc[mask, "selling_price"] = 999.99
        ctx_alt = build_context(altered, eng)
        self.assertEqual(ctx_base.exogenous_hash(), ctx_alt.exogenous_hash())

        fast_lag = LagrangianConfig(max_iterations=20, recovery_interval=5)
        opt_cfg = OptimizationConfig(policy_id="B5", horizon=8, gamma=1.0, deviation_scale=1.0)
        pol_base = make_lagrangian_policy(opt_cfg, fast_lag)
        pol_alt = make_lagrangian_policy(opt_cfg, fast_lag)

        plan_base = pol_base(ctx_base)
        plan_alt = pol_alt(ctx_alt)
        self.assertEqual(plan_base, plan_alt)
        self.assertAlmostEqual(
            pol_base.history[0].solution.diagnostics.best_dual_lb,
            pol_alt.history[0].solution.diagnostics.best_dual_lb,
            places=10,
        )

        # Verify direct Engine submission & settlement at Period 200 passes 24-item audit
        eng2 = Engine(self.case, mode=LOST)
        one = self.history.get_sales_history(201, 1)
        d200 = dict(zip(one.sku_id, one.observed_sales, strict=True))
        res = run_period(eng2, 200, self.history, make_lagrangian_policy(opt_cfg, fast_lag), lambda _: d200)
        self.assertEqual(res.audit.balance_error, 0)
        self.assertEqual(res.audit.budget_violation, 0)
        self.assertEqual(res.audit.capacity_violation, 0)
        self.assertLessEqual(res.audit.accounting_error, MONEY_EPS)

    def test_phase6_artifact_csvs_integrity(self) -> None:
        """Verify Phase 6 delivered CSVs satisfy zero weak-duality and Engine audit violations."""
        sep_p = ROOT / "phase6/separability_verification.csv"
        dual_p = ROOT / "phase6/duality_and_convergence.csv"
        roll_p = ROOT / "phase6/rolling_8w_comparison.csv"
        if not (sep_p.is_file() and dual_p.is_file() and roll_p.is_file()):
            self.skipTest("Phase 6 study CSVs not yet generated")

        sep = pd.read_csv(sep_p, float_precision="round_trip")
        self.assertTrue(sep.status.eq("PASS").all())
        self.assertLessEqual(float(sep.abs_diff.max()), 1e-8)

        dual = pd.read_csv(dual_p, float_precision="round_trip")
        self.assertTrue(dual.status.eq("PASS").all())
        self.assertTrue(dual.weak_duality_ok.all())
        self.assertTrue(dual.primal_feasible.all())
        self.assertLessEqual(float(dual.max_dual_over_zstar.max()), 1e-6)

        roll = pd.read_csv(roll_p, float_precision="round_trip")
        self.assertTrue(roll.status.eq("PASS").all())
        self.assertEqual(float(roll.max_balance_error.max()), 0.0)
        self.assertEqual(float(roll.max_budget_violation.max()), 0.0)
        self.assertEqual(float(roll.max_capacity_violation.max()), 0.0)
        self.assertLessEqual(float(roll.max_accounting_error.max()), MONEY_EPS)


if __name__ == "__main__":
    unittest.main()
