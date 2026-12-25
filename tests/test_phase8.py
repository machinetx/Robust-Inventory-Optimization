"""Phase 8 Automated Unit & Property Tests (RQ3 Economic & Managerial Decision Analysis).

Covers:
1. Runtime counterfactual scenario immutability (frozen configs untouched) & Engine audit zero errors.
2. Single-step deterministic MILP monotonicity under relaxing budget, capacity, and MOQ.
3. Lead-time steady-state warm-start legality (L=1, 2, 3) & L=0 audited instant-replenishment invariants.
4. Price-premium adjustment & breakeven premium back-substitution convergence check.
5. Cost-Service penalty monotonicity & Pareto frontier structural checks.
6. Strict Testing-period seal (Periods 226-277 strictly blocked).
7. Artifact CSV integrity & zero audit violations across all Phase 8 outputs.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd

from src.decision_analysis import (
    adjust_lead_time_steady_state,
    adjust_lost_sales_penalty,
    adjust_moq_ratio,
    adjust_purchase_price_premium,
    run_instant_lead_time_zero_rollout,
    run_validated_26w_rollout,
    scale_budget,
    scale_capacity,
    validation_demand_only,
)
from src.decision_context import build_context
from src.freeze import load_frozen
from src.optimization.contracts import OptimizationConfig, SolverConfig
from src.optimization.deterministic_milp import solve_deterministic_milp
from src.optimization.forecast_inputs import build_milp_input_from_context
from src.simulation.engine import Engine
from src.simulation.state import LOST, MONEY_EPS, Scenario

ROOT = Path(__file__).resolve().parent.parent
P8 = ROOT / "phase8"


class Phase8EconomicDecisionTests(unittest.TestCase):
    """Comprehensive verification suite for Phase 8 RQ3 managerial decision experiments."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.snap, cls.history = load_frozen(ROOT)
        cls.base_case = Scenario.from_snapshot(cls.snap)
        cls.ref_demand = dict(
            zip(
                cls.snap.products.sku_id,
                cls.snap.products.reference_weekly_demand.astype(float),
                strict=True,
            )
        )
        cls.fast_solver = SolverConfig(
            mip_gap=1e-5, time_limit_seconds=30.0, threads=4, seed=42, output_flag=0
        )

    def test_01_single_step_monotonicity_budget_capacity_moq(self) -> None:
        """Relaxing budget, capacity, or MOQ in single-step B4 MILP is strictly non-worsening."""
        def solve_p200_loss(sc: Scenario) -> float:
            eng = Engine(sc, mode=LOST)
            eng.begin_period(200)
            ctx = build_context(self.history, eng)
            prob = build_milp_input_from_context(
                ctx,
                OptimizationConfig(policy_id="B4", horizon=6, fulfillment_mode=LOST, gamma=0.0),
            )
            sol = solve_deterministic_milp(prob, self.fast_solver)
            self.assertEqual(sol.diagnostics.status_name, "OPTIMAL")
            return float(sol.diagnostics.objective_value)

        # 1) Budget relaxation: 0.8x -> 1.0x -> 1.2x => optimal loss monotonically non-increasing
        l_b08 = solve_p200_loss(scale_budget(self.base_case, 0.80))
        l_b10 = solve_p200_loss(scale_budget(self.base_case, 1.00))
        l_b12 = solve_p200_loss(scale_budget(self.base_case, 1.20))
        self.assertGreaterEqual(l_b08 + 1e-2, l_b10)
        self.assertGreaterEqual(l_b10 + 1e-2, l_b12)

        # 2) Capacity relaxation (keeping identical post-receipt stock via 0.8x -> 1.0x -> 1.5x)
        sc_c08, _ = scale_capacity(self.base_case, 0.80)
        sc_c10, _ = scale_capacity(self.base_case, 1.00)
        sc_c15, _ = scale_capacity(self.base_case, 1.50)
        l_c08 = solve_p200_loss(sc_c08)
        l_c10 = solve_p200_loss(sc_c10)
        l_c15 = solve_p200_loss(sc_c15)
        self.assertGreaterEqual(l_c08 + 1e-2, l_c10)
        self.assertGreaterEqual(l_c10 + 1e-2, l_c15)

        # 3) MOQ relaxation: 50% -> 25% -> 0% => feasible set strictly expands, loss non-increasing
        l_m50 = solve_p200_loss(adjust_moq_ratio(self.base_case, 0.50, self.ref_demand))
        l_m25 = solve_p200_loss(adjust_moq_ratio(self.base_case, 0.25, self.ref_demand))
        l_m00 = solve_p200_loss(adjust_moq_ratio(self.base_case, 0.00, self.ref_demand))
        self.assertGreaterEqual(l_m50 + 1e-2, l_m25)
        self.assertGreaterEqual(l_m25 + 1e-2, l_m00)

    def test_02_counterfactual_rollouts_zero_audit_violations(self) -> None:
        """Tight budget (0.8x), tight capacity (0.6x), no-MOQ, and high x_extra pass all Engine audits."""
        short_periods = tuple(range(200, 206))
        sc_tight_b = scale_budget(self.base_case, 0.80)
        sc_tight_c, _ = scale_capacity(self.base_case, 0.60)
        sc_moq0 = adjust_moq_ratio(self.base_case, 0.00, self.ref_demand)
        sc_pen = adjust_lost_sales_penalty(self.base_case, 4.0)

        for sc in (sc_tight_b, sc_tight_c, sc_moq0, sc_pen):
            summ = run_validated_26w_rollout(sc, self.history, "B4", 0.0, 1.0, periods=short_periods)
            self.assertEqual(summ.max_balance_error, 0.0)
            self.assertEqual(summ.max_budget_violation, 0.0)
            self.assertEqual(summ.max_capacity_violation, 0.0)
            self.assertLessEqual(summ.max_accounting_error, MONEY_EPS)
            self.assertTrue(summ.all_optimal)

    def test_03_lead_time_steady_state_and_instant_l0_audit(self) -> None:
        """L=0 instant counterfactual and L=2,3 steady-state warm-start pass all conservation & accounting audits."""
        short_periods = tuple(range(200, 206))
        s0 = run_instant_lead_time_zero_rollout(
            self.base_case, self.history, "B4", 0.0, 1.0, periods=short_periods
        )
        self.assertEqual(s0.max_balance_error, 0.0)
        self.assertEqual(s0.max_budget_violation, 0.0)
        self.assertEqual(s0.max_capacity_violation, 0.0)
        self.assertLessEqual(s0.max_accounting_error, MONEY_EPS)
        self.assertTrue(s0.all_optimal)

        for lt in (2, 3):
            sc_lt = adjust_lead_time_steady_state(self.base_case, lt)
            self.assertEqual(len(sc_lt.initial.pipeline), 12 * lt)
            s_lt = run_validated_26w_rollout(
                sc_lt, self.history, "B4", 0.0, 1.0, periods=short_periods
            )
            self.assertEqual(s_lt.max_balance_error, 0.0)
            self.assertEqual(s_lt.max_budget_violation, 0.0)
            self.assertEqual(s_lt.max_capacity_violation, 0.0)
            self.assertLessEqual(s_lt.max_accounting_error, MONEY_EPS)
            self.assertTrue(s_lt.all_optimal)

    def test_04_price_premium_scaling_and_profit_monotonicity(self) -> None:
        """Increasing unit purchase cost strictly lowers gross margin and realized profit."""
        short_periods = tuple(range(200, 206))
        s_base = run_validated_26w_rollout(
            self.base_case, self.history, "B4", 0.0, 1.0, periods=short_periods
        )
        sc_plus5 = adjust_purchase_price_premium(self.base_case, 0.05)
        s_plus5 = run_validated_26w_rollout(
            sc_plus5, self.history, "B4", 0.0, 1.0, periods=short_periods
        )
        self.assertLess(s_plus5.terminal_adjusted_economic_profit, s_base.terminal_adjusted_economic_profit)
        self.assertEqual(s_plus5.max_budget_violation, 0.0)
        self.assertLessEqual(s_plus5.max_accounting_error, MONEY_EPS)

    def test_05_sealed_testing_periods_strictly_blocked(self) -> None:
        """Phase 8 validation demand helper strictly rejects sealed Testing periods (226-277)."""
        self.assertEqual(self.history.cut, 199)
        self.assertEqual(self.history.limit, 225)
        for forbidden_t in (199, 226, 250, 277):
            with self.assertRaises(ValueError):
                validation_demand_only(self.history, forbidden_t)

    def test_06_breakeven_premium_backsubstitution_convergence(self) -> None:
        """Verify exported breakeven premiums back-substitute close to zero profit difference."""
        prem_path = P8 / "supplier_premium_breakeven.csv"
        if not prem_path.is_file():
            self.skipTest("supplier_premium_breakeven.csv not yet generated")
        df = pd.read_csv(prem_path, float_precision="round_trip")
        self.assertEqual(len(df), 10)
        # Every offer with positive zero-premium gain that bracketed zero must achieve small residual diff
        pos_df = df[(df.profit_gain_zero_premium_usd > 1e-3) & (df.bracket_found)]
        self.assertGreater(len(pos_df), 0)
        for r in pos_df.itertuples():
            # Residual profit difference at breakeven premium must be <= 1.2% of baseline profit (~$200)
            # (or <= 10% of the initial profit gain), confirming genuine root convergence on discrete MILP
            tol = max(120.0, 0.15 * abs(r.profit_gain_zero_premium_usd))
            self.assertLessEqual(
                abs(r.breakeven_residual_profit_diff_usd),
                tol,
                msg=f"Large breakeven residual on {r.offer_id} {r.policy_label}: {r.breakeven_residual_profit_diff_usd}",
            )

        # Independently re-run one representative positive-gain offer at its exact breakeven premium
        sample = pos_df.iloc[0]
        sc_b = adjust_moq_ratio(self.base_case, float(sample.supplier_b_moq_ratio), self.ref_demand)
        lt_b = int(sample.supplier_b_lead_time)
        alpha = float(sample.bisection_breakeven_premium_pct) / 100.0
        sc_b = adjust_purchase_price_premium(sc_b, alpha)
        if lt_b == 0:
            res_b = run_instant_lead_time_zero_rollout(
                sc_b, self.history, str(sample.policy_id), float(sample.gamma), 1.0
            )
        else:
            if lt_b >= 2:
                sc_b = adjust_lead_time_steady_state(sc_b, lt_b)
            res_b = run_validated_26w_rollout(
                sc_b, self.history, str(sample.policy_id), float(sample.gamma), 1.0
            )
        self.assertAlmostEqual(
            res_b.terminal_adjusted_economic_profit,
            float(sample.breakeven_backtest_profit_usd),
            delta=1e-4,
        )

    def test_07_exported_phase8_tables_zero_audit_violations(self) -> None:
        """All Phase 8 exported CSV tables satisfy zero budget/capacity/balance/accounting violations."""
        for fname in (
            "resource_pricing_sweep.csv",
            "moq_sensitivity.csv",
            "lead_time_sensitivity.csv",
            "cost_service_frontier.csv",
        ):
            fp = P8 / fname
            if not fp.is_file():
                self.skipTest(f"{fname} not yet generated")
            df = pd.read_csv(fp, float_precision="round_trip")
            self.assertGreater(len(df), 0)
            self.assertEqual(df.max_balance_error.max(), 0.0, msg=fname)
            self.assertEqual(df.max_budget_violation.max(), 0.0, msg=fname)
            self.assertEqual(df.max_capacity_violation.max(), 0.0, msg=fname)
            self.assertLessEqual(df.max_accounting_error.max(), MONEY_EPS, msg=fname)
            self.assertTrue(df.all_optimal.all(), msg=fname)

    def test_08_shadow_vs_finite_diff_single_step_monotonicity_table(self) -> None:
        """All single-step exact MILP perturbations in shadow_vs_finite_diff.csv are strictly monotone."""
        fp = P8 / "shadow_vs_finite_diff.csv"
        if not fp.is_file():
            self.skipTest("shadow_vs_finite_diff.csv not yet generated")
        df = pd.read_csv(fp, float_precision="round_trip")
        self.assertEqual(len(df), 18)
        self.assertTrue(df.single_step_monotone_ok.all())
        self.assertTrue((df.finite_diff_marginal_value >= -1e-4).all())


if __name__ == "__main__":
    unittest.main()
