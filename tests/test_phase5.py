"""Phase 5 Unit, Mathematical, Feasibility, and Anti-Leakage Tests.

Covers Task 5 requirements:
1. B6 Perfect Information Oracle strictly uses `OracleContext`, refuses sealed Testing (>=226),
   is strictly isolated from online `DecisionContext`, executes cleanly through Phase 2 Engine
   with zero audit error, and dominates all same-constraint single-trajectory online policies.
2. Conservatism Gap inequality sum_{i,t} max_z f_{i,t}(z) >= max_z sum_{i,t} f_{i,t}(z) >= sum_{i,t} f_{i,t}(0)
   holds with zero violations across synthetic (Lost Sales & Backorder, per-SKU & cross-SKU) and
   M5 Period 200 instances, with exact zero gap at Gamma = 0.
3. 26-week Validation rolling execution (Periods 200-225) has zero budget violation, zero capacity
   violation, zero inventory balance error, zero accounting error beyond MONEY_EPS, and zero future
   leakage for online B0-B5 policies.
"""

from __future__ import annotations

from copy import copy
import inspect
from pathlib import Path
import unittest

import pandas as pd

from src.decision_context import build_context
from src.evaluation import run_period
from src.freeze import load_frozen
from src.optimization import (
    MILPProblemInput,
    OptimizationConfig,
    SolverConfig,
    make_milp_policy,
    solve_deterministic_milp,
    solve_robust_milp,
)
from src.robust_analysis import (
    build_oracle_context,
    evaluate_conservatism_gap_cross_sku,
    evaluate_conservatism_gap_per_sku,
    load_validation_period_rows,
    perfect_information,
    solve_b6_perfect_information,
)
from src.simulation.engine import Engine
from src.simulation.offline_contracts import OracleContext
from src.simulation.state import (
    BACK,
    LOST,
    MONEY_EPS,
    Product,
    Resource,
    Scenario,
    State,
)

ROOT = Path(__file__).resolve().parent.parent


def _synthetic_scenario_and_oracle(mode: str = LOST) -> tuple[Scenario, OracleContext]:
    """Build a small 2-SKU, 4-period synthetic scenario & OracleContext for fast exact tests."""
    p_a = Product("SKU_A", 3.0, 4.5, 0.02, 0.25, 0.0, 12.0, 4, 1, 1, 1.0, False)
    p_b = Product("SKU_B", 5.0, 7.0, 0.03, 0.25, 0.0, 16.0, 3, 1, 1, 1.0, False)
    resources = tuple(Resource(10 + tau, 110.0, 120.0) for tau in range(4))
    init = State(10, (12, 8), (0, 0), ())
    case = Scenario("SYN", (p_a, p_b), resources, init)
    oracle = OracleContext(
        scenario_hash="syn_sc",
        objective_hash=f"syn_{mode}",
        initial_state_hash="syn_init",
        terminal_rule_hash="syn_term",
        sku_ids=("SKU_A", "SKU_B"),
        periods=(10, 11, 12, 13),
        realized_demand_by_period=((10, 6), (18, 11), (12, 9), (15, 7)),
        revealed_prices_by_period=((4.5, 7.0),) * 4,
    )
    return case, oracle


class B6OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snap, cls.history = load_frozen(ROOT)
        cls.case = Scenario.from_snapshot(cls.snap)

    def test_b6_strict_oracle_isolation(self) -> None:
        """B6 module must strictly use OracleContext and never import DecisionContext."""
        src_text = inspect.getsource(perfect_information)
        self.assertIn("OracleContext", src_text)
        self.assertNotIn("from src.decision_context", src_text)
        self.assertNotIn("build_context(", src_text)

    def test_b6_blocks_sealed_testing_periods(self) -> None:
        """Attempting to read or build OracleContext on Period >= 226 must raise ValueError."""
        with self.assertRaises(ValueError):
            load_validation_period_rows(self.history, 226)
        with self.assertRaises(ValueError):
            load_validation_period_rows(self.history, 277)
        with self.assertRaises(ValueError):
            build_oracle_context(self.case, self.history, tuple(range(200, 227)))

    def test_b6_synthetic_exact_upper_bound_both_modes(self) -> None:
        """B6 must be strictly feasible in Engine, zero MILP-vs-Engine diff, and >= online plans."""
        cfg = SolverConfig(mip_gap=0.0, time_limit_seconds=20.0, threads=2, seed=42)
        for mode in (LOST, BACK):
            case, oracle = _synthetic_scenario_and_oracle(mode)
            b6 = solve_b6_perfect_information(
                case, oracle, fulfillment_mode=mode, solver_cfg=cfg
            )
            self.assertTrue(b6.is_offline_hindsight_upper_bound)
            self.assertEqual(b6.milp_solution.diagnostics.status_name, "OPTIMAL")
            self.assertEqual(b6.max_balance_error, 0.0)
            self.assertEqual(b6.max_budget_violation, 0.0)
            self.assertEqual(b6.max_capacity_violation, 0.0)
            self.assertLessEqual(b6.max_accounting_error, MONEY_EPS)
            self.assertLessEqual(b6.milp_vs_engine_profit_diff, 1e-8)

            b6_profit = float(b6.engine_kpis["terminal_adjusted_economic_profit"])

            # Compare against several feasible single-trajectory heuristic plans on exact same constraints
            candidate_plans = [
                ({}, {}, {}, {}),
                ({"SKU_A": 12, "SKU_B": 8}, {"SKU_A": 12, "SKU_B": 8}, {"SKU_A": 12, "SKU_B": 8}, {}),
                ({"SKU_A": 20, "SKU_B": 10}, {}, {"SKU_A": 15, "SKU_B": 9}, {}),
            ]
            for plan_seq in candidate_plans:
                eng = Engine(case, mode=mode)
                for tau, t in enumerate(oracle.periods):
                    eng.begin_period(t)
                    eng.submit_orders(plan_seq[tau])
                    dem = dict(zip(oracle.sku_ids, oracle.realized_demand_by_period[tau], strict=True))
                    eng.settle_period(dem)
                kpi = eng.finalize()
                self.assertGreaterEqual(
                    b6_profit + 1e-7,
                    float(kpi["terminal_adjusted_economic_profit"]),
                    f"B6 failed to dominate candidate plan in {mode}",
                )

    def test_b6_26w_summary_dominates_all_online_policies(self) -> None:
        """On frozen 26-week Validation artifacts, B6 must dominate all online B0-B5 policies."""
        summary_path = ROOT / "phase5/validation_26w_summary.csv"
        if not summary_path.is_file():
            self.skipTest("phase5/validation_26w_summary.csv not yet generated")
        df = pd.read_csv(summary_path, float_precision="round_trip")
        for mode in (LOST, BACK):
            sub = df[df.fulfillment_mode == mode]
            b6_rows = sub[sub.policy_id == "B6"]
            online_rows = sub[sub.is_online_implementable]
            self.assertEqual(len(b6_rows), 1)
            self.assertFalse(bool(b6_rows.iloc[0].is_online_implementable))
            b6_profit = float(b6_rows.iloc[0].terminal_adjusted_economic_profit)
            max_online = float(online_rows.terminal_adjusted_economic_profit.max())
            self.assertGreaterEqual(b6_profit, max_online)
            self.assertTrue((online_rows.efficiency_vs_b6_pct <= 100.0 + 1e-9).all())


class ConservatismGapTests(unittest.TestCase):
    def _small_problem(self, mode: str) -> MILPProblemInput:
        p_a = Product("SKU_A", 3.0, 4.0, 0.015, 0.25, 0.0, 12.0, 4, 1, 1, 1.0, False)
        p_b = Product("SKU_B", 5.0, 6.8, 0.025, 0.25, 0.0, 18.0, 3, 1, 1, 1.0, False)
        return MILPProblemInput(
            sku_ids=("SKU_A", "SKU_B"),
            products=(p_a, p_b),
            horizon=4,
            nominal_demand=((14.0, 16.0, 15.0, 14.0), (8.0, 10.0, 9.0, 8.0)),
            deviation_half_width=((4.0, 7.0, 5.0, 6.0), (3.0, 6.0, 4.0, 5.0)),
            initial_on_hand=(16.0, 10.0),
            initial_backorders=(0.0, 0.0),
            scheduled_pipeline_arrivals=((0.0,) * 4, (0.0,) * 4),
            existing_pipeline_beyond_horizon=(0.0, 0.0),
            purchasing_budget=(115.0,) * 4,
            warehouse_capacity=(120.0,) * 4,
            fulfillment_mode=mode,
        )

    def test_conservatism_inequality_zero_violations_small_scale(self) -> None:
        """sum max f_{i,t}(z) >= max sum f_{i,t}(z) >= sum f_{i,t}(0) holds for all modes & Gammas."""
        exact = SolverConfig(mip_gap=0.0, time_limit_seconds=20.0, threads=2, seed=42)
        for mode in (LOST, BACK):
            prob = self._small_problem(mode)
            for gamma in (0.0, 0.5, 1.0, 2.0, 4.0):
                sol = (
                    solve_deterministic_milp(prob, exact)
                    if gamma == 0.0
                    else solve_robust_milp(prob, gamma, exact)
                )
                ev_sku = evaluate_conservatism_gap_per_sku(prob, sol, gamma, symmetric=True, solver_cfg=exact)
                self.assertTrue(ev_sku.inequality_holds)
                self.assertGreaterEqual(ev_sku.independent_worst_total_cost + 1e-6, ev_sku.joint_worst_total_cost)
                self.assertGreaterEqual(ev_sku.joint_worst_total_cost + 1e-6, ev_sku.nominal_total_cost)
                self.assertGreaterEqual(ev_sku.conservatism_gap, -1e-7)
                if gamma == 0.0:
                    self.assertAlmostEqual(ev_sku.conservatism_gap, 0.0, places=6)
                    self.assertAlmostEqual(ev_sku.joint_worst_total_cost, ev_sku.nominal_total_cost, places=6)

                ev_cross = evaluate_conservatism_gap_cross_sku(prob, sol, gamma, symmetric=True, solver_cfg=exact)
                self.assertTrue(ev_cross.inequality_holds)
                self.assertGreaterEqual(ev_cross.independent_worst_total_cost + 1e-6, ev_cross.joint_worst_total_cost)
                self.assertGreaterEqual(ev_cross.joint_worst_total_cost + 1e-6, ev_cross.nominal_total_cost)
                if gamma == 0.0:
                    self.assertAlmostEqual(ev_cross.conservatism_gap, 0.0, places=6)

    def test_conservatism_gap_csv_zero_violations(self) -> None:
        """All rows in phase5/conservatism_gap.csv must satisfy the three-way conservatism inequality."""
        gap_path = ROOT / "phase5/conservatism_gap.csv"
        if not gap_path.is_file():
            self.skipTest("phase5/conservatism_gap.csv not yet generated")
        df = pd.read_csv(gap_path, float_precision="round_trip")
        self.assertGreaterEqual(len(df), 100)
        self.assertTrue(df.inequality_holds.all())
        self.assertTrue((df.independent_worst_total_cost + 1e-6 >= df.joint_worst_total_cost).all())
        self.assertTrue((df.joint_worst_total_cost + 1e-6 >= df.nominal_total_cost).all())
        self.assertTrue((df.conservatism_gap >= -1e-7).all())


class ValidationIntegrityAndAntiLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snap, cls.history = load_frozen(ROOT)
        cls.case = Scenario.from_snapshot(cls.snap)

    def test_zero_future_leakage_at_final_validation_period_225(self) -> None:
        """Online B4 & B5 at Period 225 must be invariant to Period 225 sales & price perturbations."""
        eng = Engine(self.case, mode=LOST)
        # Advance to Period 225 with zero orders just to test Period 225 decision boundary
        for t in range(200, 225):
            one = load_validation_period_rows(self.history, t)
            dem = dict(zip(one.sku_id, one.observed_sales, strict=True))
            run_period(eng, t, self.history, lambda _ctx: {}, lambda _p, _d=dem: _d)
        eng.begin_period(225)
        ctx_base = build_context(self.history, eng)
        self.assertEqual((ctx_base.history_window_start, ctx_base.history_window_end), (201, 224))

        # Perturb Period 225 observed_sales and selling_price drastically
        altered = copy(self.history)
        altered._data = self.history._data.copy()
        mask = altered._data.period_id == 225
        self.assertTrue(mask.any())
        altered._data.loc[mask, "observed_sales"] = 999999
        altered._data.loc[mask, "selling_price"] = 999.99
        ctx_alt = build_context(altered, eng)

        self.assertEqual(ctx_base.exogenous_hash(), ctx_alt.exogenous_hash())

        solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=2, seed=42)
        for pid, g, k in (("B4", 0.0, 1.0), ("B5", 1.0, 1.0), ("B5", 1.5, 0.5)):
            cfg = OptimizationConfig(policy_id=pid, horizon=8, gamma=g, deviation_scale=k, solver=solver)
            plan_base = make_milp_policy(cfg)(ctx_base)
            plan_alt = make_milp_policy(cfg)(ctx_alt)
            self.assertEqual(plan_base, plan_alt, f"Future leakage detected at Period 225 for {pid}(G={g},k={k})")

    def test_26w_summary_audit_zero_violations(self) -> None:
        """Every 26-week Validation trajectory must pass Engine audits with zero violations."""
        summary_path = ROOT / "phase5/validation_26w_summary.csv"
        if not summary_path.is_file():
            self.skipTest("phase5/validation_26w_summary.csv not yet generated")
        df = pd.read_csv(summary_path, float_precision="round_trip")
        self.assertEqual(len(df), 52)
        self.assertTrue(df.status.eq("PASS").all())
        self.assertTrue((df.periods == 26).all())
        self.assertEqual(float(df.max_balance_error.max()), 0.0)
        self.assertEqual(float(df.max_budget_violation.max()), 0.0)
        self.assertEqual(float(df.max_capacity_violation.max()), 0.0)
        self.assertLessEqual(float(df.max_accounting_error.max()), MONEY_EPS)
        self.assertTrue(df.all_optimal.all())


if __name__ == "__main__":
    unittest.main()
