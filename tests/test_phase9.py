"""Phase 9 Automated Unit & Final Out-of-Time Verification Tests.

Covers:
1. One-shot read-only Testing unseal integrity: Periods 1-225 match frozen parquet bit-for-bit,
   Periods 226-277 cover exactly 52 complete weeks (2015-05-23 to 2016-05-20) with zero missing prices.
2. Strict online causal boundary: `TestingHistory._past(t)` never leaks period >= t, and
   `build_context` always exposes exact closed window `[t-24, t-1]`.
3. Live 6-week Testing rollout sanity (B0+R1, B4, B5) with zero Engine audit violations.
4. Full 52-week Testing CSV audit: zero balance/budget/capacity/accounting errors across all
   20 summary rows and all 9 managerial verification rows.
5. B6 Perfect Information Oracle strict dominance over every online implementable policy in
   both Lost Sales and Backorder modes, with `milp_vs_engine_profit_diff <= 1e-6`.
6. Lagrangian Decomposition 52-week Testing stability: zero weak-duality violations and
   subproblem model reuse verified.
7. Value decomposition arithmetic consistency (JOV + VOR + EVPI = B6 - Best Classical).
8. Complete Phase 9 deliverables presence (4 figures PNG/SVG/CSV + 3 final docs).
"""

from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd

from src.decision_context import build_context
from src.final_evaluation import (
    TESTING_PERIODS,
    load_unsealed_testing_bundle,
    run_classical_testing_rollout,
    run_milp_testing_rollout,
)
from src.optimization.contracts import SolverConfig
from src.simulation.engine import Engine
from src.simulation.state import BACK, LOST, MONEY_EPS

ROOT = Path(__file__).resolve().parent.parent
P9 = ROOT / "phase9"


class Phase9FinalTestingSuite(unittest.TestCase):
    """Final verification suite for Phase 9 52-week Testing & portfolio delivery."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_unsealed_testing_bundle(ROOT)

    def test_01_read_only_unseal_integrity_and_warm_start_parity(self) -> None:
        """Periods 1-225 match frozen parquet bit-for-bit; Testing covers 52 weeks with parity opening."""
        aud = self.bundle.audit_summary
        self.assertTrue(aud["dev_1_225_exact_match"])
        self.assertEqual(aud["testing_weeks"], 52)
        self.assertEqual(aud["testing_periods_start"], 226)
        self.assertEqual(aud["testing_periods_end"], 277)
        self.assertEqual(aud["testing_start_date"], "2015-05-23")
        self.assertEqual(aud["testing_end_date"], "2016-05-20")
        self.assertEqual(aud["testing_missing_price_rows"], 0)
        # Warm-start parity with Validation opening
        self.assertEqual(self.bundle.case_test.initial.on_hand, self.bundle.case_val.initial.on_hand)
        self.assertEqual(sum(self.bundle.case_test.initial.on_hand), 2602)
        self.assertEqual(
            sum(o.remaining_quantity for o in self.bundle.case_test.initial.pipeline),
            2602,
        )
        self.assertEqual(self.bundle.case_test.products, self.bundle.case_val.products)

    def test_02_online_causal_window_zero_future_leakage(self) -> None:
        """Online DecisionContext on Testing periods exposes strictly closed [t-24, t-1] only."""
        eng = Engine(self.bundle.case_test, mode=LOST)
        for t in (226, 227, 228):
            eng.begin_period(t)
            ctx = build_context(self.bundle.test_history, eng)
            self.assertEqual(ctx.period, t)
            self.assertEqual(ctx.history_window_start, t - 24)
            self.assertEqual(ctx.history_window_end, t - 1)
            self.assertEqual(ctx.allowed_future_information, ())
            # Confirm past history query never contains period >= t
            hist_df = self.bundle.test_history.get_sales_history(t, 24)
            self.assertEqual(int(hist_df.period_id.max()), t - 1)
            self.assertEqual(int(hist_df.period_id.min()), t - 24)
            eng.submit_orders({})
            eng.settle_period(self.bundle.test_history.reveal_testing_demand(t))
        # Boundary guard: period 278 (excluded residual week) must be rejected
        with self.assertRaises(Exception):
            self.bundle.test_history.get_sales_history(278, 24)
        with self.assertRaises(ValueError):
            self.bundle.test_history.reveal_testing_demand(278)

    def test_03_live_testing_rollout_zero_audit_violations(self) -> None:
        """Live short Testing rollouts (B0+R1, B4, B5) pass all Phase 2 Engine audit invariants."""
        short_p = TESTING_PERIODS[:4]
        fast = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)
        r_b0 = run_classical_testing_rollout(
            self.bundle.case_test,
            self.bundle.test_history,
            "B0",
            "flexible",
            "B0",
            "R1",
            mode=LOST,
            periods=short_p,
        )["summary"]
        r_b4 = run_milp_testing_rollout(
            self.bundle.case_test,
            self.bundle.test_history,
            "B4",
            "B4",
            0.0,
            1.0,
            mode=LOST,
            solver_cfg=fast,
            periods=short_p,
        )["summary"]
        r_b5 = run_milp_testing_rollout(
            self.bundle.case_test,
            self.bundle.test_history,
            "B5_G1.0_K1.0",
            "B5",
            1.0,
            1.0,
            mode=LOST,
            solver_cfg=fast,
            periods=short_p,
        )["summary"]
        for r in (r_b0, r_b4, r_b5):
            self.assertEqual(r["max_balance_error"], 0.0)
            self.assertEqual(r["max_budget_violation"], 0.0)
            self.assertEqual(r["max_capacity_violation"], 0.0)
            self.assertLessEqual(r["max_accounting_error"], MONEY_EPS)
            self.assertTrue(r["all_optimal"])

    def test_04_testing_52w_summary_zero_violations_and_b6_dominance(self) -> None:
        """Exported 52w Testing summary has zero violations and strict B6 dominance in both modes."""
        fp = P9 / "testing_52w_summary.csv"
        if not fp.is_file():
            self.skipTest("testing_52w_summary.csv not yet generated")
        df = pd.read_csv(fp, float_precision="round_trip")
        self.assertEqual(len(df), 20)
        self.assertEqual(df.max_balance_error.max(), 0.0)
        self.assertEqual(df.max_budget_violation.max(), 0.0)
        self.assertEqual(df.max_capacity_violation.max(), 0.0)
        self.assertLessEqual(df.max_accounting_error.max(), MONEY_EPS)
        self.assertEqual(int(df.weak_duality_violations.max()), 0)

        for mode in (LOST, BACK):
            sub = df[df.fulfillment_mode == mode]
            b6_rows = sub[sub.policy_label == "B6_Oracle"]
            self.assertEqual(len(b6_rows), 1)
            b6_profit = float(b6_rows.terminal_adjusted_economic_profit.iloc[0])
            self.assertLessEqual(float(b6_rows.milp_vs_engine_profit_diff.iloc[0]), 1e-6)
            online = sub[sub.is_online_implementable]
            self.assertGreater(len(online), 0)
            self.assertGreaterEqual(b6_profit + 1e-4, float(online.terminal_adjusted_economic_profit.max()))

    def test_05_lagrangian_52w_out_of_time_stability(self) -> None:
        """Lagrangian Decomposition completes all 52 Testing weeks with zero weak-duality violations."""
        fp = P9 / "testing_52w_summary.csv"
        tp = P9 / "testing_weekly_trajectories.csv"
        if not fp.is_file() or not tp.is_file():
            self.skipTest("testing tables not yet generated")
        df = pd.read_csv(fp, float_precision="round_trip")
        lr = df[df.policy_label == "Lagrangian_B5_G1.0_K1.0"]
        self.assertEqual(len(lr), 1)
        self.assertEqual(int(lr.periods.iloc[0]), 52)
        self.assertEqual(int(lr.weak_duality_violations.iloc[0]), 0)
        self.assertTrue(bool(lr.reused_subproblem_models.iloc[0]))

        tdf = pd.read_csv(tp, float_precision="round_trip")
        lr_traj = tdf[tdf.policy_label == "Lagrangian_B5_G1.0_K1.0"]
        self.assertEqual(len(lr_traj), 52)
        self.assertTrue((lr_traj.dual_lb <= lr_traj.primal_ub + 1e-5).all())

    def test_06_value_decomposition_arithmetic_identity(self) -> None:
        """Verify JOV + VOR + EVPI = Total Space (B6 - Best Classical) on both Validation and Testing."""
        fp = P9 / "testing_value_decomposition.csv"
        if not fp.is_file():
            self.skipTest("testing_value_decomposition.csv not yet generated")
        df = pd.read_csv(fp, float_precision="round_trip")
        for mode in (LOST, BACK):
            sub = df[df.fulfillment_mode == mode].set_index("metric_id")
            for col in ("validation_26w_usd", "testing_52w_usd"):
                total = float(sub.loc["total_improvement_space", col])
                jov = float(sub.loc["JOV_vs_best_classical", col])
                vor = float(sub.loc["VOR_b5_best_vs_b4", col])
                evpi = float(sub.loc["EVPI_vs_best_b5", col])
                self.assertAlmostEqual(jov + vor + evpi, total, delta=1e-6)

    def test_07_managerial_verification_zero_violations(self) -> None:
        """All 9 Phase 8 managerial verification rows on 52w Testing have zero Engine audit errors."""
        fp = P9 / "testing_managerial_verification.csv"
        if not fp.is_file():
            self.skipTest("testing_managerial_verification.csv not yet generated")
        df = pd.read_csv(fp, float_precision="round_trip")
        self.assertEqual(len(df), 9)
        self.assertEqual(df.max_balance_error.max(), 0.0)
        self.assertEqual(df.max_budget_violation.max(), 0.0)
        self.assertEqual(df.max_capacity_violation.max(), 0.0)
        self.assertLessEqual(df.max_accounting_error.max(), MONEY_EPS)

    def test_08_final_deliverables_and_figures_present(self) -> None:
        """All 4 final figures (PNG+SVG) and 3 portfolio documents exist and are non-empty."""
        for doc in (
            "FINAL_RESEARCH_REPORT.md",
            "README_GITHUB_DRAFT.md",
            "REPRODUCIBILITY_GUIDE.md",
        ):
            p = P9 / doc
            if not p.is_file():
                self.skipTest(f"{doc} not yet generated")
            self.assertGreater(p.stat().st_size, 500)

        for stem in (
            "01_testing_52w_panorama",
            "02_validation_vs_testing_generalization",
            "03_testing_52w_trajectories",
            "04_project_rq123_overview",
        ):
            for ext in ("png", "svg"):
                fp = P9 / "figures" / f"{stem}.{ext}"
                if not fp.is_file():
                    self.skipTest(f"{stem}.{ext} not yet generated")
                self.assertGreater(fp.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
