"""Unit tests for Phase 4: B4 Deterministic MILP and B5 Bertsimas-Sim Robust MILP."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from src.decision_context import build_context
from src.evaluation import run_period
from src.freeze import load_frozen
from src.optimization import (
    MILPProblemInput,
    OptimizationConfig,
    SolverConfig,
    build_milp_input_from_context,
    enumerate_budget_vertices,
    make_milp_policy,
    solve_deterministic_milp,
    solve_robust_milp,
    verify_gamma_monotonicity,
    verify_order_legality,
    verify_robust_duality_against_vertices,
    verify_ww_oracle_match,
)
from src.simulation.accounting import Terminal
from src.simulation.engine import Engine
from src.simulation.offline_contracts import SimplifiedLotSizing
from src.simulation.state import BACK, LOST, Product, Scenario

ROOT = Path(__file__).resolve().parent.parent


def _small_multi_sku_problem(mode: str = LOST, horizon: int = 4) -> MILPProblemInput:
    prods = (
        Product("SKU_A", 2.0, 3.2, holding_cost=0.05, backorder_cost=0.35, fixed_order_cost=12.0, minimum_order_quantity=5, order_multiple=1, lead_time=1, unit_volume=1.0, is_divisible=False),
        Product("SKU_B", 1.5, 2.5, holding_cost=0.04, backorder_cost=0.30, fixed_order_cost=10.0, minimum_order_quantity=4, order_multiple=2, lead_time=1, unit_volume=1.5, is_divisible=False),
    )
    nom_a = (12.0, 15.0, 10.0, 14.0, 11.0)[:horizon]
    nom_b = (8.0, 10.0, 12.0, 9.0, 10.0)[:horizon]
    dev_a = (4.0, 6.0, 3.0, 5.0, 4.0)[:horizon]
    dev_b = (3.0, 2.0, 5.0, 4.0, 3.0)[:horizon]
    return MILPProblemInput(
        sku_ids=("SKU_A", "SKU_B"),
        products=prods,
        horizon=horizon,
        nominal_demand=(nom_a, nom_b),
        deviation_half_width=(dev_a, dev_b),
        initial_on_hand=(14.0, 10.0),
        initial_backorders=(0.0, 0.0),
        scheduled_pipeline_arrivals=((0.0,) * horizon, (0.0,) * horizon),
        existing_pipeline_beyond_horizon=(0.0, 0.0),
        purchasing_budget=(65.0,) * horizon,
        warehouse_capacity=(120.0,) * horizon,
        fulfillment_mode=mode,
        terminal=Terminal(),
    )


class TestPhase4MILPAndRobustMath(unittest.TestCase):
    """Mathematical correctness tests for B4, B5, WW degeneration, strong duality, and monotonicity."""

    def test_ww_oracle_degeneration_synthetic_and_m5(self) -> None:
        # Synthetic classic + edge cases
        specs = [
            SimplifiedLotSizing((20.0, 50.0, 10.0, 50.0), 2.0, 100.0, 1.0, True),
            SimplifiedLotSizing((20.0, 50.0, 10.0, 50.0), 2.0, 100.0, 1.0, False),
            SimplifiedLotSizing((0.0, 20.0, 0.0, 0.0, 15.0, 0.0), 1.0, 40.0, 1.0, True),
            SimplifiedLotSizing((0.0, 0.0, 0.0, 0.0), 3.0, 50.0, 0.5, True),
            SimplifiedLotSizing((12.0, 0.0, 25.0, 8.0), 2.0, 0.0, 0.4, True),
            SimplifiedLotSizing((0.0, 10.0, 20.0, 30.0), 1.5, 25.0, 0.0, True),
        ]
        for spec in specs:
            res = verify_ww_oracle_match(spec)
            self.assertTrue(res["passed"], f"WW mismatch: {res}")

        # Real M5 Phase 3C benchmark sample (3 representative SKUs)
        bench = pd.read_csv(ROOT / "phase3c/m5_simplified_oracle_benchmarks.csv", float_precision="round_trip")
        for row in bench.head(3).itertuples():
            spec = SimplifiedLotSizing(
                demand=tuple(float(x) for x in json.loads(row.demand_series)),
                purchase_cost=float(row.purchase_cost_unit),
                fixed_order_cost=float(row.fixed_order_cost_unit),
                holding_cost=float(row.holding_cost_unit),
                include_purchase=True,
            )
            res = verify_ww_oracle_match(spec)
            self.assertTrue(res["passed"], f"M5 WW mismatch on {row.sku_id}: {res}")

    def test_vertex_enumeration_helper_exact_counts(self) -> None:
        self.assertEqual(enumerate_budget_vertices(4, 0.0), ((0.0, 0.0, 0.0, 0.0),))
        self.assertEqual(enumerate_budget_vertices(4, 4.0), ((1.0, 1.0, 1.0, 1.0),))
        self.assertEqual(len(enumerate_budget_vertices(4, 2.0)), 6)  # C(4, 2)
        v_frac = enumerate_budget_vertices(4, 1.5)
        self.assertEqual(len(v_frac), 12)  # C(4, 1) * 3
        for v in v_frac:
            self.assertAlmostEqual(sum(v), 1.5, places=12)

    def test_b5_gamma_zero_matches_b4_both_modes(self) -> None:
        tight = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
        for mode in (LOST, BACK):
            prob = _small_multi_sku_problem(mode=mode, horizon=4)
            sol_b4 = solve_deterministic_milp(prob, tight)
            sol_b5 = solve_robust_milp(prob, 0.0, tight)
            self.assertEqual(sol_b4.diagnostics.status_name, "OPTIMAL")
            self.assertEqual(sol_b5.diagnostics.status_name, "OPTIMAL")
            self.assertAlmostEqual(
                sol_b4.diagnostics.objective_value,
                sol_b5.diagnostics.objective_value,
                places=8,
            )

    def test_b5_strong_duality_matches_primal_vertex_enumeration(self) -> None:
        tight = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
        for mode in (LOST, BACK):
            prob = _small_multi_sku_problem(mode=mode, horizon=4)
            for gamma in (0.0, 0.75, 1.0, 1.5, 2.0, 3.0):
                res = verify_robust_duality_against_vertices(prob, gamma, tight)
                self.assertTrue(res["passed"], f"Duality mismatch mode={mode} gamma={gamma}: {res}")

    def test_b5_gamma_monotonicity_both_modes(self) -> None:
        tight = SolverConfig(mip_gap=0.0, time_limit_seconds=30.0, threads=1, seed=42)
        gammas = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
        for mode in (LOST, BACK):
            prob = _small_multi_sku_problem(mode=mode, horizon=4)
            rows = verify_gamma_monotonicity(prob, gammas, tight)
            self.assertTrue(all(r["passed"] for r in rows), f"Monotonicity failed for {mode}: {rows}")
            self.assertGreaterEqual(rows[-1]["j_b5"], rows[0]["j_b5"] - 1e-8)

    def test_moq_pack_multiple_and_budget_enforcement(self) -> None:
        prob = _small_multi_sku_problem(mode=LOST, horizon=4)
        sol = solve_deterministic_milp(prob, SolverConfig(mip_gap=0.0))
        for tau in range(prob.horizon):
            spend = sum(prob.products[i].purchase_cost * sol.order_quantities[i][tau] for i in range(2))
            self.assertLessEqual(spend, prob.purchasing_budget[tau] + 1e-7)
            for i, p in enumerate(prob.products):
                q_val = sol.order_quantities[i][tau]
                if q_val > 1e-7:
                    self.assertGreaterEqual(q_val, p.minimum_order_quantity - 1e-7)
                    self.assertAlmostEqual(q_val % p.order_multiple, 0.0, places=6)

    def test_config_validation_guards(self) -> None:
        with self.assertRaises(ValueError):
            OptimizationConfig(policy_id="B4", gamma=1.0)
        with self.assertRaises(ValueError):
            OptimizationConfig(policy_id="B5", horizon=4, gamma=5.0)
        with self.assertRaises(ValueError):
            OptimizationConfig(policy_id="B6")


class TestPhase4EngineIntegrationAndParity(unittest.TestCase):
    """Frozen real-data Engine integration, legality, and non-anticipative parity tests."""

    def test_period200_context_b4_b5_legality_and_gamma0_equiv(self) -> None:
        snap, history = load_frozen(ROOT)
        case = Scenario.from_snapshot(snap)
        eng = Engine(case, mode=LOST)
        eng.begin_period(200)
        ctx = build_context(history, eng)

        solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)
        cfg_b4 = OptimizationConfig(policy_id="B4", horizon=8, fulfillment_mode=LOST, gamma=0.0, solver=solver)

        p_b4 = build_milp_input_from_context(ctx, cfg_b4)
        sol_b4 = solve_deterministic_milp(p_b4, solver)
        sol_b5_0 = solve_robust_milp(p_b4, 0.0, solver)
        sol_b5_2 = solve_robust_milp(p_b4, 2.0, solver)

        for sol in (sol_b4, sol_b5_0, sol_b5_2):
            ok, reasons = verify_order_legality(ctx, sol.first_period_orders)
            self.assertTrue(ok, f"Illegal plan: {reasons}")
            self.assertIn(sol.diagnostics.status_name, ("OPTIMAL", "TIME_LIMIT"))
            self.assertLessEqual(sol.diagnostics.mip_gap, 0.02)

        # B5(gamma=0) objective matches B4 within MIP gap tolerance
        diff = abs(sol_b4.diagnostics.objective_value - sol_b5_0.diagnostics.objective_value)
        self.assertLessEqual(diff, 0.015 * max(1.0, abs(sol_b4.diagnostics.objective_value)) + 1e-6)
        # B5(gamma=2) robust loss >= B4 nominal loss
        self.assertGreaterEqual(
            sol_b5_2.diagnostics.objective_value,
            sol_b4.diagnostics.objective_value - 1e-3,
        )

    def test_future_perturbation_zero_leakage(self) -> None:
        snap, history = load_frozen(ROOT)
        case = Scenario.from_snapshot(snap)

        # Baseline context at period 200
        eng_base = Engine(case, mode=LOST)
        eng_base.begin_period(200)
        ctx_base = build_context(history, eng_base)

        # Perturb future sales and prices strictly for period >= 200
        perturbed_df = history._data.copy()
        mask = perturbed_df.period_id >= 200
        perturbed_df.loc[mask, "observed_sales"] = perturbed_df.loc[mask, "observed_sales"] * 5 + 999
        perturbed_df.loc[mask, "selling_price"] = perturbed_df.loc[mask, "selling_price"] * 3.0

        from copy import copy

        hist_pert = copy(history)
        hist_pert._data = perturbed_df

        eng_pert = Engine(case, mode=LOST)
        eng_pert.begin_period(200)
        ctx_pert = build_context(hist_pert, eng_pert)

        self.assertEqual(ctx_base.exogenous_hash(), ctx_pert.exogenous_hash())

        solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)
        for pid, g in (("B4", 0.0), ("B5", 2.0)):
            cfg = OptimizationConfig(policy_id=pid, horizon=8, fulfillment_mode=LOST, gamma=g, solver=solver)
            pol_base = make_milp_policy(cfg)
            pol_pert = make_milp_policy(cfg)
            plan_base = pol_base(ctx_base)
            plan_pert = pol_pert(ctx_pert)
            self.assertEqual(plan_base, plan_pert)
            self.assertEqual(
                pol_base.history[0].solution.diagnostics.objective_value,
                pol_pert.history[0].solution.diagnostics.objective_value,
            )

    def test_engine_2week_rolling_smoke_lost_sales_and_backorder(self) -> None:
        snap, history = load_frozen(ROOT)
        case = Scenario.from_snapshot(snap)
        solver = SolverConfig(mip_gap=1e-2, time_limit_seconds=20.0, threads=4, seed=42)

        def reveal(t: int) -> dict[str, int]:
            one = history.get_sales_history(t + 1, 1)
            return dict(zip(one.sku_id, one.observed_sales, strict=True))

        for mode in (LOST, BACK):
            for pid, g in (("B4", 0.0), ("B5", 1.5)):
                eng = Engine(case, mode=mode)
                cfg = OptimizationConfig(policy_id=pid, horizon=8, fulfillment_mode=mode, gamma=g, solver=solver)
                pol = make_milp_policy(cfg)
                for t in (200, 201):
                    res = run_period(eng, t, history, pol, reveal)
                    self.assertEqual(res.audit.balance_error, 0)
                    self.assertEqual(res.audit.budget_violation, 0)
                    self.assertEqual(res.audit.capacity_violation, 0)
                    self.assertLessEqual(res.audit.accounting_error, 1e-8)
                summary = eng.finalize()
                self.assertEqual(len(eng.get_ledger()), 2)
                self.assertIn("terminal_adjusted_economic_profit", summary)


if __name__ == "__main__":
    unittest.main()
