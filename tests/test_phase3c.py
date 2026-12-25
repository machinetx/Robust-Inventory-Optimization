"""Unit tests for Phase 3C: Wagner-Whitin Dynamic Programming Verification Oracle."""

from __future__ import annotations

import unittest
from math import fsum
from pathlib import Path
import numpy as np

from src.dp import (
    ORACLE_ABS_TOL,
    ORACLE_REL_TOL,
    SpeculativeCostError,
    WagnerWhitinProblem,
    check_non_speculative,
    compare_objectives,
    enumerate_integer_actions,
    enumerate_regeneration_plans,
    net_initial_inventory,
    solve_wagner_whitin,
    validate_solution,
)
from src.freeze import load_frozen
from src.simulation.offline_contracts import SimplifiedLotSizing

ROOT = Path(__file__).resolve().parent.parent


class TestPhase3CContractsAndBoundaries(unittest.TestCase):
    """Contract validation, SimplifiedLotSizing compatibility, and edge cases."""

    def test_simplified_lot_sizing_contract_both_conventions(self) -> None:
        spec_incl = SimplifiedLotSizing(
            demand=(20.0, 50.0, 10.0, 50.0),
            purchase_cost=2.0,
            fixed_order_cost=100.0,
            holding_cost=1.0,
            include_purchase=True,
        )
        spec_excl = SimplifiedLotSizing(
            demand=(20.0, 50.0, 10.0, 50.0),
            purchase_cost=2.0,
            fixed_order_cost=100.0,
            holding_cost=1.0,
            include_purchase=False,
        )
        sol_incl = solve_wagner_whitin(spec_incl)
        sol_excl = solve_wagner_whitin(spec_excl)

        self.assertEqual(sol_incl.order_plan, (80.0, 0.0, 0.0, 50.0))
        self.assertEqual(sol_excl.order_plan, (80.0, 0.0, 0.0, 50.0))
        self.assertAlmostEqual(sol_incl.total_cost, 530.0, places=12)
        self.assertAlmostEqual(sol_excl.total_cost, 270.0, places=12)
        self.assertAlmostEqual(
            sol_incl.total_cost - sol_excl.total_cost,
            2.0 * fsum(spec_incl.demand),
            places=12,
        )
        self.assertEqual(sol_incl.regeneration_points, (1, 4))
        self.assertTrue(validate_solution(spec_incl, sol_incl).passed)
        self.assertTrue(validate_solution(spec_excl, sol_excl).passed)

    def test_all_zero_demand(self) -> None:
        spec = SimplifiedLotSizing(
            demand=(0.0, 0.0, 0.0, 0.0, 0.0),
            purchase_cost=3.0,
            fixed_order_cost=50.0,
            holding_cost=0.5,
        )
        sol = solve_wagner_whitin(spec)
        self.assertEqual(sol.order_plan, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(sol.inventory_trajectory, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(sol.regeneration_points, ())
        self.assertEqual(sol.total_cost, 0.0)
        self.assertEqual(sol.fixed_order_cost, 0.0)
        self.assertTrue(validate_solution(spec, sol).passed)

    def test_intermittent_zero_demand_no_spurious_fixed_cost(self) -> None:
        spec = SimplifiedLotSizing(
            demand=(0.0, 20.0, 0.0, 0.0, 15.0, 0.0),
            purchase_cost=1.0,
            fixed_order_cost=40.0,
            holding_cost=1.0,
        )
        sol = solve_wagner_whitin(spec)
        self.assertEqual(sol.order_plan, (0.0, 20.0, 0.0, 0.0, 15.0, 0.0))
        self.assertEqual(sol.regeneration_points, (2, 5))
        self.assertAlmostEqual(sol.total_cost, 115.0, places=12)
        rep = validate_solution(spec, sol)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.zero_demand_order_count, 0)

    def test_single_period_horizon(self) -> None:
        spec = SimplifiedLotSizing(
            demand=(37.0,),
            purchase_cost=1.25,
            fixed_order_cost=15.0,
            holding_cost=0.05,
        )
        sol = solve_wagner_whitin(spec)
        self.assertEqual(sol.order_plan, (37.0,))
        self.assertEqual(sol.inventory_trajectory, (0.0,))
        self.assertAlmostEqual(sol.total_cost, 61.25, places=12)
        self.assertTrue(validate_solution(spec, sol).passed)

    def test_zero_fixed_cost_degenerates_to_lot_for_lot(self) -> None:
        spec = SimplifiedLotSizing(
            demand=(12.0, 0.0, 25.0, 8.0, 15.0),
            purchase_cost=2.0,
            fixed_order_cost=0.0,
            holding_cost=0.4,
        )
        sol = solve_wagner_whitin(spec)
        self.assertEqual(sol.order_plan, (12.0, 0.0, 25.0, 8.0, 15.0))
        self.assertEqual(sol.holding_cost, 0.0)
        self.assertEqual(sol.fixed_order_cost, 0.0)
        self.assertAlmostEqual(sol.total_cost, 120.0, places=12)
        self.assertTrue(validate_solution(spec, sol).passed)

    def test_zero_holding_cost_degenerates_to_single_first_positive_order(self) -> None:
        spec = SimplifiedLotSizing(
            demand=(0.0, 10.0, 20.0, 0.0, 30.0),
            purchase_cost=1.5,
            fixed_order_cost=25.0,
            holding_cost=0.0,
        )
        sol = solve_wagner_whitin(spec)
        self.assertEqual(sol.order_plan, (0.0, 60.0, 0.0, 0.0, 0.0))
        self.assertEqual(sol.regeneration_points, (2,))
        self.assertAlmostEqual(sol.total_cost, 115.0, places=12)
        rep = validate_solution(spec, sol)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.zero_demand_order_count, 0)

    def test_initial_inventory_netting_and_holding_cost(self) -> None:
        prob = WagnerWhitinProblem.create(
            demand=(5.0, 5.0, 10.0, 10.0),
            purchase_cost=2.0,
            fixed_order_cost=25.0,
            holding_cost=1.0,
            initial_inventory=7.0,
            include_purchase=True,
        )
        net_d, init_inv, init_hold = net_initial_inventory(
            prob.demand, prob.holding_costs, prob.initial_inventory
        )
        self.assertEqual(net_d, (0.0, 3.0, 10.0, 10.0))
        self.assertEqual(init_inv, (2.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(init_hold, 2.0, places=12)

        sol = solve_wagner_whitin(prob)
        self.assertEqual(sol.order_plan, (0.0, 23.0, 0.0, 0.0))
        self.assertEqual(sol.inventory_trajectory, (2.0, 20.0, 10.0, 0.0))
        self.assertAlmostEqual(sol.purchase_cost, 46.0, places=12)
        self.assertAlmostEqual(sol.fixed_order_cost, 25.0, places=12)
        self.assertAlmostEqual(sol.holding_cost, 32.0, places=12)
        self.assertAlmostEqual(sol.total_cost, 103.0, places=12)
        self.assertTrue(validate_solution(prob, sol).passed)

    def test_initial_inventory_exceeds_demand_guard(self) -> None:
        with self.assertRaises(ValueError):
            WagnerWhitinProblem.create(
                demand=(5.0, 5.0),
                purchase_cost=1.0,
                fixed_order_cost=10.0,
                holding_cost=0.5,
                initial_inventory=15.0,
                terminal_inventory_zero=True,
            )
        prob_open = WagnerWhitinProblem.create(
            demand=(5.0, 5.0),
            purchase_cost=1.0,
            fixed_order_cost=10.0,
            holding_cost=0.5,
            initial_inventory=15.0,
            terminal_inventory_zero=False,
        )
        sol = solve_wagner_whitin(prob_open)
        self.assertEqual(sol.order_plan, (0.0, 0.0))
        self.assertEqual(sol.inventory_trajectory, (10.0, 5.0))
        self.assertAlmostEqual(sol.total_cost, 7.5, places=12)
        self.assertTrue(validate_solution(prob_open, sol).passed)

    def test_non_stationary_costs_and_speculative_guard(self) -> None:
        # Non-speculative: c_t + h_t >= c_{t+1}
        prob_ok = WagnerWhitinProblem.create(
            demand=(10.0, 10.0, 10.0),
            purchase_cost=(5.0, 4.8, 3.0),
            fixed_order_cost=(20.0, 20.0, 20.0),
            holding_cost=(0.5, 0.5, 0.5),
        )
        ok, viol = check_non_speculative(prob_ok.purchase_costs, prob_ok.holding_costs)
        self.assertTrue(ok)
        self.assertEqual(viol, ())
        sol_ok = solve_wagner_whitin(prob_ok)
        self.assertEqual(sol_ok.order_plan, (20.0, 0.0, 10.0))
        self.assertAlmostEqual(sol_ok.total_cost, 175.0, places=12)
        self.assertTrue(validate_solution(prob_ok, sol_ok).passed)

        # Speculative violation: c_1 + h_1 = 2.0 < c_2 = 10.0
        prob_spec = WagnerWhitinProblem.create(
            demand=(0.0, 10.0, 10.0),
            purchase_cost=(1.0, 10.0, 10.0),
            fixed_order_cost=(5.0, 5.0, 5.0),
            holding_cost=(1.0, 1.0, 1.0),
        )
        with self.assertRaises(SpeculativeCostError):
            solve_wagner_whitin(prob_spec)

        # Explicit opt-in returns exact concave optimum and flags warning
        sol_spec = solve_wagner_whitin(prob_spec, allow_speculative=True)
        self.assertFalse(sol_spec.is_non_speculative)
        self.assertEqual(sol_spec.speculative_violations, (1,))
        self.assertTrue(len(sol_spec.warnings) >= 1)
        enum_res = enumerate_regeneration_plans(prob_spec)
        within, _, _, _ = compare_objectives(sol_spec.total_cost, enum_res.total_cost)
        self.assertTrue(within)

        # Reject include_purchase=False when purchase_cost varies across periods
        with self.assertRaises(ValueError):
            WagnerWhitinProblem.create(
                demand=(10.0, 10.0),
                purchase_cost=(2.0, 1.5),
                fixed_order_cost=10.0,
                holding_cost=1.0,
                include_purchase=False,
            )

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WagnerWhitinProblem.create((), 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            WagnerWhitinProblem.create((-1.0, 5.0), 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            WagnerWhitinProblem.create((5.0, 5.0), 1.0, -2.0, 1.0)
        with self.assertRaises(ValueError):
            WagnerWhitinProblem.create((5.0, 5.0), 1.0, 2.0, float("nan"))
        with self.assertRaises(TypeError):
            solve_wagner_whitin({"demand": (1.0,)})  # type: ignore[arg-type]


class TestPhase3CEnumerationAndRandomized(unittest.TestCase):
    """Cross-check DP against both independent enumeration oracles and randomized invariants."""

    def test_tied_optimal_solutions_both_enumerators(self) -> None:
        spec = SimplifiedLotSizing(
            demand=(10.0, 10.0),
            purchase_cost=2.0,
            fixed_order_cost=10.0,
            holding_cost=1.0,
        )
        sol = solve_wagner_whitin(spec)
        enum_reg = enumerate_regeneration_plans(spec)
        enum_int = enumerate_integer_actions(spec)
        self.assertAlmostEqual(sol.total_cost, 60.0, places=12)
        self.assertAlmostEqual(enum_reg.total_cost, 60.0, places=12)
        self.assertAlmostEqual(enum_int.total_cost, 60.0, places=12)
        self.assertEqual(enum_reg.optimal_plan_count, 2)
        self.assertEqual(enum_int.optimal_plan_count, 2)

    def test_full_integer_action_space_verifies_zio(self) -> None:
        rng = np.random.default_rng(3030)
        for _ in range(15):
            horizon = int(rng.integers(3, 6))
            demand = tuple(float(int(x)) for x in rng.integers(0, 5, size=horizon))
            if sum(demand) == 0:
                demand = (0.0,) * (horizon - 1) + (2.0,)
            i0 = float(int(rng.integers(0, min(4, int(sum(demand)) + 1))))
            prob = WagnerWhitinProblem.create(
                demand=demand,
                purchase_cost=float(np.round(rng.uniform(0.5, 4.0), 2)),
                fixed_order_cost=float(np.round(rng.uniform(0.0, 20.0), 2)),
                holding_cost=float(np.round(rng.uniform(0.0, 3.0), 2)),
                initial_inventory=i0,
            )
            sol = solve_wagner_whitin(prob)
            enum_reg = enumerate_regeneration_plans(prob)
            enum_int = enumerate_integer_actions(prob)

            ok_reg, diff_reg, _, _ = compare_objectives(sol.total_cost, enum_reg.total_cost)
            ok_int, diff_int, _, _ = compare_objectives(sol.total_cost, enum_int.total_cost)
            self.assertTrue(ok_reg, f"Regen diff={diff_reg}")
            self.assertTrue(ok_int, f"Full integer diff={diff_int}")
            self.assertTrue(validate_solution(prob, sol).passed)

    def test_regeneration_enumeration_medium_horizons(self) -> None:
        rng = np.random.default_rng(3031)
        for horizon in (6, 8, 10):
            demand = tuple(
                0.0 if rng.random() < 0.25 else float(rng.integers(1, 50))
                for _ in range(horizon)
            )
            prob = WagnerWhitinProblem.create(
                demand=demand,
                purchase_cost=float(rng.uniform(0.5, 5.0)),
                fixed_order_cost=float(rng.uniform(1.0, 150.0)),
                holding_cost=float(rng.uniform(0.01, 2.0)),
                initial_inventory=0.0,
            )
            sol = solve_wagner_whitin(prob)
            enum_reg = enumerate_regeneration_plans(prob)
            ok, diff, _, _ = compare_objectives(
                sol.total_cost, enum_reg.total_cost, abs_tol=ORACLE_ABS_TOL, rel_tol=ORACLE_REL_TOL
            )
            self.assertTrue(ok, f"T={horizon} diff={diff}")
            self.assertTrue(validate_solution(prob, sol).passed)

    def test_determinism_and_transition_table_audit(self) -> None:
        spec = SimplifiedLotSizing(
            demand=(15.0, 0.0, 22.0, 18.0, 30.0, 5.0),
            purchase_cost=1.8,
            fixed_order_cost=35.0,
            holding_cost=0.3,
        )
        sol1 = solve_wagner_whitin(spec, record_table=True)
        sol2 = solve_wagner_whitin(spec, record_table=True)
        sol_no_tbl = solve_wagner_whitin(spec, record_table=False)
        self.assertEqual(sol1, sol2)
        self.assertIsNotNone(sol1.transition_table)
        self.assertIsNone(sol_no_tbl.transition_table)
        self.assertEqual(sol1.order_plan, sol_no_tbl.order_plan)
        self.assertEqual(sol1.total_cost, sol_no_tbl.total_cost)
        # Transition table upper triangle populated, lower triangle None
        assert sol1.transition_table is not None
        for j in range(6):
            for k in range(6):
                if j <= k:
                    self.assertIsNotNone(sol1.transition_table[j][k])
                else:
                    self.assertIsNone(sol1.transition_table[j][k])

    def test_m5_validation_slice_no_testing_leakage(self) -> None:
        snap, history = load_frozen(ROOT)
        # Period 200-223 corresponds to get_sales_history(t=224, window=24), strictly < 226
        sales = history.get_sales_history(224, window=24)
        self.assertEqual(int(sales.period_id.min()), 200)
        self.assertEqual(int(sales.period_id.max()), 223)
        self.assertTrue((sales.period_id < 226).all())

        prods = snap.products.set_index("sku_id")
        for sku_id, grp in sales.groupby("sku_id", sort=True):
            grp = grp.sort_values("period_id")
            row = prods.loc[sku_id]
            spec = SimplifiedLotSizing(
                demand=tuple(float(x) for x in grp.observed_sales),
                purchase_cost=float(row.purchase_cost),
                fixed_order_cost=float(row.fixed_order_cost),
                holding_cost=float(row.holding_cost),
                include_purchase=True,
            )
            sol = solve_wagner_whitin(spec)
            rep = validate_solution(spec, sol)
            self.assertTrue(rep.passed, f"{sku_id} failed: {rep.failure_reasons}")
            self.assertGreater(sol.total_cost, 0.0)


if __name__ == "__main__":
    unittest.main()
