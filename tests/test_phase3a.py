"""Public contract, mathematical edges, information isolation and execution checks."""

import unittest
from dataclasses import replace, FrozenInstanceError, asdict
from statistics import mean, stdev
from math import isfinite, nextafter, inf
from src.policies import propose, PolicyConfig, PolicyProposal
from src.policies.statistics import protection_samples, inverse_cdf
from src.policies.rounding import legalize
from src.policies.diagnostics import diagnose
from src.simulation.engine import Engine
from src.simulation.state import Scenario, Product, State, Order, Resource
from phase3a.analytical import synthetic, one, hand
from phase3a.study import (
    setup,
    context_at,
    perturb,
    empirical_grid,
    config,
    NAMES,
    SPEC,
)


class Rules(unittest.TestCase):
    def test_hand(self):
        cases = hand()
        self.assertEqual(set(x["case"] for x in cases), set(range(1, 11)))
        self.assertTrue(all(x["status"] == "PASS" for x in cases))

    def test_eoq_degeneracy(self):
        for name in ("B1", "B2"):
            for k, h in [(0, 1), (5, 0), (0, 0)]:
                x = one(synthetic(k=k, h=h, ip=200), name)
                self.assertIsNone(x.economic_order_quantity)
                self.assertIn("review_demand_fallback", x.diagnostic_flags)
                self.assertEqual(x.proposed_quantity, 100)
        for name in NAMES:
            for ip, qty in [(0, 0), (1, 0), (-15, 15)]:
                x = one(synthetic([0] * 24, ip, k=0, h=0), name)
                self.assertIsNone(x.coefficient_of_variation)
                self.assertEqual(x.proposed_quantity, qty)
                self.assertTrue(
                    all(isfinite(v) for v in asdict(x).values() if type(v) is float)
                )

    def test_invalid_inputs(self):
        for kwargs in [
            dict(h=-1),
            dict(k=-5),
            dict(k=float("inf")),
            dict(h=float("nan")),
            dict(lead=0),
            dict(pack=0),
        ]:
            with self.assertRaises(ValueError):
                synthetic(**kwargs)
        for kwargs in [
            dict(alpha=1),
            dict(alpha=0),
            dict(review_period=0),
            dict(history_window=23),
            dict(multi_batch=True),
            dict(order_gap_multiplier=2),
        ]:
            with self.assertRaises(ValueError):
                PolicyConfig("B0", **kwargs)
        c = synthetic()
        for altered in (
            replace(c, as_of_period=24),
            replace(c, history_window_end=25),
            replace(c, inventory_position=(100,)),
            replace(c, historical_mean=(500,)),
            replace(c, allowed_future_information=(9999,)),
            replace(c, units=("item", "USD", "slot", "year")),
            replace(c, historical_known_prices=((100,) * 23,)),
            replace(c, historical_observed_sales=((-1,) * 24,)),
        ):
            with self.assertRaises(ValueError):
                one(altered, "B0")
        with self.assertRaises(ValueError):
            one(synthetic(lead=24), "B3")
        x = one(synthetic(lead=23), "B3")
        self.assertIsNone(x.std_protection)
        self.assertFalse(x.overlapping_windows)
        with self.assertRaises(ValueError):
            one(synthetic(lead=23), "B0", normal_on_totals=True)

    def test_quantile_math(self):
        samples = [1, 1, 2, 2, 4, 4, 5, 6, 8, 20]
        self.assertEqual(inverse_cdf(samples, 0.9), (9, 8))
        self.assertEqual(inverse_cdf(list(range(100)), 0.14), (14, 13))
        self.assertEqual(protection_samples((1, 2, 3, 4), 3), (6, 9))
        self.assertEqual(
            [inverse_cdf(range(23), a)[0] for a in SPEC["alpha_grid"]],
            [19, 20, 21, 22, 23, 23],
        )
        x = one(synthetic(), "B3")
        self.assertEqual(
            (
                x.sample_size,
                x.quantile_rank,
                x.unique_sample_count,
                x.tail_observation_count,
            ),
            (23, 22, 1, 0),
        )
        self.assertTrue(x.target_equals_sample_max and x.overlapping_windows)
        self.assertIsNone(x.safety_stock)

    def test_rounding_boundaries(self):
        for q, v in [
            (0, 0),
            (-2, 0),
            (1e-14, 12),
            (12, 12),
            (nextafter(12, inf), 12),
            (12 + 1e-8, 18),
        ]:
            self.assertEqual(legalize(q, 10, 6).packed, v)
        x = legalize(4.3, 10, 6)
        self.assertEqual(
            (x.integer, x.moq, x.packed, x.moq_uplift, x.pack_uplift), (5, 10, 12, 5, 2)
        )
        self.assertAlmostEqual(x.integer_uplift, 0.7)
        for q in (float("nan"), inf):
            with self.assertRaises(ValueError):
                legalize(q, 1, 1)

    def test_continuous(self):
        c = synthetic([1.25] * 24, 0.15, divisible=True)
        for name in NAMES:
            x = one(c, name)
            self.assertEqual(x.proposed_quantity, x.raw_order_quantity)
            self.assertIsNone(x.integer_order_quantity)
            self.assertIn("phase2_unit_step_incompatible", x.diagnostic_flags)
        self.assertEqual(one(c, "B0", continuous_unit_pack=True).proposed_quantity, 3)
        self.assertEqual(
            one(
                synthetic([1.25] * 24, 0.15, divisible=True, pack=0.25), "B0"
            ).proposed_quantity,
            2.5,
        )

    def test_fixed_batch_first(self):
        c = synthetic(ip=-40, moq=110, pack=12)
        single = one(c, "B1")
        multi = one(c, "B1", multi_batch=True)
        self.assertEqual(
            (
                single.raw_order_quantity,
                single.fixed_legal_batch,
                single.proposed_quantity,
            ),
            (100, 120, 120),
        )
        self.assertEqual(single.single_batch_shortfall, 120)
        self.assertIn("single_batch_not_above_threshold", single.diagnostic_flags)
        self.assertEqual((multi.legal_batch_count, multi.proposed_quantity), (3, 360))
        c = synthetic(ip=-30, moq=110, pack=12)
        multi = one(c, "B1", multi_batch=True)
        self.assertEqual(
            (multi.raw_batch_count, multi.legal_batch_count, multi.proposed_quantity),
            (3, 2, 240),
        )
        self.assertIn("batch_count_changed", multi.diagnostic_flags)

    def test_gap_and_safety(self):
        c = synthetic([40, 160] * 12, ip=100)
        x = one(c, "B2", safety_stock_multiplier=0, order_gap_multiplier=1.5)
        self.assertEqual(
            (x.reorder_point, x.target_inventory, x.raw_order_quantity), (200, 350, 250)
        )
        mid = one(synthetic(ip=200), "B2", order_gap_multiplier=0)
        self.assertTrue(mid.triggered)
        self.assertEqual(mid.proposed_quantity, 0)
        self.assertEqual(
            one(synthetic(lead=3), "B0", review_period=2).target_inventory, 500
        )

    def test_waves_and_capacity(self):
        c = synthetic(
            ip=90,
            pipe=(Order("X", "A", 24, 25, 20, 20), Order("Y", "A", 23, 27, 10, 10)),
        )
        c = replace(c, resource_constraints=Resource(25, 0, 150))
        rows = propose(c, config("B0"))
        summary, waves = diagnose(c, rows)
        self.assertEqual(summary["budget_gap"], 770)
        self.assertTrue(summary["budget_conflict"])
        self.assertIsNone(summary["budget_ratio"])
        self.assertGreater(
            summary["requested_volume"], summary["current_free_capacity"]
        )
        self.assertEqual([w["arrival_period"] for w in waves], [26, 27])
        self.assertEqual([w["existing_due_volume"] for w in waves], [20, 10])
        self.assertEqual(summary["peak_projected_overflow"], 0)
        self.assertGreater(summary["peak_no_consumption_overflow"], 0)
        self.assertEqual(rows[0].proposed_quantity, 110)
        self.assertFalse(summary["allocation_performed"])

    def test_multiple_leads_and_no_clipping(self):
        c = synthetic(ip=0)
        p = replace(c.product_parameters[0], sku_id="B", lead_time=3, unit_volume=2)
        repeated = {
            k: getattr(c, k) * 2
            for k in (
                "historical_observed_sales",
                "historical_known_prices",
                "historical_mean",
                "historical_std",
                "historical_quantiles",
                "current_inventory",
                "current_backorders",
                "inventory_position",
            )
        }
        c = replace(
            c,
            **repeated,
            sku_ids=("A", "B"),
            product_parameters=(*c.product_parameters, p),
            resource_constraints=Resource(25, 50, 250),
        )
        rows = propose(c, config("B0"))
        summary, waves = diagnose(c, rows)
        self.assertEqual([x.proposed_quantity for x in rows], [200, 400])
        self.assertEqual([x["arrival_period"] for x in waves], [26, 28])
        self.assertEqual([x["new_due_volume"] for x in waves], [200, 800])
        self.assertEqual(summary["requested_procurement_cost"], 4200)
        self.assertEqual(summary["budget_gap"], 4150)
        self.assertEqual(summary["peak_projected_overflow"], 550)
        self.assertFalse(summary["current_capacity_violation"])
        self.assertIsNone(waves[1]["future_actual_violation"])

    def test_synthetic_multiperiod(self):
        # No actual validation demand. Exercise audited phase 2 commitments under ample resources.
        for name in NAMES:
            initial = State(25, (120,), (0,), ())
            case = Scenario(
                "synthetic",
                (
                    Product(
                        "A",
                        7,
                        10,
                        holding_cost=1,
                        fixed_order_cost=50,
                        lead_time=2,
                        minimum_order_quantity=10,
                        order_multiple=6,
                    ),
                ),
                tuple(Resource(t, 1e7, 1e7) for t in range(25, 31)),
                initial,
                currency="synthetic",
                capacity_unit="slot",
            )
            e = Engine(case)
            hist = [80, 120] * 12
            for t, d in enumerate((120, 0, 80, 150, 45, 95), 25):
                s = e.begin_period(t)
                c = synthetic(
                    hist[-24:],
                    s.position(e.keys)[0],
                    lead=2,
                    moq=10,
                    pack=6,
                    pipe=s.pipeline,
                )
                c = replace(
                    c,
                    period=t,
                    as_of_period=t,
                    history_window_start=t - 24,
                    history_window_end=t - 1,
                    resource_constraints=e.resource,
                )
                x = one(c, name)
                self.assertEqual(s, e.get_state())
                e.submit_orders({"A": x.proposed_quantity})
                r = e.settle_period({"A": d})
                self.assertEqual(r.audit.balance_error, 0)
                hist.append(d)
            self.assertEqual(len(e.get_ledger()), 6)
            self.assertTrue(isfinite(e.finalize()["economic_profit"]))


class Information(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case, cls.history, cls.initial = setup()

    def test_perturbation(self):
        rows = list(perturb(self.case, self.history, self.initial))
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(x["status"] == "PASS" for x in rows))

    def test_frozen_snapshots(self):
        for t in SPEC["periods"]:
            c = context_at(self.case, self.history, self.initial, t)
            self.assertEqual(
                (c.history_window_start, c.history_window_end), (t - 24, t - 1)
            )
            self.assertEqual(c.current_inventory, self.initial.on_hand)
            for name in NAMES:
                before = asdict(c)
                rows = propose(c, config(name))
                self.assertEqual(len(rows), 12)
                self.assertEqual(before, asdict(c))
                self.assertEqual(rows, propose(c, config(name)))
                for p, x in zip(c.product_parameters, rows):
                    self.assertIsInstance(x, PolicyProposal)
                    self.assertEqual(
                        x.proposed_quantity, p.quantity(x.proposed_quantity, True)
                    )
                    self.assertAlmostEqual(
                        x.requested_procurement_cost,
                        x.proposed_quantity * p.purchase_cost,
                    )
                with self.assertRaises(FrozenInstanceError):
                    rows[0].proposed_quantity = 0

    def test_matched_comparison(self):
        c = context_at(self.case, self.history, self.initial, 200)
        for r in empirical_grid(c):
            self.assertAlmostEqual(
                r["aggregation_difference"] + r["distribution_difference"],
                r["empirical_minus_iid"],
            )
            if r["alpha"] >= 0.975:
                self.assertTrue(
                    r["has_shared_target"] and r["target_equals_sample_max"]
                )
        for i, x in enumerate(propose(c, config("B0"))):
            y = c.historical_observed_sales[i]
            self.assertEqual(x.estimated_mean, mean(y))
            self.assertEqual(x.estimated_std, stdev(y))
            self.assertEqual(x.protection_period, 2)
