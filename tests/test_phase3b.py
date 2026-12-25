"""Phase 3B unit tests for shared resource allocation (R1, R2, B1 Strict/Flexible, capacity, engine)."""

from copy import copy
from dataclasses import FrozenInstanceError, asdict, replace
import unittest
from src.allocation import (
    AllocationConfig,
    AllocationRecord,
    AllocationResult,
    SkuValueModel,
    allocate,
    evaluate_value_curve,
    make_executable_policy,
)
from src.evaluation import run_period
from src.policies import propose
from src.simulation.engine import Engine
from src.simulation.state import BACK, LOST, Product
from phase3a.study import config as policy_cfg, context_at, setup as setup_frozen
from phase3b.validation import make_context, manual_proposal, run_hand_cases


class AllocationContractsAndRules(unittest.TestCase):
    def test_config_validation(self):
        for bad in (
            dict(allocation_rule="R3"),
            dict(allocation_rule="R1", fulfillment_mode="other"),
            dict(allocation_rule="R1", b1_mode="hybrid"),
            dict(allocation_rule="R1", capacity_forecast_basis="future"),
            dict(allocation_rule="R1", evaluation_periods=0),
            dict(allocation_rule="R1", capacity_buffer_ratio=1.5),
            dict(allocation_rule="R1", capacity_buffer_ratio=0.0),
        ):
            with self.assertRaises(ValueError):
                AllocationConfig(**bad)

    def test_all_15_hand_cases(self):
        rows = run_hand_cases()
        self.assertEqual(set(r["case_id"] for r in rows), set(range(1, 16)))
        failed = [r for r in rows if r["status"] != "PASS"]
        self.assertEqual(failed, [])

    def test_immutability_and_no_proposal_overwrite(self):
        case, hist, init = setup_frozen()
        ctx = context_at(case, hist, init, 200)
        props = propose(ctx, policy_cfg("B2"))
        before_ctx = asdict(ctx)
        before_props = tuple(asdict(p) for p in props)
        for rule in ("R1", "R2"):
            res = allocate(ctx, props, AllocationConfig(rule))
            self.assertIsInstance(res, AllocationResult)
            self.assertEqual(before_ctx, asdict(ctx))
            self.assertEqual(before_props, tuple(asdict(p) for p in props))
            self.assertEqual(len(res.records), 12)
            for rec in res.records:
                self.assertIsInstance(rec, AllocationRecord)
                self.assertAlmostEqual(
                    rec.requested_quantity - rec.allocated_quantity, rec.rejected_quantity
                )
            with self.assertRaises(FrozenInstanceError):
                res.records[0].allocated_quantity = 0

    def test_non_binding_preserves_original(self):
        case, hist, init = setup_frozen()
        ctx = context_at(case, hist, init, 200)
        for pol in ("B0", "B3"):
            props = propose(ctx, policy_cfg(pol))
            for rule in ("R1", "R2"):
                res = allocate(ctx, props, AllocationConfig(rule))
                self.assertEqual(res.summary.stopping_reason, "no_binding_constraint")
                self.assertEqual(res.summary.binding_constraint, "none")
                for p, r in zip(props, res.records):
                    self.assertEqual(r.allocated_quantity, p.proposed_quantity)
                    self.assertEqual(r.rejected_quantity, 0)

    def test_r1_proportional_moq_and_residual(self):
        # 2 SKUs: A req=100, c=1, MOQ=40, pack=5; B req=100, c=1, MOQ=10, pack=5.
        # Budget = 60 -> rho = 0.30 -> y_A=30 (< MOQ 40 -> excluded!), y_B=30 (>= MOQ 10 -> stays 30).
        # Remaining budget = 30. A needs 40 (>30) -> cannot activate A! B takes residual packs up to 60!
        prods = (
            Product("A", 1.0, 3.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=40, order_multiple=5),
            Product("B", 1.0, 3.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=10, order_multiple=5),
        )
        ctx = make_context(prods, ((100,) * 24,) * 2, (0, 0), budget=60.0, capacity=1e5)
        props = (manual_proposal(ctx, 0, 100), manual_proposal(ctx, 1, 100))
        res = allocate(ctx, props, AllocationConfig("R1"))
        self.assertEqual(res.records[0].allocated_quantity, 0)
        self.assertEqual(res.records[1].allocated_quantity, 60)
        self.assertEqual(res.summary.moq_excluded_skus, 1)
        self.assertAlmostEqual(res.summary.residual_reallocated_spending, 30.0)

    def test_r2_lost_sales_no_double_counting_and_pre_arrival(self):
        # L=2, OH=50, demand constant 100/week -> period t loses 50 irreversibly (pre-arrival!),
        # period t+1 loses 100 irreversibly, arrival at t+2 faces 100 demand with OH_pre=0.
        # Margin = 10 - 6 = 4, extra_ls = 1, h = 0.2, K = 20.
        # V(0) = -1 * 100 = -100; V(60) = 4*60 - 1*40 - 20 = 180 -> net vs 0 = 280 = 60*(4+1) - 20!
        # V(120) = 4*100 - 0.2*20 - 20 = 376 -> net vs 0 = 476 = 100*(4+1) - 20*0.2 - 20!
        p = (Product("A", 6.0, 10.0, holding_cost=0.2, lost_sales_penalty=1.0, fixed_order_cost=20.0, lead_time=2),)
        ctx = make_context(p, ((100,) * 24,), (50,), budget=1000.0, capacity=1e5)
        prop = (manual_proposal(ctx, 0, 120),)
        model = SkuValueModel.build(ctx, 0, p[0], prop[0], AllocationConfig("R2", fulfillment_mode=LOST))
        self.assertAlmostEqual(model.value(60) - model.value(0), 60 * 5.0 - 20.0)
        self.assertAlmostEqual(model.value(120) - model.value(0), 100 * 5.0 - 20 * 0.2 - 20.0)

    def test_r2_backorder_no_revenue_double_counting(self):
        # Backorder mode: margin (p-c) must NOT alter R2 backorder valuation! Only backorder_cost, holding_cost, K matter.
        p_hi = (Product("A", 5.0, 50.0, holding_cost=0.1, backorder_cost=2.0, fixed_order_cost=10.0, lead_time=1),)
        p_lo = (Product("A", 5.0, 6.0, holding_cost=0.1, backorder_cost=2.0, fixed_order_cost=10.0, lead_time=1),)
        ctx_hi = make_context(p_hi, ((50,) * 24,), (0,), budget=200.0, capacity=1e5)
        ctx_lo = make_context(p_lo, ((50,) * 24,), (0,), budget=200.0, capacity=1e5)
        m_hi = SkuValueModel.build(ctx_hi, 0, p_hi[0], manual_proposal(ctx_hi, 0, 100), AllocationConfig("R2", fulfillment_mode=BACK))
        m_lo = SkuValueModel.build(ctx_lo, 0, p_lo[0], manual_proposal(ctx_lo, 0, 100), AllocationConfig("R2", fulfillment_mode=BACK))
        # At t=25: pre-arrival demand 50 -> pre_bo=50. At t+1: demand 50 -> total backlog if x=0 is 100.
        # V(0) = -2*100 = -200. V(40) = -2*60 - 10 = -130 -> delta = +70 (identical regardless of selling price 50 vs 6!)
        self.assertAlmostEqual(m_hi.value(40) - m_hi.value(0), 70.0)
        self.assertAlmostEqual(m_lo.value(40) - m_lo.value(0), 70.0)

    def test_r2_non_convex_value_curve(self):
        case, hist, init = setup_frozen()
        ctx = context_at(case, hist, init, 200)
        props = propose(ctx, policy_cfg("B2"))
        _, _, aligned = __import__("src.allocation.contracts", fromlist=["canonical_inputs"]).canonical_inputs(
            ctx, props, AllocationConfig("R2")
        )
        curve = evaluate_value_curve(ctx, aligned, "FOODS_3_541", [0, 1, 10, 50, 150, 300, 600], AllocationConfig("R2"))
        self.assertEqual(curve[0]["net_value_vs_zero"], 0.0)
        self.assertLess(curve[1]["net_value_vs_zero"], 0.0)  # 1 unit cannot cover fixed cost K
        self.assertGreater(curve[5]["net_value_vs_zero"], 0.0)  # 300 units overcome K strongly

    def test_b1_strict_vs_flexible_period200(self):
        case, hist, init = setup_frozen()
        ctx = context_at(case, hist, init, 200)
        props = propose(ctx, policy_cfg("B1"))
        for rule in ("R1", "R2"):
            strict_res = allocate(ctx, props, AllocationConfig(rule, b1_mode="strict"))
            flex_res = allocate(ctx, props, AllocationConfig(rule, b1_mode="flexible"))
            self.assertEqual(strict_res.summary.b1_split_skus, 0)
            self.assertEqual(strict_res.summary.b1_over_total_budget_skus, 1)  # FOODS_3_090 ($3983.79 > $3470.12)
            # Every SKU in strict is either 0 or full EOQ batch
            for rec in strict_res.records:
                self.assertIn(rec.allocated_quantity, (0, rec.requested_quantity))
                self.assertTrue(rec.fixed_batch_preserved)
            # Flexible splits batches
            self.assertGreater(flex_res.summary.b1_split_skus, 0)

    def test_budget_only_vs_budget_plus_projected_capacity(self):
        # unit_volume=2, cap=100, OH=40 (vol 80), demand=100/wk -> OH_pre=0, free vol at t+1 = 100 (fits 50 units).
        # Budget=60 (c=1) fits 60 units; demand=100 makes every unit up to 60 economically valuable for R2 too.
        p = (Product("A", 1.0, 5.0, holding_cost=0.01, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1, unit_volume=2.0),)
        ctx = make_context(p, ((100,) * 24,), (40,), budget=60.0, capacity=100.0)
        props = (manual_proposal(ctx, 0, 100),)
        for rule in ("R1", "R2"):
            b_only = allocate(ctx, props, AllocationConfig(rule, enforce_projected_capacity=False))
            b_cap = allocate(ctx, props, AllocationConfig(rule, enforce_projected_capacity=True))
            self.assertEqual(b_only.records[0].allocated_quantity, 60)
            self.assertEqual(b_cap.records[0].allocated_quantity, 50)
            self.assertGreater(b_only.summary.projected_peak_overflow_after, 0)
            self.assertEqual(b_cap.summary.projected_new_deferred_volume_after, 0)

    def test_rejects_future_information_and_mismatched_proposals(self):
        p = (Product("A", 2.0, 5.0),)
        ctx = make_context(p, ((10,) * 24,), (10,), budget=100.0, capacity=500.0)
        prop = (manual_proposal(ctx, 0, 10),)
        with self.assertRaises(ValueError):
            allocate(replace(ctx, allowed_future_information=(99,)), prop, AllocationConfig("R1"))
        with self.assertRaises(ValueError):
            allocate(ctx, (replace(prop[0], period=999),), AllocationConfig("R2"))
        with self.assertRaises(ValueError):
            allocate(ctx, (), AllocationConfig("R1"))

    def test_r2_stops_with_unused_budget_when_marginal_value_negative(self):
        # High fixed cost + ample initial inventory under a binding budget conflict -> R2 stops early
        p = (
            Product("A", 1.0, 5.0, holding_cost=0.1, fixed_order_cost=0.0, minimum_order_quantity=1, order_multiple=1),
            Product("B", 1.0, 1.5, holding_cost=0.1, fixed_order_cost=100.0, minimum_order_quantity=1, order_multiple=1),
        )
        ctx = make_context(p, ((10,) * 24, (10,) * 24), (10, 50), budget=50.0, capacity=1e5)
        props = (manual_proposal(ctx, 0, 30), manual_proposal(ctx, 1, 40))  # req=$70 > $50 budget
        res = allocate(ctx, props, AllocationConfig("R2"))
        self.assertEqual(res.records[0].allocated_quantity, 10)  # covers 10 demand of A at t+1
        self.assertEqual(res.records[1].allocated_quantity, 0)   # B has ample stock + high K
        self.assertEqual(res.summary.stopping_reason, "non_positive_marginal_value")
        self.assertAlmostEqual(res.summary.remaining_budget, 40.0)

    def test_exhaustive_knapsack_gap_preserved_honestly(self):
        # 0-1 knapsack: budget=100; A costs 60 (val=66, score=1.10); B,C cost 50 each (val=52, score=1.04)
        # Greedy R2 picks A (val=66) while exact optimum picks B+C (val=104).
        p = (
            Product("A", 1.0, 2.10, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=60, order_multiple=60),
            Product("B", 1.0, 2.04, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=50, order_multiple=50),
            Product("C", 1.0, 2.04, holding_cost=0.0, fixed_order_cost=0.0, minimum_order_quantity=50, order_multiple=50),
        )
        ctx = make_context(p, ((100,) * 24,) * 3, (100, 100, 100), budget=100.0, capacity=1e5)
        props = tuple(manual_proposal(ctx, i, q, "B1") for i, q in enumerate((60, 50, 50)))
        res = allocate(ctx, props, AllocationConfig("R2", b1_mode="strict"))
        self.assertEqual(res.records[0].allocated_quantity, 60)
        self.assertEqual(res.records[1].allocated_quantity, 0)
        self.assertEqual(res.records[2].allocated_quantity, 0)
        self.assertAlmostEqual(res.summary.estimated_total_economic_value, 66.0)

    def test_executable_policy_with_phase2_engine_8_periods(self):
        case, hist, _ = setup_frozen()
        for pol, b1m in (("B0", "flexible"), ("B1", "strict"), ("B1", "flexible"), ("B2", "flexible"), ("B3", "flexible")):
            for rule in ("R1", "R2"):
                eng = Engine(case, LOST)
                exe = make_executable_policy(policy_cfg(pol), AllocationConfig(rule, fulfillment_mode=LOST, b1_mode=b1m))
                for t in range(200, 208):
                    one = hist.get_sales_history(t + 1, 1)
                    demand = dict(zip(one.sku_id, one.observed_sales, strict=True))
                    res = run_period(eng, t, hist, exe, lambda _: demand)
                    self.assertEqual(res.audit.balance_error, 0)
                    self.assertEqual(res.audit.budget_violation, 0)
                    self.assertEqual(res.audit.capacity_violation, 0)
                kpis = eng.finalize()
                self.assertEqual(len(exe.history), 8)
                self.assertGreaterEqual(kpis["micro_immediate_fill_rate"], 0.0)
                self.assertLessEqual(kpis["micro_immediate_fill_rate"], 1.0)

    def test_no_future_leakage_across_all_rules(self):
        case, hist, init = setup_frozen()
        ctx_base = context_at(case, hist, init, 200)
        hist_mod = copy(hist)
        hist_mod._data = hist._data.copy()
        hist_mod._data.loc[hist_mod._data.period_id >= 200, "observed_sales"] = 888888
        hist_mod._data.loc[hist_mod._data.period_id >= 200, "selling_price"] = 777.77
        ctx_mod = context_at(case, hist_mod, init, 200)
        for pol, b1m in (("B1", "strict"), ("B1", "flexible"), ("B2", "flexible")):
            p1 = propose(ctx_base, policy_cfg(pol))
            p2 = propose(ctx_mod, policy_cfg(pol))
            for rule in ("R1", "R2"):
                r1 = allocate(ctx_base, p1, AllocationConfig(rule, b1_mode=b1m))
                r2 = allocate(ctx_mod, p2, AllocationConfig(rule, b1_mode=b1m))
                self.assertEqual(r1.records, r2.records)
                self.assertEqual(r1.summary.allocated_spending, r2.summary.allocated_spending)


if __name__ == "__main__":
    unittest.main()
