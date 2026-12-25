"""Unit and isolation tests. Uses synthetic data and closed development history only."""

from dataclasses import replace, fields, is_dataclass, FrozenInstanceError
from copy import copy
import unittest
import pandas as pd
from src.freeze import load_frozen
from src.io import read_json
from src.parameters import custom
from src.simulation.accounting import Terminal
from src.simulation.engine import Engine
from src.simulation.state import Order, Product, Scenario, BACK, alternative_opening
from src.simulation.audit import verify, AuditError
from src.simulation.offline_contracts import OracleContext, SimplifiedLotSizing
from src.decision_context import build_context, DecisionContext
from src.evaluation import run_period
from phase2.integration import FixedMock, VectorMock
from phase2.hand import cases, fixture, run, step


class Information(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s, cls.history = load_frozen(".")
        cls.case = Scenario.from_snapshot(s)
        cls.engine = Engine(cls.case)
        cls.engine.begin_period(200)
        cls.ctx = build_context(cls.history, cls.engine)

    def altered(self, mask, col):
        h = copy(self.history)
        h._data = h._data.loc[h._data.period_id <= 207].copy()
        selected = mask(h._data.period_id)
        self.assertTrue(selected.any())
        h._data.loc[selected, col] = 999999
        return build_context(h, self.engine)

    def test_future_demand(self):
        self.assertEqual(self.altered(lambda t: t >= 200, "observed_sales"), self.ctx)

    def test_future_price(self):
        self.assertEqual(self.altered(lambda t: t >= 200, "selling_price"), self.ctx)

    def test_window(self):
        c = self.ctx
        self.assertEqual(
            (c.history_window_start, c.history_window_end, c.as_of_period),
            (176, 199, 200),
        )
        for col in ("observed_sales", "selling_price"):
            self.assertEqual(self.altered(lambda t: t < 176, col), c)
            for t in (176, 199):
                changed = self.altered(lambda x: x == t, col)
                self.assertNotEqual(changed.exogenous_hash(), c.exogenous_hash())
                self.assertEqual(changed.product_parameters, c.product_parameters)
        x = self.history.estimate_demand_parameters(200, 24)
        for i, k in enumerate(c.sku_ids):
            y = x[x.sku_id == k].iloc[0]
            self.assertAlmostEqual(y.rolling_mean, c.historical_mean[i])
            self.assertAlmostEqual(y.rolling_std, c.historical_std[i])
            self.assertEqual(len(c.historical_known_prices[i]), 24)
            for a, b in zip((y.q10, y.q50, y.q90), c.historical_quantiles[i]):
                self.assertAlmostEqual(a, b)
        bad = copy(self.history)
        bad._data = bad._data[bad._data.period_id != 176]
        with self.assertRaises(ValueError):
            build_context(bad, self.engine)

    def test_parity_and_endogenous_state(self):
        a, b = Engine(self.case), Engine(self.case)
        empty = dict.fromkeys(self.case.keys, 0)
        p = FixedMock(empty)
        q = VectorMock({x.sku_id: x.minimum_order_quantity for x in self.case.products})
        for t in [200, 201]:
            old = b.get_state()
            run_period(a, t, self.history, p, lambda _: empty)
            self.assertEqual(old, b.get_state())
            run_period(b, t, self.history, q, lambda _: empty)
            self.assertEqual(p.context.exogenous_hash(), q.context.exogenous_hash())
            if t == 200:
                self.assertEqual(p.context, q.context)
            else:
                self.assertNotEqual(
                    p.context.current_inventory, q.context.current_inventory
                )
        self.assertNotEqual(a.get_ledger(), b.get_ledger())

    def test_oracle_and_mutation(self):
        def inspect(x):
            self.assertNotIsInstance(x, OracleContext)
            self.assertFalse(callable(x))
            if is_dataclass(x):
                self.assertTrue(x.__dataclass_params__.frozen)
                for f in fields(x):
                    inspect(getattr(x, f.name))
            elif isinstance(x, tuple):
                for item in x:
                    inspect(item)
            else:
                self.assertIn(type(x), (str, int, float, bool, type(None)))

        inspect(self.ctx)
        self.assertEqual(self.ctx.allowed_future_information, ())
        self.assertFalse(
            set(f.name for f in fields(DecisionContext))
            & {
                "oracle",
                "history",
                "engine",
                "future_prices",
                "demand",
                "reveal",
                "realized_demand_by_period",
            }
        )
        self.assertIsNot(self.ctx.product_parameters[0], self.case.products[0])
        with self.assertRaises(FrozenInstanceError):
            self.ctx.product_parameters[0].purchase_cost = 0
        with self.assertRaises(TypeError):
            self.ctx.current_inventory[0] = 99

    def test_reveal_gate(self):
        e = Engine(self.case)
        events = []

        def reveal(t):
            events.append((t, e.phase))
            return dict.fromkeys(self.case.keys, 0)

        with self.assertRaises(ValueError):
            run_period(e, 200, self.history, FixedMock({"foreign": 4}), reveal)
        self.assertEqual(events, [])
        e.reset()
        run_period(e, 200, self.history, FixedMock({}), reveal)
        self.assertEqual(events, [(200, "committed")])
        with self.assertRaises(RuntimeError):
            build_context(self.history, e)

    def test_baseline_and_low_capacity(self):
        c = self.case
        self.assertEqual(
            (
                len(c.products),
                sum(c.initial.on_hand),
                sum(c.initial.transit(c.keys)),
                sum(c.initial.backorders),
            ),
            (12, 2602, 2602, 0),
        )
        self.assertEqual(
            (c.resources[0].warehouse_capacity, c.resources[0].purchasing_budget),
            (7788.5, 3470.121875),
        )
        self.assertEqual(sum(self.ctx.current_inventory), 5204)
        for cap, oh, remaining in [
            (2596.1666666666665, 2596, 2602),
            (3894.25, 2602, 1310),
            (5192.333333333333, 2602, 12),
        ]:
            alt, diff = alternative_opening(c, cap)
            self.assertEqual((alt, diff), alternative_opening(c, cap))
            self.assertEqual(sum(alt.initial.on_hand), oh)
            self.assertEqual(sum(x[2] for x in diff), -4.5 if oh == 2596 else 0)
            self.assertEqual(
                sum(Engine(alt).begin_period(200).transit(c.keys)), remaining
            )
        self.assertEqual(sum(c.initial.on_hand), 2602)


class Execution(unittest.TestCase):
    def test_capacity_before_backlog_and_duplicate_id(self):
        e = fixture(
            2, mode=BACK, debt=4, capacity=3, pipe=(Order("p5/A", "A", 4, 5, 5, 5),)
        )
        s = e.begin_period(5)
        self.assertEqual(
            (s.on_hand, s.backorders, s.transit(e.keys)), ((0,), (1,), (4,))
        )
        with self.assertRaisesRegex(ValueError, "duplicate order ID"):
            e.submit_orders({"A": 1})
        for bad in ("", None, [("A",)], [[[], 1]]):
            with self.assertRaises(ValueError):
                e.submit_orders(bad)
        e.submit_orders({})
        x = e.settle_period({"A": 1})
        self.assertEqual(x.closing.backorders, (2,))
        self.assertEqual(x.money.variable_procurement_cost, 0)

    def test_decimal_receipts_and_capacity_drop(self):
        e = fixture(
            0.1,
            is_divisible=True,
            order_multiple=0.1,
            unit_volume=0.25,
            capacity=0.1,
            pipe=(Order("f", "A", 4, 5, 0.6, 0.6),),
        )
        x = run(e, 0.15)
        self.assertAlmostEqual(x.flows[0].received_quantity, 0.3)
        self.assertAlmostEqual(x.flows[0].deferred_quantity, 0.3)
        self.assertAlmostEqual(x.closing.on_hand[0], 0.25)
        e = fixture(3)
        r = e.case.resources
        e = Engine(
            replace(e.case, resources=(r[0], replace(r[1], warehouse_capacity=2)))
        )
        run(e)
        with self.assertRaisesRegex(ValueError, "opening stock"):
            e.begin_period(6)
        self.assertEqual(e.get_state().on_hand, (3,))

    def test_hand(self):
        self.assertEqual([x for x in cases() if x["status"] != "PASS"], [])

    def test_atomic(self):
        e = fixture(7, minimum_order_quantity=10, order_multiple=6, budget=84)
        old = e.begin_period(5)
        for plan in [
            [("A", 12), ("A", 0)],
            {"bad": 0},
            *(
                {"A": v}
                for v in (
                    -1,
                    12.1,
                    6,
                    10,
                    18,
                    True,
                    None,
                    "12",
                    float("nan"),
                    float("inf"),
                )
            ),
        ]:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                e.submit_orders(plan)
            self.assertEqual(e.get_state(), old)
            self.assertEqual(e.phase, "decision")
        plan = {"A": 12}
        e.submit_orders(plan)
        plan.clear()
        self.assertEqual(e.settle_period({"A": 2}).money.variable_procurement_cost, 84)

    def test_clock_and_replay(self):
        e = fixture(8)
        with self.assertRaises(ValueError):
            e.begin_period(6)
        with self.assertRaises(RuntimeError):
            e.submit_orders({})
        e.begin_period(5)
        for fn in [
            lambda: e.begin_period(5),
            lambda: e.settle_period({"A": 1}),
            e.finalize,
        ]:
            with self.assertRaises(RuntimeError):
                fn()
        e.submit_orders({})
        for bad in ({}, {"A": 0, "B": 1}, {"A": -1}, {"A": 2.5}, {"A": float("nan")}):
            with self.assertRaises(ValueError):
                e.settle_period(bad)
        with self.assertRaises(RuntimeError):
            e.submit_orders({"A": 100})
        x = e.settle_period({"A": 2})
        with self.assertRaises(RuntimeError):
            e.settle_period({"A": 2})
        summary = e.finalize()
        summary.clear()
        self.assertEqual(e.finalize()["economic_profit"], 6)
        with self.assertRaises(RuntimeError):
            e.begin_period(6)
        e.reset()
        self.assertEqual(run(e, 2), x)

    def test_invalid_opening_and_terms(self):
        for params in (
            dict(stock=11, capacity=10),
            dict(debt=1),
            dict(lead_time=0),
            dict(lead_time=1.2),
            dict(stock=-1),
            dict(pipe=(Order("x", "A", 4, 4, 10, 10),)),
            dict(pipe=(Order("x", "A", 4, 5, 10, 11),)),
            dict(pipe=(Order("x", "A", 4, 5, 10, 10),) * 2),
        ):
            with self.assertRaises(ValueError):
                fixture(**params)
        for r in (-0.1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                Terminal(r)
        self.assertEqual(SimplifiedLotSizing((1, 2), 7, 4, 0).holding_cost, 0)

    def test_custom(self):
        s = custom(".", read_json("configs/custom_example.json"))
        e = Engine(Scenario.from_snapshot(s), BACK)
        self.assertEqual(e.get_state().position(e.keys), (42, 5))
        x = step(e, {}, dict(SYN_A=0, SYN_B=0))
        self.assertEqual(x.flows[1].fulfilled_old_backorders, 3)
        self.assertEqual(x.money.variable_procurement_cost, 0)
        self.assertIsNone(e.finalize()["micro_immediate_fill_rate"])

    def test_independent_audit_rejects_corruption(self):
        e = fixture(1, pipe=(Order("x", "A", 4, 5, 8, 8),))
        x = run(e, 7, 2)
        for bad in (
            replace(x, receipts=x.receipts * 2),
            replace(x, submitted=()),
            replace(x, flows=(replace(x.flows[0], closing_pipeline=1),)),
            replace(x, money=replace(x.money, fixed_order_cost=1)),
            replace(x, money=replace(x.money, economic_profit=0)),
        ):
            with self.assertRaises(AuditError):
                verify(
                    e.case.products,
                    bad.resource,
                    e.mode,
                    bad.opening,
                    bad.decision,
                    bad.closing,
                    bad.receipts,
                    bad.submitted,
                    bad.flows,
                    bad.money,
                )

    def test_kpis(self):
        ps = (Product("A", 2, 8), Product("B", 4, 6), Product("C", 3, 4))
        e = fixture((2, 4, 2), ps=ps, budget=0)
        step(e, {}, dict(A=4, B=1, C=0))
        k = e.finalize()
        self.assertEqual(k["micro_immediate_fill_rate"], 3 / 5)
        self.assertEqual(k["macro_immediate_fill_rate"], 0.75)
        self.assertEqual(k["macro_skus"], 2)
        self.assertEqual(k["sku_period_stockout_rate"], 1 / 3)
        self.assertEqual(k["inventory_turnover"], 8 / 18)
        self.assertAlmostEqual(k["annualized_turnover"], 52 * 8 / 18)
        self.assertEqual(k["days_of_inventory"], 7 * 18 / 8)
        self.assertIsNone(k["budget_utilization"])
        self.assertIsNone(k["deferred_receipt_rate"])

    def test_legacy_non_demand_regression(self):
        # Frozen commercial fields only. Never load the legacy demand path.
        cols = "sku_id selling_price_reference purchase_cost holding_cost backorder_cost fixed_order_cost lead_time unit_volume".split()
        legacy = pd.read_csv(
            "phase1/legacy_regression_only.csv",
            usecols=cols,
            float_precision="round_trip",
        )
        self.assertEqual(len(legacy), 12)
        for p in legacy.itertuples():
            self.assertEqual(p.purchase_cost, round(0.6 * p.selling_price_reference, 2))
            self.assertEqual(p.holding_cost, round(0.03 * p.purchase_cost, 3))
            self.assertEqual(p.fixed_order_cost, 40)
            self.assertEqual(
                p.backorder_cost, round(1.8 * p.selling_price_reference, 2)
            )
        r = pd.read_csv("phase1/legacy_resources.csv")
        self.assertTrue(
            r.purchasing_budget.eq(2058.96).all()
            and r.warehouse_capacity.eq(2155.35).all()
        )
