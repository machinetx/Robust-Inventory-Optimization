"""Independent regression and property checks for the frozen data package."""

import unittest
from pathlib import Path
import tempfile
from dataclasses import replace
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pyarrow.parquet as pq
from src import contracts as ct
from src.history import History
from src.m5 import select_skus, calendar
from src.io import read_json, verify
from src.fresh import adapt, batches, as_frame
from src.freeze import load_frozen
from src.initial import initialize
from src.parameters import build_parameters, legacy, custom, scenarios
from src.validation import opening, inspect, require_opening

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "phase1"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


class Foundation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read_json(ROOT / "configs/benchmark.json")
        cls.old = read_json(ROOT / "configs/legacy.json")
        cls.example = read_json(ROOT / "configs/custom_example.json")
        cls.snap, cls.api = load_frozen(ROOT)
        cls.t = cls.snap.as_of_period
        cls.r = cls.snap.resources
        cls.periods = cls.r.period_id.tolist()
        cls.p = cls.snap.products
        cls.s = read("sku_selection")
        cls.h = pd.read_parquet(OUT / "selected_sales.parquet")
        cls.all = pd.read_parquet(OUT / "development_sales.parquet")
        cls.x = cls.api.build_decision_inputs(cls.t, cls.cfg["window"])

    def test_contract_shape_and_types(self):
        """A 销售主键、必要字段、类型、未知标志与 M5 整数量纲"""
        ct.validate_sales(self.h)
        for bad in [
            self.h.drop(columns="source"),
            pd.concat([self.h, self.h.iloc[:1]]),
            self.h.assign(observed_sales="3"),
            self.h.assign(observed_sales=1.25),
            self.h.assign(stockout_flag=False),
            self.h.assign(selling_price=-1),
            self.h.assign(date=self.h.date + pd.Timedelta(days=1)),
        ]:
            with (
                self.subTest(columns=len(bad.columns)),
                self.assertRaises(ct.ContractError),
            ):
                ct.validate_sales(bad)

    def test_contract_links_and_units(self):
        """A 商品资源单位、主外键与缺失成本拒绝"""
        for bad in [
            replace(self.snap, resources=self.r.assign(currency="EUR")),
            replace(self.snap, products=self.p.assign(capacity_unit="m3")),
            replace(self.snap, products=self.p.assign(time_unit="day")),
            replace(self.snap, products=self.p.assign(purchase_cost=np.nan)),
            replace(self.snap, products=self.p.assign(is_divisible=True)),
            replace(self.snap, inventory=self.snap.inventory.iloc[:-1]),
            replace(self.snap, pipeline=self.snap.pipeline.assign(sku_id="UNKNOWN")),
            replace(self.snap, resources=pd.concat([self.r, self.r.iloc[[0]]])),
        ]:
            with self.assertRaises(ct.ContractError):
                bad.checked()
        with self.assertRaises(ct.ContractError):
            ct.validate_links(self.h, self.p, "OTHER")

    def test_split_calendar(self):
        """B 独立逐日核对周码、无重叠、199/26/52 及残周隔离"""
        w = read("time_split_manifest")
        self.assertEqual(
            w.groupby("split", sort=False).size().tolist(), [199, 26, 52, 1]
        )
        c = pd.read_csv(
            ROOT / self.cfg["paths"]["calendar"], parse_dates=["date"]
        ).iloc[:1941]
        self.assertEqual(
            c.date.tolist(), list(pd.date_range("2011-01-29", "2016-05-22"))
        )
        self.assertTrue(c.d.is_unique)
        self.assertEqual(w.complete.sum(), 277)
        self.assertTrue(w.wm_yr_wk.is_unique)
        for row in w.itertuples():
            dates = c[c.wm_yr_wk == row.wm_yr_wk].date
            self.assertEqual(len(dates), 7 if row.complete else 2)
            self.assertEqual(dates.min(), pd.Timestamp(row.start))
            self.assertEqual(dates.max(), pd.Timestamp(row.end))
            self.assertEqual(dates.min().weekday(), 5)
            self.assertEqual(dates.max().weekday(), 4 if row.complete else 6)
        self.assertEqual(
            w.groupby("split", sort=False).end.last().tolist(),
            ["2014-11-21", "2015-05-22", "2016-05-20", "2016-05-22"],
        )
        self.assertEqual(self.all.period_id.max(), 225)
        self.assertFalse(self.all.duplicated(["store_id", "sku_id", "period_id"]).any())
        self.assertTrue(w.loc[w.period_id > 225, "locked"].all())

    def test_bad_calendar(self):
        """B 注入重复日、断档、错周码后拒绝处理"""
        c = pd.read_csv(ROOT / self.cfg["paths"]["calendar"])
        with tempfile.TemporaryDirectory(dir=OUT) as dest:
            fn = Path(dest) / "bad.csv"
            for k, v in [
                ("date", c.date.iloc[1]),
                ("date", "2010-12-01"),
                ("wm_yr_wk", 0),
            ]:
                bad = c.copy()
                bad.loc[0, k] = v
                bad.to_csv(fn, index=False)
                with self.assertRaises(ct.ContractError):
                    calendar(fn, ROOT / self.cfg["paths"]["sales"], self.cfg["split"])

    def test_train_reconstruction(self):
        """B 从原始训练日列独立还原全店周销量和价格键"""
        days = ["d_" + str(i + 1) for i in range(199 * 7)]
        raw = pd.read_csv(
            ROOT / self.cfg["paths"]["sales"], usecols=["store_id", "item_id"] + days
        )
        a = (
            raw[raw.store_id == self.cfg["store"]]
            .set_index("item_id")
            .sort_index()[days]
        )
        b = self.all[self.all.period_id < self.t].pivot(
            index="sku_id", columns="period_id", values="observed_sales"
        )
        self.assertEqual(a.index.tolist(), b.index.tolist())
        np.testing.assert_array_equal(
            a.to_numpy().reshape(len(a), 199, 7).sum(axis=2), b.to_numpy()
        )
        refs = (
            self.all[self.all.period_id < self.t]
            .set_index(["sku_id", "wm_yr_wk"])
            .selling_price
        )
        prices = []
        for x in pd.read_csv(ROOT / self.cfg["paths"]["prices"], chunksize=300000):
            prices.append(
                x[
                    (x.store_id == self.cfg["store"])
                    & x.wm_yr_wk.isin(refs.index.levels[1])
                ]
            )
        actual = pd.concat(prices).set_index(["item_id", "wm_yr_wk"]).sell_price
        np.testing.assert_allclose(
            actual.reindex(refs.index).values,
            refs.values,
            rtol=0,
            atol=0,
            equal_nan=True,
        )

    def test_selection_options(self):
        """C 筛选门槛、稳定同分排序、种子、白名单和扩容"""
        opts = self.cfg["selection"]

        def choose(rows, **changes):
            a = select_skus(rows, self.cfg["store"], self.t - 1, opts | changes)
            return a[a.selected].sku_id.tolist()

        self.assertEqual(choose(self.all), self.s[self.s.selected].sku_id.tolist())
        self.assertEqual(
            choose(self.h.assign(observed_sales=1)), sorted(self.h.sku_id.unique())
        )
        self.assertEqual(
            choose(self.h, method="random", count=4),
            choose(self.h.iloc[::-1], method="random", count=4),
        )
        self.assertEqual(
            choose(self.h, count=1, whitelist=[self.p.sku_id.iat[0]]),
            [self.p.sku_id.iat[0]],
        )
        for k in [12, 50, 100]:
            self.assertEqual(len(choose(self.all, count=k)), k)
        self.assertTrue(
            read("scale_checks").requested.eq(read("scale_checks").returned).all()
        )
        for change in [
            dict(min_history=500),
            dict(min_nonzero=500),
            dict(min_active=1.1),
            dict(min_price=1.1),
        ]:
            with self.assertRaises(ct.ContractError):
                choose(self.h, **change)
        with self.assertRaises(ct.ContractError):
            select_skus(self.all, self.cfg["store"], self.t, opts)

    def test_future_shocks(self):
        """C 当前期、未来验证期、合成测试期销量及价格扰动不改变选品、统计或冻结资源"""
        opts = self.cfg["selection"]
        test = read("time_split_manifest").query("split=='testing'")
        # Synthetic rows only, using the time index and development keys, never raw test values.
        shell = (
            self.all[self.all.period_id == 1][
                ["store_id", "sku_id", "source", "category"]
            ]
            .merge(test[["period_id", "start"]], how="cross")
            .assign(observed_sales=0, selling_price=1.0)
        )
        shell["date"] = pd.to_datetime(shell.start)
        shell = shell.drop(columns="start")
        f = pd.concat([self.all, shell], ignore_index=True)
        for periods, field in [
            (f.period_id >= 226, "observed_sales"),
            (f.period_id >= self.t, "selling_price"),
            (f.period_id >= self.t, "observed_sales"),
            (f.period_id >= 226, "selling_price"),
        ]:
            changed = f.copy()
            changed.loc[periods, field] = 10**7
            changed.loc[periods & changed.sku_id.eq(self.p.sku_id.iloc[0]), field] = 1
            s = select_skus(changed, self.cfg["store"], self.t - 1, opts)
            assert_frame_equal(s, self.s, check_dtype=False)
            api = History(changed, s, max(self.periods), opts["max_price_age"])
            x = api.build_decision_inputs(self.t, self.cfg["window"])
            assert_frame_equal(x, self.x)
            p, r = build_parameters(self.cfg, x, s, self.periods)
            assert_frame_equal(p, self.p)
            assert_frame_equal(r, self.r)
            z = initialize(self.cfg, p, r)
            assert_frame_equal(z.inventory, self.snap.inventory)
            assert_frame_equal(z.pipeline, self.snap.pipeline)

    def test_clock_guards(self):
        """C 禁止提前使用冻结商品集、在决策时读取当期、重新冻结资源或进入测试"""
        for t in [self.t - 1, max(self.periods) + 1]:
            with self.assertRaises(ct.ContractError):
                self.api.get_sales_history(t)
        for t in [self.t, self.t + 7, max(self.periods)]:
            h = self.api.get_sales_history(t, 8)
            self.assertEqual((h.period_id.min(), h.period_id.max()), (t - 8, t - 1))
            self.assertTrue(h.observation_count.eq(8).all())
        x = self.api.build_decision_inputs(self.t + 1, 24)
        with self.assertRaises(ct.ContractError):
            build_parameters(self.cfg, x, self.s, self.periods)

    def test_prices(self):
        """C 价格只向前延用，年龄、过期、缺价和跨商品隔离"""
        h = self.h.copy()
        sku = self.p.sku_id.iat[0]
        mask = h.sku_id.eq(sku)
        for n, status in [
            (1, "observed"),
            (3, "carried"),
            (6, "stale"),
            (201, "missing"),
        ]:
            h.loc[mask & (h.period_id > self.t - n), "selling_price"] = np.nan
            api = History(h, self.s, max(self.periods), 4)
            q = api.get_reference_prices(self.t).set_index("sku_id")
            self.assertEqual(q.at[sku, "price_status"], status)
            if n < 201:
                self.assertEqual(q.at[sku, "price_age_periods"], n)
            self.assertEqual(pd.isna(q.at[sku, "selling_price_reference"]), n > 4)
            self.assertTrue(q.drop(sku).price_status.eq("observed").all())

    def test_statistics(self):
        """C 全历史与四种窗口，样本标准差、均绝差、分位数、零均值和不足历史"""
        sku = self.p.sku_id.iat[0]
        h = self.h[(self.h.sku_id == sku) & (self.h.period_id < self.t)]
        for w in (8, 16, 24, 52):
            v = self.api.build_decision_inputs(self.t, w).set_index("sku_id").loc[sku]
            y = h.observed_sales.to_numpy()[-w:]
            np.testing.assert_allclose(
                [
                    v.historical_mean,
                    v.rolling_mean,
                    v.rolling_std,
                    v.mean_absolute_deviation,
                    v.coefficient_of_variation,
                    v.zero_frequency,
                    v.q10,
                    v.q50,
                    v.q90,
                ],
                [
                    h.observed_sales.mean(),
                    np.mean(y),
                    np.std(y, ddof=1),
                    np.mean(abs(y - y.mean())),
                    np.std(y, ddof=1) / y.mean(),
                    np.mean(y == 0),
                    *np.quantile(y, [0.1, 0.5, 0.9]),
                ],
            )
        zero = History(self.h.assign(observed_sales=0), self.s, max(self.periods), 4)
        q = zero.estimate_demand_parameters(self.t, 8)
        self.assertTrue(
            q.coefficient_of_variation.isna().all() and q.zero_frequency.eq(1).all()
        )
        short = zero.estimate_demand_parameters(self.t, 300)
        self.assertTrue(
            short.rolling_mean.isna().all()
            and short.status.eq("insufficient_history").all()
        )

    def test_economics(self):
        """D 进价、年周换算、延期和失销、MOQ、参考采购额、冻结预算和仓容"""
        p = self.p
        self.assertTrue(
            p.lead_time.eq(1).all()
            and p.backorder_cost.eq(0.25).all()
            and p.lost_sales_penalty.eq(0).all()
        )
        np.testing.assert_allclose(p.purchase_cost, p.selling_price_reference * 0.75)
        np.testing.assert_allclose(p.holding_cost * 52, p.purchase_cost * 0.25)
        np.testing.assert_allclose(
            p.fixed_order_cost, 0.10 * p.purchase_cost * p.reference_weekly_demand
        )
        np.testing.assert_array_equal(
            p.minimum_order_quantity,
            np.maximum(1, np.ceil(0.25 * p.reference_weekly_demand)),
        )
        need = p.purchase_cost @ p.reference_weekly_demand
        self.assertAlmostEqual(need, 3154.65625)
        np.testing.assert_allclose(self.r.purchasing_budget, need * 1.10)
        np.testing.assert_allclose(
            self.r.warehouse_capacity, 3 * (p.unit_volume @ p.reference_weekly_demand)
        )
        self.assertAlmostEqual(self.r.warehouse_capacity.iloc[0], 7788.5)

    def test_generation_options(self):
        """D 固定金额、固定件数、包装、单品交期和额外流失系数"""
        key = self.p.sku_id.iloc[0]
        cfg = self.cfg | dict(
            fixed_mode="fixed_currency_amount",
            fixed_currency_amount=11,
            moq_mode="fixed",
            fixed_moq=13,
            order_multiple=6,
            extra_loss_factor=0.1,
            sku_overrides={key: {"lead_time": 3, "moq_mode": "pack"}},
        )
        p, r = build_parameters(cfg, self.x, self.s, self.periods)
        self.assertTrue(
            p.fixed_order_cost.eq(11).all()
            and p.minimum_feasible_order.iloc[1:].eq(18).all()
        )
        self.assertEqual(p.minimum_feasible_order.iloc[0], 6)
        self.assertEqual(p.lead_time.iloc[0], 3)
        np.testing.assert_allclose(p.lost_sales_penalty, p.unit_margin * 0.1)
        for k, v in [
            ("lead_time", 0),
            ("order_multiple", 0),
            ("gross_margin", 1),
            ("moq_ratio", -0.1),
        ]:
            with self.assertRaises(ct.ContractError):
                build_parameters(self.cfg | {k: v}, self.x, self.s, self.periods)

    def test_scenarios(self):
        """D 42 条单因素配置，双预算语义，明确区分紧预算与开场不可行"""
        cat = read_json(ROOT / "configs/scenarios.json")
        table = read("scenario_catalog").set_index("scenario_id")
        self.assertEqual(len(table), 42)
        self.assertEqual(table.index.nunique(), 42)
        seen = set()
        for key, name, value, cfg, p, r in scenarios(
            self.cfg, cat, self.x, self.s, self.periods
        ):
            seen.add(key)
            self.assertTrue(
                {k for k in cfg if cfg[k] != self.cfg[k]}
                <= {name, "mode", "budget_mode"}
            )
            if cfg["budget_mode"] == "absolute":
                self.assertAlmostEqual(
                    r.purchasing_budget.iloc[0], self.r.purchasing_budget.iloc[0]
                )
            else:
                self.assertAlmostEqual(
                    r.purchasing_budget.iloc[0],
                    cfg["beta"] * (p.purchase_cost @ p.reference_weekly_demand),
                )
            self.assertTrue((p.minimum_feasible_order % p.order_multiple == 0).all())
            if name == "moq_ratio" and value == 0:
                self.assertTrue(p.minimum_order_quantity.eq(0).all())
            if name == "capacity_weeks" and value <= 2:
                with self.assertRaises(ct.ContractError):
                    initialize(cfg, p, r)
                self.assertFalse(table.at[key, "opening_feasible"])
            else:
                z = initialize(cfg, p, r)
                self.assertTrue(table.at[key, "opening_feasible"])
                if name == "beta" and value < 1:
                    checks = inspect(
                        "scenario", p, r, z.inventory, z.pipeline
                    ).set_index("check")
                    self.assertEqual(checks.at["coverage", "result"], "WARN")
        self.assertEqual(seen, set(table.index))

    def test_trace_and_determinism(self):
        """D 参数来源登记与相同配置逐值重复性"""
        reg = read("parameter_registry")
        self.assertEqual(
            set(reg["mode"]), {"legacy", "benchmark", "scenario", "custom"}
        )
        self.assertFalse(
            reg[
                [
                    "parameter_name",
                    "unit",
                    "source_file",
                    "calculation_formula",
                    "evidence_level",
                ]
            ]
            .isna()
            .any()
            .any()
        )
        for path in reg.source_file.unique():
            self.assertTrue((ROOT / path).is_file())
        for _ in range(2):
            p, r = build_parameters(self.cfg, self.x, self.s, self.periods)
            assert_frame_equal(p, self.p)
            assert_frame_equal(r, self.r)

    def test_custom(self):
        """D 企业样例按文件直接覆盖，不接受缺失关键参数"""
        z = custom(ROOT, self.example)
        x = z.products.set_index("sku_id").loc["SYN_A"]
        self.assertEqual(
            (x.purchase_cost, x.fixed_order_cost, x.holding_cost, x.backorder_cost),
            (4, 13, 0.025, 0.80),
        )
        self.assertEqual(
            (z.store_id, z.resources.purchasing_budget.tolist()),
            ("SYNTH_DEMO", [320, 310]),
        )
        with tempfile.TemporaryDirectory(dir=OUT) as d:
            fn = Path(d) / "bad.csv"
            z.products.drop(columns="holding_cost").to_csv(fn, index=False)
            with self.assertRaises(ct.ContractError):
                custom(ROOT, self.example | {"products": str(fn)})

    def test_opening(self):
        """E 暖启动和冷启动，期初管道、库存位置和收货容量"""
        self.assertEqual(opening(self.snap), (2602, 2602, 7788.5))
        self.assertEqual(self.snap.inventory.inventory_position.sum(), 5204)
        cold = initialize(
            self.cfg | {"initialization": {"mode": "cold", "on_hand_weeks": 0.5}},
            self.p,
            self.r,
        )
        self.assertTrue(cold.pipeline.empty and cold.inventory.in_transit.eq(0).all())
        np.testing.assert_array_equal(
            cold.inventory.on_hand, np.ceil(self.p.reference_weekly_demand * 0.5)
        )
        z = custom(ROOT, self.example)
        self.assertEqual(z.inventory.inventory_position.tolist(), [42, 5])
        self.assertEqual(
            z.pipeline[z.pipeline.sku_id == "SYN_A"].arrival_period.nunique(), 2
        )

    def test_illegal_opening(self):
        """E 非法库存、矛盾派生值、余量、订单号、到货期、超容必须拒绝"""
        z = self.snap
        for col, v in [
            ("on_hand", -1),
            ("backorders", -0.5),
            ("inventory_position", 100),
            ("in_transit", -1),
            ("as_of_period", 0),
        ]:
            with self.assertRaises(ct.ContractError):
                replace(z, inventory=z.inventory.assign(**{col: v})).checked()
        for col, v in [
            ("order_id", "x"),
            ("arrival_period", self.t - 1),
            ("order_period", self.t),
            ("remaining_quantity", 999999),
            ("order_quantity", 0.5),
        ]:
            with self.assertRaises(ct.ContractError):
                replace(z, pipeline=z.pipeline.assign(**{col: v})).checked()
        with self.assertRaises(ct.ContractError):
            require_opening(
                replace(z, resources=z.resources.assign(warehouse_capacity=3000))
            )

    def test_fresh(self):
        """F Fresh 全量审计、保留小时与协变量、封闭日期过滤、连续单位隔离"""
        audit = read("fresh_checks")
        self.assertEqual(audit.rows.tolist(), [4500000, 350000])
        self.assertTrue(
            audit[["bad_sales", "bad_count", "duplicates"]].eq(0).all().all()
        )
        self.assertEqual(
            pd.Timestamp(audit.end[0]) + pd.Timedelta(days=1),
            pd.Timestamp(audit.start[1]),
        )
        origin = audit.start[0]
        path = ROOT / self.cfg["paths"]["fresh_train"]
        raw = next(pq.ParquetFile(path).iter_batches(5000))
        a = adapt(raw, origin, 15)
        self.assertTrue(set(raw.schema.names) <= set(a.column_names))
        self.assertTrue(len(a) > 0 and a["period_id"].to_numpy().max() < 15)
        self.assertTrue((a["observed_sales"].to_numpy() % 1 != 0).any())
        self.assertEqual(a["selling_price"].null_count, len(a))
        self.assertEqual(set(a["quantity_unit"].to_pylist()), {"scaled_sales_unit"})
        self.assertTrue(as_frame(a).availability_flag.isna().all())
        self.assertFalse(
            any(
                len(x)
                for x in batches(ROOT / self.cfg["paths"]["fresh_eval"], origin, 91)
            )
        )
        with self.assertRaises(ct.ContractError):
            ct.validate_sales(
                pd.concat(
                    [
                        self.h,
                        self.h.assign(
                            source="FreshRetailNet", quantity_unit="scaled_sales_unit"
                        ),
                    ]
                )
            )

    def test_legacy(self):
        """G 复算 Legacy 全商品参数、偏差、库存、预算、容量与回归隔离"""
        p, r = legacy(ROOT, self.old)
        base = read_json(ROOT / self.old["snapshot"])
        ref = pd.DataFrame(base["records"]).groupby("item_id").first()
        self.assertEqual(p.sku_id.tolist(), base["skus"])
        for row in p.itertuples():
            old = base["sku_params"][row.sku_id]
            for k, field in dict(
                unit_cost="purchase_cost",
                unit_vol="unit_volume",
                moq="minimum_order_quantity",
                holding_cost="holding_cost",
                shortage_cost="backorder_cost",
                fixed_order_cost="fixed_order_cost",
                lead_time="lead_time",
            ).items():
                self.assertEqual(old[k], getattr(row, field))
            self.assertEqual(row.demand_deviation, ref.at[row.sku_id, "d_hat"])
            self.assertEqual(row.on_hand, ref.at[row.sku_id, "d_bar"])
        self.assertTrue(
            r.purchasing_budget.eq(base["budget_limit"]).all()
            and r.warehouse_capacity.eq(base["capacity_limit"]).all()
        )
        with self.assertRaises(ct.ContractError):
            ct.validate_products(p)
        with self.assertRaises(ct.ContractError):
            build_parameters(self.old, self.x, self.s, self.periods)
        self.assertFalse(
            any(
                "legacy" in k
                for k in read_json(OUT / "phase2_input_manifest.json")["input_sha256"]
            )
        )

    def test_integrity(self):
        """G 原始 233 文件及 Phase 0 快照逐项 SHA-256 校验"""
        self.assertEqual(len(pd.read_csv(ROOT / "phase0/original_manifest.csv")), 233)
        self.assertEqual(verify(ROOT, ROOT / "phase0/original_manifest.csv"), [])
        self.assertEqual(verify(ROOT, OUT / "phase0_snapshot.csv"), [])
        self.assertEqual(
            set(read("phase0_snapshot").path),
            {
                p.relative_to(ROOT).as_posix()
                for p in (ROOT / "phase0").rglob("*")
                if p.is_file()
            },
        )
