"""Read-only one-shot unsealing of M5 52-week Testing periods (Periods 226-277).

Guarantees:
1. All Phase 1 frozen hashes are verified via `load_frozen(root)` before unsealing.
2. Periods 1-225 rebuilt from raw M5 files match `phase1/selected_sales.parquet` bit-for-bit.
3. Testing online policies access ONLY closed periods `[t-24, t-1]` via `TestingHistory`
   and `src.decision_context.build_context` (zero future information leakage).
4. Frozen training-end product costs/prices/resources and warm-start opening inventory
   convention (1 week on-hand + 1 week pre-paid incoming pipeline) are preserved identically.
5. B6 Perfect Information Oracle accesses realized Testing demand strictly via `OracleContext`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import fields, number, require, validate_links, validate_sales
from src.freeze import load_frozen
from src.io import read_json
from src.m5 import calendar as build_m5_calendar
from src.simulation.accounting import Terminal
from src.simulation.offline_contracts import OracleContext
from src.simulation.state import BACK, LOST, Order, Resource, Scenario, State, check

TESTING_PERIODS: tuple[int, ...] = tuple(range(226, 278))  # 52 complete weeks


def _json_sha256(payload) -> str:
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class TestingHistory:
    """Read-only History interface for authorized Phase 9 Testing evaluation (Periods 226-277).

    Strictly enforces causal boundary `period_id < t` for every online query at decision
    boundary `t`, compatible with frozen `src.decision_context.build_context`.
    """

    def __init__(
        self,
        sales: pd.DataFrame,
        keys: list[str],
        store: str,
        cut: int = 199,
        limit: int = 277,
        max_price_age: int = 4,
    ) -> None:
        self.cut = int(cut)
        self.keys = sorted(keys)
        self.store = str(store)
        self.limit = int(limit)
        self.age = int(max_price_age)
        self._data = sales.sort_values(["sku_id", "period_id"]).reset_index(drop=True)
        # Fast indexed lookup for demand revelation after order commit
        self._by_period: dict[int, pd.DataFrame] = {
            int(p): grp.sort_values("sku_id").reset_index(drop=True)
            for p, grp in self._data.groupby("period_id", sort=True)
        }

    def _past(self, t: int) -> pd.DataFrame:
        require(
            isinstance(t, (int, np.integer)) and self.cut < t <= self.limit,
            f"decision period {t} outside authorized causal range ({self.cut}, {self.limit}]",
        )
        x = self._data.loc[self._data.period_id < t]
        x = x[(x.store_id == self.store) & (x.sku_id.isin(self.keys))].sort_values(
            ["sku_id", "period_id"]
        )
        if "split" in x.columns:
            require(
                x.split.isin(["training", "validation", "testing"]).all(),
                "excluded residual period leaked into history",
            )
        require(set(x.sku_id) == set(self.keys), "missing historical SKU records")
        return x.copy()

    def get_sales_history(self, t: int, window: int | None = None) -> pd.DataFrame:
        x = self._past(t)
        if window is not None:
            require(isinstance(window, int) and window > 0, "window must be positive int")
            x = x.loc[x.period_id >= t - window].copy()
        g = x.groupby("sku_id").period_id
        x["as_of_period"] = int(t)
        x["latest_source_period"] = g.transform("max")
        x["window_start"] = g.transform("min")
        x["window_end"] = int(t) - 1
        x["observation_count"] = g.transform("size")
        x["estimation_method"] = "closed_periods"
        return x.reset_index(drop=True)

    def load_period_rows(self, period: int) -> pd.DataFrame:
        """Read exact realized rows for a single period (for post-commit demand reveal or B6)."""
        t = int(period)
        require(t in self._by_period, f"missing sales for period {t}")
        one = self._by_period[t]
        require(
            len(one) == len(self.keys) and one.period_id.eq(t).all(),
            f"incomplete SKU records for period {t}",
        )
        return one.copy()

    def reveal_testing_demand(self, period: int) -> dict[str, int]:
        """Reveal realized Testing period demand strictly for t in [226, 277]."""
        t = int(period)
        check(t in TESTING_PERIODS, f"period {t} outside 52-week Testing range (226-277)")
        one = self.load_period_rows(t)
        check(one.split.eq("testing").all(), f"period {t} is not tagged testing")
        return {str(r.sku_id): int(r.observed_sales) for r in one.itertuples()}


@dataclass(frozen=True, slots=True)
class UnsealedTestingBundle:
    """Complete read-only bundle for Phase 9 52-week Testing evaluation."""

    case_val: Scenario
    case_test: Scenario
    val_history: object
    test_history: TestingHistory
    full_sales: pd.DataFrame
    calendar_weeks: pd.DataFrame
    audit_summary: dict[str, object]


def _load_full_12sku_m5_weekly(
    root: Path,
    cfg: dict,
    sku_ids: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read raw M5 CSVs read-only for the 12 frozen CA_1 SKUs across all 277 complete weeks."""
    paths = {k: root / v for k, v in cfg["paths"].items()}
    cal_days, weeks = build_m5_calendar(paths["calendar"], paths["sales"], cfg["split"])

    # Strictly include training (1-199), validation (200-225), and testing (226-277); exclude 278
    allowed = weeks[weeks.split.isin(["training", "validation", "testing"])].copy()
    check(len(allowed) == 277, f"expected 277 complete weeks, got {len(allowed)}")
    check(
        allowed[allowed.split == "testing"].period_id.tolist() == list(TESTING_PERIODS),
        "testing period calendar mismatch",
    )

    use_days = cal_days[cal_days.period_id.isin(allowed.period_id)].d.tolist()
    check(len(use_days) == 277 * 7, "expected 1939 daily columns for 277 complete weeks")

    sku_set = set(sku_ids)
    frames: list[pd.DataFrame] = []
    usecols = ["store_id", "item_id", "cat_id"] + use_days
    for chunk in pd.read_csv(paths["sales"], usecols=usecols, chunksize=2000):
        sel = chunk[(chunk.store_id == cfg["store"]) & (chunk.item_id.isin(sku_set))]
        if len(sel):
            mat = sel[use_days].to_numpy()
            require(
                np.issubdtype(mat.dtype, np.integer) and (mat >= 0).all(),
                "M5 daily sales must be non-negative integers",
            )
            weekly = mat.reshape(len(sel), 277, 7).sum(axis=2)
            df = pd.DataFrame(weekly, columns=allowed.period_id.tolist())
            df["sku_id"] = sel.item_id.values
            df["category"] = sel.cat_id.values
            frames.append(df)

    check(bool(frames), "failed to locate frozen 12 SKUs in raw M5 sales")
    wide = pd.concat(frames, ignore_index=True)
    check(set(wide.sku_id) == sku_set and len(wide) == len(sku_ids), "incomplete 12-SKU extract")

    long_df = wide.melt(
        id_vars=["sku_id", "category"],
        var_name="period_id",
        value_name="observed_sales",
    )
    long_df["period_id"] = long_df["period_id"].astype(int)
    long_df = long_df.merge(
        allowed[["period_id", "wm_yr_wk", "start", "end", "split"]],
        on="period_id",
        validate="m:1",
    )

    prices = pd.read_csv(
        paths["prices"], dtype={"item_id": str, "store_id": str}
    )
    pk = ["store_id", "item_id", "wm_yr_wk"]
    fields(prices, pk + ["sell_price"], pk, "sell_prices")
    number(prices, ["sell_price"], positive=True)
    vis_prices = prices.loc[
        (prices.store_id == cfg["store"])
        & (prices.item_id.isin(sku_set))
        & (prices.wm_yr_wk.isin(allowed.wm_yr_wk))
    ]
    long_df = long_df.merge(
        vis_prices.rename(
            columns={"item_id": "sku_id", "sell_price": "selling_price"}
        ).drop(columns="store_id"),
        on=["sku_id", "wm_yr_wk"],
        how="left",
        validate="1:1",
    )
    long_df = long_df.rename(columns={"start": "date", "end": "period_end"}).assign(
        store_id=cfg["store"], source="M5", quantity_unit="item"
    )
    for k in ("availability_flag", "stockout_flag"):
        long_df[k] = pd.Series(pd.NA, index=long_df.index, dtype="boolean")
    long_df["price_record"] = np.where(long_df.selling_price.isna(), "missing", "observed")
    long_df["zero_sales"] = long_df.observed_sales.eq(0)

    long_df = long_df.sort_values(["sku_id", "period_id"]).reset_index(drop=True)
    return validate_sales(long_df), weeks


def build_testing_scenario(case_val: Scenario) -> Scenario:
    """Build 52-week Testing Scenario (Periods 226-277) with identical frozen params & warm start.

    Preserves:
    - Exact frozen training-end Product master (no re-estimation on Testing).
    - Exact frozen weekly budget ($3,470.121875) and warehouse capacity (7,788.5) across 52 weeks.
    - Exact warm-start opening convention: pre-receipt on_hand (2,602) + pre-paid incoming
      pipeline arriving at t=226 (2,602, ordered at t=225), yielding identical post-receipt
      opening stock (5,204 units, 2,584.5 free slots).
    """
    t0 = TESTING_PERIODS[0]
    base_res = case_val.resources[0]
    test_resources = tuple(
        Resource(
            period_id=t,
            purchasing_budget=base_res.purchasing_budget,
            warehouse_capacity=base_res.warehouse_capacity,
        )
        for t in TESTING_PERIODS
    )
    test_pipeline = tuple(
        Order(
            order_id=f"warm-{o.sku_id}-{t0}",
            sku_id=o.sku_id,
            order_period=t0 - (o.arrival_period - o.order_period),
            arrival_period=t0,
            order_quantity=o.order_quantity,
            remaining_quantity=o.remaining_quantity,
        )
        for o in case_val.initial.pipeline
    )
    test_initial = State(
        period=t0,
        on_hand=case_val.initial.on_hand,
        backorders=case_val.initial.backorders,
        pipeline=test_pipeline,
    )
    return Scenario(
        store_id=case_val.store_id,
        products=case_val.products,
        resources=test_resources,
        initial=test_initial,
        quantity_unit=case_val.quantity_unit,
        currency=case_val.currency,
        capacity_unit=case_val.capacity_unit,
        time_unit=case_val.time_unit,
    )


def load_unsealed_testing_bundle(root: Path | str) -> UnsealedTestingBundle:
    """Verify frozen Phase 1 inputs and construct the read-only 52-week Testing bundle."""
    root_path = Path(root)
    snap, val_history = load_frozen(root_path)
    case_val = Scenario.from_snapshot(snap)
    cfg = read_json(root_path / "configs/benchmark.json")

    full_sales, weeks = _load_full_12sku_m5_weekly(root_path, cfg, case_val.keys)
    validate_links(full_sales, snap.products, cfg["store"])

    # Bit-for-bit verification that Periods 1-225 match frozen selected_sales.parquet
    frozen_dev = pd.read_parquet(root_path / "phase1/selected_sales.parquet").sort_values(
        ["sku_id", "period_id"]
    ).reset_index(drop=True)
    rebuilt_dev = full_sales[full_sales.period_id <= 225].sort_values(
        ["sku_id", "period_id"]
    ).reset_index(drop=True)
    check(len(frozen_dev) == len(rebuilt_dev), "1-225 row count mismatch")
    check(
        frozen_dev.sku_id.equals(rebuilt_dev.sku_id)
        and frozen_dev.period_id.equals(rebuilt_dev.period_id)
        and frozen_dev.observed_sales.equals(rebuilt_dev.observed_sales),
        "1-225 observed_sales mismatch vs frozen parquet",
    )
    check(
        np.allclose(
            frozen_dev.selling_price.fillna(-1.0).to_numpy(),
            rebuilt_dev.selling_price.fillna(-1.0).to_numpy(),
            atol=0.0,
            rtol=0.0,
        ),
        "1-225 selling_price mismatch vs frozen parquet",
    )

    test_rows = full_sales[full_sales.period_id.isin(TESTING_PERIODS)]
    check(len(test_rows) == 12 * 52, f"expected 624 testing rows, got {len(test_rows)}")
    check(test_rows.split.eq("testing").all(), "testing rows split mismatch")
    check(test_rows.selling_price.notna().all(), "missing selling_price in testing period")

    test_history = TestingHistory(
        sales=full_sales,
        keys=list(case_val.keys),
        store=case_val.store_id,
        cut=199,
        limit=277,
        max_price_age=int(cfg["selection"]["max_price_age"]),
    )
    case_test = build_testing_scenario(case_val)

    val_rows = full_sales[full_sales.period_id.isin(range(200, 226))]
    val_weekly_total = val_rows.groupby("period_id").observed_sales.sum()
    test_weekly_total = test_rows.groupby("period_id").observed_sales.sum()
    audit_summary = dict(
        store_id=case_test.store_id,
        n_skus=len(case_test.keys),
        testing_periods_start=int(TESTING_PERIODS[0]),
        testing_periods_end=int(TESTING_PERIODS[-1]),
        testing_weeks=len(TESTING_PERIODS),
        testing_start_date=str(test_rows.date.min().date()),
        testing_end_date=str(test_rows.period_end.max().date()),
        dev_1_225_exact_match=True,
        testing_total_demand=int(test_rows.observed_sales.sum()),
        testing_mean_weekly_demand=float(test_weekly_total.mean()),
        testing_std_weekly_demand=float(test_weekly_total.std(ddof=1)),
        testing_min_weekly_demand=int(test_weekly_total.min()),
        testing_max_weekly_demand=int(test_weekly_total.max()),
        validation_total_demand=int(val_rows.observed_sales.sum()),
        validation_mean_weekly_demand=float(val_weekly_total.mean()),
        validation_std_weekly_demand=float(val_weekly_total.std(ddof=1)),
        testing_zero_sales_rows=int(test_rows.observed_sales.eq(0).sum()),
        testing_missing_price_rows=int(test_rows.selling_price.isna().sum()),
        testing_opening_sha256=_json_sha256(asdict(case_test.initial)),
    )
    return UnsealedTestingBundle(
        case_val=case_val,
        case_test=case_test,
        val_history=val_history,
        test_history=test_history,
        full_sales=full_sales,
        calendar_weeks=weeks,
        audit_summary=audit_summary,
    )


def build_testing_oracle_context(
    case_test: Scenario,
    test_history: TestingHistory,
    periods: tuple[int, ...] = TESTING_PERIODS,
    *,
    fulfillment_mode: str = LOST,
    terminal: Terminal = Terminal(),
) -> OracleContext:
    """Construct strict offline `OracleContext` for B6 on 52-week Testing (Periods 226-277)."""
    check(fulfillment_mode in (LOST, BACK), f"invalid fulfillment_mode: {fulfillment_mode}")
    periods_tuple = tuple(int(t) for t in periods)
    check(
        periods_tuple[0] == case_test.initial.period
        and periods_tuple == tuple(range(periods_tuple[0], periods_tuple[0] + len(periods_tuple))),
        "testing oracle periods mismatch scenario",
    )

    sku_ids = case_test.keys
    demands_by_period: list[tuple[int, ...]] = []
    prices_by_period: list[tuple[float, ...]] = []
    for t in periods_tuple:
        one = test_history.load_period_rows(t)
        check(one.split.eq("testing").all(), f"oracle period {t} not in testing split")
        s_map = dict(zip(one.sku_id, one.observed_sales, strict=True))
        p_map = dict(zip(one.sku_id, one.selling_price, strict=True))
        demands_by_period.append(tuple(int(s_map[k]) for k in sku_ids))
        prices_by_period.append(tuple(float(p_map[k]) for k in sku_ids))

    res_slice = case_test.resources[: len(periods_tuple)]
    return OracleContext(
        scenario_hash=_json_sha256(
            dict(
                store_id=case_test.store_id,
                products=[asdict(p) for p in case_test.products],
                resources=[asdict(r) for r in res_slice],
                initial=asdict(case_test.initial),
            )
        ),
        objective_hash=_json_sha256(
            dict(
                benchmark="B6_PERFECT_INFORMATION_ORACLE_TESTING_52W",
                fulfillment_mode=fulfillment_mode,
                offline_hindsight_only=True,
            )
        ),
        initial_state_hash=_json_sha256(asdict(case_test.initial)),
        terminal_rule_hash=_json_sha256(asdict(terminal)),
        sku_ids=sku_ids,
        periods=periods_tuple,
        realized_demand_by_period=tuple(demands_by_period),
        revealed_prices_by_period=tuple(prices_by_period),
    )
