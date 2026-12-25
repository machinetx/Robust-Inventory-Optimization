"""Validated pandas contracts for one store per business snapshot."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from pandas.api import types as types

SALES = "date period_id store_id sku_id observed_sales selling_price availability_flag stockout_flag source quantity_unit".split()
UNITS = "currency capacity_unit time_unit".split()
PRODUCT = (
    "sku_id category purchase_cost selling_price_reference holding_cost backorder_cost "
    "lost_sales_penalty fixed_order_cost minimum_order_quantity order_multiple lead_time "
    "unit_volume quantity_unit is_divisible"
).split() + UNITS
RESOURCE = "period_id purchasing_budget warehouse_capacity".split() + UNITS
STATE = "sku_id on_hand backorders as_of_period quantity_unit".split()
PIPE = "order_id sku_id order_period arrival_period order_quantity remaining_quantity quantity_unit".split()


class ContractError(ValueError):
    """Actionable data/configuration error."""


def require(ok, msg):
    if not ok:
        raise ContractError(msg)


def fields(frame, columns, key, name, optional=()):
    require(frame.columns.is_unique, f"{name}: 重复字段")
    missing = set(columns) - set(frame)
    require(not missing, f"{name}: 缺字段 {sorted(missing)}")
    for k in columns:
        if k not in optional:
            require(not frame[k].isna().any(), f"{name}.{k}: 禁止空值")
    require(not frame.duplicated(key).any(), f"{name}: 重复主键 {key}")


def strings(df, cols):
    for c in cols:
        require(
            df[c].map(lambda v: isinstance(v, str) and bool(v.strip())).all(),
            f"{c}: 需要非空字符串",
        )


def number(df, cols, *, positive=False, integral=False):
    for c in cols:
        s = df[c]
        if not len(s):
            continue
        require(
            types.is_numeric_dtype(s)
            and not types.is_bool_dtype(s)
            and not s.isna().any()
            and np.isfinite(s).all(),
            f"{c}: 需要有限数值",
        )
        require((s > 0 if positive else s >= 0).all(), f"{c}: 超出允许范围")
        if integral:
            require(s.mod(1).eq(0).all(), f"{c}: 需要整数")


def validate_sales(x):
    require(len(x) > 0, "HistoricalSales: 缺少历史")
    fields(
        x,
        SALES,
        ["source", "store_id", "sku_id", "period_id"],
        "HistoricalSales",
        ["selling_price", "availability_flag", "stockout_flag"],
    )
    strings(x, ["sku_id", "store_id", "source", "quantity_unit"])
    number(x, ["period_id"], positive=True, integral=True)
    number(x, ["observed_sales"])
    number(
        x.dropna(subset=["selling_price"])[["selling_price"]],
        ["selling_price"],
        positive=True,
    )
    require(types.is_datetime64_any_dtype(x.date), "date: 需要 datetime64")
    require(
        not x.duplicated(["source", "store_id", "sku_id", "date"]).any(), "重复销售日期"
    )
    calendar = (
        x[["source", "period_id", "date"]]
        .drop_duplicates()
        .sort_values(["source", "period_id"])
    )
    require(
        not calendar.duplicated(["source", "period_id"]).any()
        and calendar.groupby("source").date.diff().dropna().gt(pd.Timedelta(0)).all(),
        "日期与期间不一致",
    )
    for c in ["availability_flag", "stockout_flag"]:
        require(types.is_bool_dtype(x[c]), f"{c}: 使用可空布尔")
    require(
        x.quantity_unit.nunique() == 1 and x.source.nunique() == 1,
        "禁止混合来源或数量单位",
    )
    if x.source.iloc[0] == "M5":
        require(x.date.dt.weekday.eq(5).all(), "M5 周起始须为周六")
        require(
            (
                (calendar.date - calendar.date.iloc[0]).dt.days
                == 7 * (calendar.period_id - calendar.period_id.iloc[0])
            ).all(),
            "M5 日期与周期索引不一致",
        )
        if "period_end" in x:
            require(
                x.period_end.eq(x.date + pd.Timedelta(days=6)).all(),
                "M5 结束日期不完整",
            )
        require(
            x.quantity_unit.eq("item").all() and x.observed_sales.mod(1).eq(0).all(),
            "M5 仅整数件",
        )
        require(
            x[["availability_flag", "stockout_flag"]].isna().all().all(),
            "M5 缺货和可售状态未知",
        )
    if x.source.iloc[0] == "FreshRetailNet":
        require(
            x.quantity_unit.eq("scaled_sales_unit").all()
            and x.selling_price.isna().all(),
            "FreshRetailNet 仅缩放量且无售价",
        )
    return x


def validate_products(p):
    fields(p, PRODUCT, ["sku_id"], "ProductMaster")
    require(len(p) > 0, "ProductMaster 为空")
    strings(p, ["sku_id", "category", "quantity_unit", *UNITS])
    number(
        p,
        ["purchase_cost", "selling_price_reference", "unit_volume", "order_multiple"],
        positive=True,
    )
    number(
        p,
        [
            "holding_cost",
            "backorder_cost",
            "lost_sales_penalty",
            "fixed_order_cost",
            "minimum_order_quantity",
        ],
    )
    number(p, ["lead_time"], integral=True, positive=True)
    require(types.is_bool_dtype(p.is_divisible), "is_divisible 必须布尔")
    require(not ((p.quantity_unit == "item") & p.is_divisible).any(), "整件不可分割")
    require(
        not ((p.quantity_unit == "scaled_sales_unit") & ~p.is_divisible).any(),
        "缩放单位不可强制取整",
    )
    number(
        p[~p.is_divisible], ["order_multiple", "minimum_order_quantity"], integral=True
    )
    for k in UNITS + ["quantity_unit"]:
        require(p[k].nunique() == 1, f"{k}: 不允许混算")
    return p


def validate_resources(r, p):
    fields(r, RESOURCE, ["period_id"], "ResourceConstraints")
    require(len(r) > 0, "资源表为空")
    number(r, ["period_id"], integral=True, positive=True)
    require(r.period_id.diff().dropna().eq(1).all(), "资源周期必须连续升序")
    number(r, ["purchasing_budget", "warehouse_capacity"], positive=True)
    for k in UNITS:
        require(r[k].eq(p[k].iat[0]).all(), f"{k}: 商品和资源单位不一致")
    return r


def validate_links(x, p, store=None):
    validate_sales(x)
    require(
        x.store_id.nunique() == 1 and (store is None or x.store_id.eq(store).all()),
        "销售门店不一致",
    )
    require(set(x.sku_id) == set(p.sku_id), "历史和商品键不一致")
    require(x.quantity_unit.eq(p.quantity_unit.iat[0]).all(), "历史和商品数量单位不同")


def minimum_lot(p):
    # Positive order = smallest positive multiple meeting the independent MOQ.
    return (
        np.maximum(1, np.ceil(p.minimum_order_quantity / p.order_multiple - 1e-12))
        * p.order_multiple
    )


def with_position(state, pipe, p, t):
    fields(state, STATE, ["sku_id"], "InventoryState")
    fields(pipe, PIPE, ["order_id"], "PipelineOrders")
    strings(pipe, ["order_id", "sku_id", "quantity_unit"])
    require(
        set(state.sku_id) == set(p.sku_id) and set(pipe.sku_id) <= set(p.sku_id),
        "未知或缺失 sku_id",
    )
    number(state, ["as_of_period"], positive=True, integral=True)
    require(state.as_of_period.eq(t).all(), "初态时点不一致")
    number(pipe, ["order_period", "arrival_period"], integral=True, positive=True)
    require(
        ((pipe.order_period < t) & (pipe.arrival_period >= t)).all(),
        "在途日期须满足下单期 < 初态期 <= 到货期",
    )
    require(
        (pipe.remaining_quantity <= pipe.order_quantity).all(), "在途余量超过原订单"
    )
    pm = p.set_index("sku_id")
    for frame, cols in [
        (state, ["on_hand", "backorders"]),
        (pipe, ["order_quantity", "remaining_quantity"]),
    ]:
        require(
            frame.quantity_unit.eq(frame.sku_id.map(pm.quantity_unit)).all(),
            "库存数量单位不符",
        )
        number(frame, cols, positive=frame is pipe)
        number(
            frame[~frame.sku_id.map(pm.is_divisible).astype(bool)], cols, integral=True
        )
    if len(pipe):
        mult = pipe.sku_id.map(pm.order_multiple)
        require(
            (pipe.order_quantity >= pipe.sku_id.map(pm.minimum_order_quantity)).all()
            and np.allclose(
                pipe.order_quantity / mult,
                np.round(pipe.order_quantity / mult),
                atol=1e-9,
                rtol=0,
            ),
            "原订单不符合 MOQ 或包装倍数",
        )
    out = state.copy()
    totals = pipe.groupby("sku_id").remaining_quantity.sum()
    transit = out.sku_id.map(totals.to_dict()).fillna(0)
    pos = out.on_hand + transit - out.backorders
    for key, values in [("in_transit", transit), ("inventory_position", pos)]:
        if key in out:
            require(
                types.is_numeric_dtype(out[key])
                and np.allclose(out[key], values, atol=1e-9, rtol=0),
                f"{key}: 与在途和净库存矛盾",
            )
        out[key] = values.astype("int64") if not p.is_divisible.any() else values
    return out


@dataclass(frozen=True)
class Snapshot:
    products: pd.DataFrame
    resources: pd.DataFrame
    inventory: pd.DataFrame
    pipeline: pd.DataFrame
    as_of_period: int
    store_id: str

    def checked(self):
        validate_products(self.products)
        validate_resources(self.resources, self.products)
        require(self.as_of_period in self.resources.period_id.values, "缺少初态资源期")
        require(isinstance(self.store_id, str) and self.store_id.strip(), "缺少门店")
        inv = with_position(
            self.inventory, self.pipeline, self.products, self.as_of_period
        )
        return Snapshot(
            self.products,
            self.resources,
            inv,
            self.pipeline,
            self.as_of_period,
            self.store_id,
        )
