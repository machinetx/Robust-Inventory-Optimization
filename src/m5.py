"""Weekly M5 adapter. Only integrity checks may touch the sealed segment."""

import csv
from pathlib import Path
import numpy as np
import pandas as pd
from .contracts import require, validate_sales, number, fields


def calendar(calendar_file, sales_file, split):
    c = pd.read_csv(
        calendar_file, usecols=["date", "d", "wm_yr_wk"], parse_dates=["date"]
    )
    with open(sales_file, encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    days = [s for s in header if s.startswith("d_")]
    require(len(set(header)) == len(header) and len(days) > 0, "销量日期列缺失或重复")
    fields(c, ["date", "d", "wm_yr_wk"], ["d"], "calendar")
    require(
        c.date.is_unique and c.d.iloc[: len(days)].tolist() == days,
        "日历重复或销量顺序不匹配",
    )
    c = c.set_index("d").loc[days].reset_index()
    require(c.date.diff().dropna().eq(pd.Timedelta(days=1)).all(), "日历日期不连续")
    c["period_id"] = ((c.date - c.date.iloc[0]).dt.days // 7) + 1
    w = c.groupby("period_id").agg(
        start=("date", "min"),
        end=("date", "max"),
        days=("date", "nunique"),
        wm_yr_wk=("wm_yr_wk", "first"),
        week_codes=("wm_yr_wk", "nunique"),
        first_day=("d", "first"),
        last_day=("d", "last"),
    )
    w["continuous"] = w.days.eq((w.end - w.start).dt.days + 1)
    w["complete"] = (
        w.days.eq(7)
        & w.continuous
        & w.start.dt.weekday.eq(5)
        & w.end.dt.weekday.eq(4)
        & w.week_codes.eq(1)
    )
    require(
        w.wm_yr_wk.is_unique
        and w.week_codes.eq(1).all()
        and w.complete.iloc[:-1].all()
        and w.start.dt.weekday.eq(5).all(),
        "零售周边界或非尾期缺失异常",
    )
    w["split"] = ""
    for name, start, end, count in split:
        part = w[(w.start >= start) & (w.end <= end)]
        require(
            len(part) == count
            and part.start.min() == pd.Timestamp(start)
            and part.end.max() == pd.Timestamp(end)
            and part.split.eq("").all(),
            f"{name} 实际 {len(part)} 周，期望 {count}，日期或重叠错误",
        )
        require(
            part.complete.eq(name != "excluded").all(), "切分包含残周或完整周误排除"
        )
        w.loc[part.index, "split"] = name
    require(
        w.split.ne("").all()
        and list(w.split.unique()) == ["training", "validation", "testing", "excluded"],
        "切分未按时间完整覆盖",
    )
    return c, w.reset_index()


def load_weekly(root, cfg):
    paths = {k: Path(root) / v for k, v in cfg["paths"].items()}
    c, w = calendar(paths["calendar"], paths["sales"], cfg["split"])
    allowed = w[w.split.isin(["training", "validation"])]
    use = c[c.period_id.isin(allowed.period_id)].d.tolist()
    # Read full rows in bounded batches, validate all dates, never aggregate the holdout.
    pairs = []
    frames = []
    for x in pd.read_csv(paths["sales"], chunksize=1500):
        require(
            x[["store_id", "item_id", "id", "cat_id"]].notna().all().all(),
            "销量标识缺失",
        )
        a = x[c.d.tolist()].to_numpy()
        require(
            np.issubdtype(a.dtype, np.integer) and (a >= 0).all(), "日销量须为非负整数"
        )
        pairs.append(x[["store_id", "item_id", "id"]])
        sel = x[x.store_id == cfg["store"]]
        if len(sel):
            weekly = sel[use].to_numpy().reshape(len(sel), len(allowed), 7).sum(axis=2)
            frame = pd.DataFrame(weekly, columns=allowed.period_id)
            frame["sku_id"] = sel.item_id.values
            frame["category"] = sel.cat_id.values
            frames.append(frame)
    all_keys = pd.concat(pairs)
    require(
        all_keys.id.is_unique
        and not all_keys.duplicated(["store_id", "item_id"]).any(),
        "重复门店商品日销量键",
    )
    require(bool(frames), "指定门店不存在")
    h = pd.concat(frames).melt(
        id_vars=["sku_id", "category"],
        var_name="period_id",
        value_name="observed_sales",
    )
    h["period_id"] = h.period_id.astype(int)
    h = h.merge(
        allowed[["period_id", "wm_yr_wk", "start", "end", "split"]],
        on="period_id",
        validate="m:1",
    )
    prices = pd.read_csv(
        paths["prices"], dtype={"item_id": "category", "store_id": "category"}
    )
    pk = ["store_id", "item_id", "wm_yr_wk"]
    fields(prices, pk + ["sell_price"], pk, "sell_prices")
    number(prices, ["sell_price"], positive=True)
    visible = prices.loc[
        (prices.store_id == cfg["store"]) & prices.wm_yr_wk.isin(allowed.wm_yr_wk)
    ]
    h = h.merge(
        visible.rename(
            columns={"item_id": "sku_id", "sell_price": "selling_price"}
        ).drop(columns="store_id"),
        on=["sku_id", "wm_yr_wk"],
        how="left",
        validate="1:1",
    )
    h = h.rename(columns={"start": "date", "end": "period_end"}).assign(
        store_id=cfg["store"], source="M5", quantity_unit="item"
    )
    for k in ["availability_flag", "stockout_flag"]:
        h[k] = pd.Series(pd.NA, index=h.index, dtype="boolean")
    h["price_record"] = np.where(h.selling_price.isna(), "missing", "observed")
    h["zero_sales"] = h.observed_sales.eq(0)
    w["store_item_keys_checked"] = len(all_keys)
    w["duplicate_sales_keys"] = 0
    return validate_sales(
        h.sort_values(["sku_id", "period_id"]).reset_index(drop=True)
    ), w


def select_skus(data, store, cutoff, options):
    require(isinstance(cutoff, (int, np.integer)) and cutoff > 0, "非法筛选期")
    require(
        0 <= options["min_active"] <= 1
        and 0 <= options["min_price"] <= 1
        and options["min_nonzero"] >= 0
        and options["min_history"] >= 0
        and options["max_price_age"] > 0,
        "非法商品筛选门槛",
    )
    h = data.loc[(data.store_id == store) & (data.period_id <= cutoff)].copy()
    require(len(h) > 0 and h.period_id.max() == cutoff, "筛选期无历史")
    if "split" in h:
        require(h.split.eq("training").all(), "禁止从非训练期筛选")
    require(
        h.source.nunique() == 1 and not h.duplicated(["sku_id", "period_id"]).any(),
        "筛选历史键异常",
    )
    h["positive"] = h.observed_sales.gt(0)
    h["priced_period"] = h.period_id.where(h.selling_price.notna())
    s = (
        h.groupby("sku_id", sort=True)
        .agg(
            total=("observed_sales", "sum"),
            nonzero=("positive", "sum"),
            periods=("period_id", "size"),
            price_weeks=("selling_price", "count"),
            first_price=("priced_period", "min"),
            last_price=("priced_period", "max"),
            category=("category", "first"),
        )
        .reset_index()
    )
    s["history"] = cutoff - s.first_price + 1
    s["active_ratio"] = s.nonzero / cutoff
    s["price_ratio"] = s.price_weeks / cutoff
    s["price_age"] = cutoff + 1 - s.last_price
    s["selection_period"] = cutoff
    s["store_id"] = store
    whitelist = options["whitelist"]
    rules = {
        "short_history": s.history.ge(options["min_history"]),
        "low_activity": s.active_ratio.ge(options["min_active"]),
        "few_positive": s.nonzero.ge(options["min_nonzero"]),
        "low_price_coverage": s.price_ratio.ge(options["min_price"]),
        "stale_price": s.price_age.le(options["max_price_age"]),
        "missing_period": s.periods.eq(cutoff),
        "outside_whitelist": s.sku_id.isin(whitelist)
        if whitelist is not None
        else s.sku_id.notna(),
    }
    s["reason"] = ""
    for reason, passed in rules.items():
        s.loc[~passed, "reason"] += reason + "|"
    s["eligible"] = s.reason.eq("")
    if options["method"] == "random":
        s["random_key"] = np.random.default_rng(options["seed"]).random(len(s))
        s = s.sort_values(["random_key", "sku_id"])
    else:
        require(options["method"] == "total", "未知筛选方法")
        s = s.sort_values(["total", "sku_id"], ascending=[False, True])
    n = options["count"]
    require(
        isinstance(n, int) and 0 < n <= s.eligible.sum(),
        f"合格商品不足，符合 {s.eligible.sum()}，需要 {n}",
    )
    s["rank"] = s.eligible.cumsum().where(s.eligible).astype("Int64")
    s["selected"] = s["rank"].le(n).fillna(False)
    s.loc[s.eligible & ~s.selected, "reason"] = "below_cutoff"
    s.loc[s.selected, "reason"] = "selected"
    return s.reset_index(drop=True)
