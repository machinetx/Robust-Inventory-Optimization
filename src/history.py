"""Period t is an opening boundary. Records become known only after closing."""

import numpy as np
import pandas as pd
from .contracts import validate_sales, require


class History:
    def __init__(self, sales, selection, last_allowed, max_price_age):
        chosen = selection[selection.selected]
        require(
            len(chosen)
            and chosen.selection_period.nunique() == 1
            and chosen.store_id.nunique() == 1,
            "必须提供同一门店同一冻结时点的商品集",
        )
        self.cut = int(chosen.selection_period.iloc[0])
        self.keys = sorted(chosen.sku_id)
        require(len(set(self.keys)) == len(self.keys), "重复入选项")
        self.store = chosen.store_id.iloc[0]
        self.limit = last_allowed
        self.age = max_price_age
        self._data = sales

    def _past(self, t):
        require(
            isinstance(t, (int, np.integer)) and self.cut < t <= self.limit,
            "决策期超界，商品集合尚未确定或测试集已封存",
        )
        x = self._data.loc[self._data.period_id < t]
        x = x[(x.store_id == self.store) & x.sku_id.isin(self.keys)].sort_values(
            ["sku_id", "period_id"]
        )
        if "split" in x:
            require(
                x.split.isin(["training", "validation"]).all(), "不允许读取封存销售记录"
            )
        require(set(x.sku_id) == set(self.keys), "缺少历史商品记录")
        validate_sales(x)
        return x.copy()

    def get_sales_history(self, t, window=None):
        x = self._past(t)
        if window is not None:
            require(isinstance(window, int) and window > 0, "窗口须为正整数")
            x = x.loc[x.period_id >= t - window].copy()
        g = x.groupby("sku_id").period_id
        x["as_of_period"] = t
        x["latest_source_period"] = g.transform("max")
        x["window_start"] = g.transform("min")
        x["window_end"] = t - 1
        x["observation_count"] = g.transform("size")
        x["estimation_method"] = "closed_periods"
        return x.reset_index(drop=True)

    def estimate_demand_parameters(self, t, window):
        h = self.get_sales_history(t, window)
        rows = []
        for sku in self.keys:
            x = h.loc[h.sku_id == sku]
            y = x.observed_sales
            n = len(y)
            ready = n == window
            avg = y.mean() if ready else np.nan
            sd = y.std(ddof=1) if ready and n > 1 else np.nan
            q = (
                y.quantile([0.1, 0.5, 0.9], interpolation="linear").tolist()
                if ready
                else [np.nan] * 3
            )
            rows.append(
                dict(
                    sku_id=sku,
                    store_id=self.store,
                    as_of_period=t,
                    latest_source_period=x.period_id.max(),
                    window_start=t - window,
                    window_end=t - 1,
                    observation_count=n,
                    window=window,
                    estimation_method="rolling_observed_ddof1_linear",
                    status="ok" if ready else "insufficient_history",
                    rolling_mean=avg,
                    rolling_std=sd,
                    mean_absolute_deviation=(y - avg).abs().mean() if ready else np.nan,
                    q10=q[0],
                    q50=q[1],
                    q90=q[2],
                    coefficient_of_variation=sd / avg if avg > 0 else np.nan,
                    zero_frequency=y.eq(0).mean() if ready else np.nan,
                    quantity_unit=x.quantity_unit.iloc[0]
                    if n
                    else self._past(t).quantity_unit.iloc[0],
                )
            )
        return pd.DataFrame(rows)

    def historical_mean(self, t):
        h = self.get_sales_history(t)
        return (
            h.groupby("sku_id", as_index=False)
            .agg(
                store_id=("store_id", "first"),
                as_of_period=("as_of_period", "first"),
                latest_source_period=("period_id", "max"),
                window_start=("period_id", "min"),
                window_end=("window_end", "first"),
                observation_count=("period_id", "size"),
                historical_mean=("observed_sales", "mean"),
                quantity_unit=("quantity_unit", "first"),
            )
            .assign(estimation_method="all_closed_observed")
        )

    def get_reference_prices(self, t):
        rows = []
        for sku, x in self._past(t).groupby("sku_id"):
            seen = x.dropna(subset=["selling_price"])
            latest = int(seen.period_id.iloc[-1]) if len(seen) else None
            age = t - latest if latest is not None else None
            status = (
                "missing"
                if age is None
                else "stale"
                if age > self.age
                else "observed"
                if age == 1
                else "carried"
            )
            rows.append(
                dict(
                    sku_id=sku,
                    store_id=self.store,
                    as_of_period=t,
                    latest_source_period=latest,
                    window_start=x.period_id.min(),
                    window_end=t - 1,
                    observation_count=len(seen),
                    estimation_method="last_closed_price",
                    price_age_periods=age,
                    price_status=status,
                    selling_price_reference=seen.selling_price.iloc[-1]
                    if status in ("observed", "carried")
                    else np.nan,
                )
            )
        return pd.DataFrame(rows)

    def build_decision_inputs(self, t, window):
        x = self.estimate_demand_parameters(t, window)
        for df, prefix in [
            (self.historical_mean(t), "history_"),
            (self.get_reference_prices(t), "price_"),
        ]:
            overlap = (set(df) & set(x)) - {"sku_id", "store_id", "as_of_period"}
            x = x.merge(
                df.rename(columns={k: prefix + k for k in overlap}),
                on=["sku_id", "store_id", "as_of_period"],
                validate="1:1",
            )
        x["selection_period"] = self.cut
        return x
