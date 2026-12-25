"""Lazy, lossless FreshRetailNet adapter. Origin is fixed to training day 1."""

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from .contracts import require, validate_sales
from .io import save


def adapt(batch, origin, as_of_period=None):
    """Keep original fields, add contract aliases. Filter before returning any observations."""
    t = pa.Table.from_batches([batch])
    dates = pc.strptime(t["dt"], format="%Y-%m-%d", unit="s")
    ids = pc.add(
        pc.days_between(
            pa.scalar(pd.Timestamp(origin).to_pydatetime(), type=pa.timestamp("s")),
            dates,
        ),
        1,
    )
    t = t.append_column("date", dates).append_column("period_id", ids)
    if as_of_period is not None:
        t = t.filter(pc.less(t["period_id"], as_of_period))
    n = len(t)
    t = t.append_column(
        "as_of_period", pa.repeat(pa.scalar(as_of_period, type=pa.int64()), n)
    )
    t = t.append_column("sku_id", pc.cast(t["product_id"], pa.string()))
    t = t.append_column("observed_sales", t["sale_amount"])
    t = t.append_column("selling_price", pa.nulls(n, type=pa.float64()))
    t = t.append_column("stockout_flag", pc.greater(t["stock_hour6_22_cnt"], 0))
    t = t.append_column("availability_flag", pa.nulls(n, type=pa.bool_()))
    t = t.append_column("source", pa.repeat("FreshRetailNet", n))
    t = t.append_column("quantity_unit", pa.repeat("scaled_sales_unit", n))
    return t.set_column(
        t.schema.get_field_index("store_id"),
        "store_id",
        pc.cast(t["store_id"], pa.string()),
    ).replace_schema_metadata(None)


def batches(path, origin, as_of_period, batch_size=50000):
    require(isinstance(as_of_period, int) and as_of_period >= 1, "请指定合法决策期")
    for batch in pq.ParquetFile(path).iter_batches(batch_size):
        x = adapt(batch, origin, as_of_period)
        if len(x):
            yield x


def as_frame(table):
    """Preserve nullable indicators and the original hourly arrays in pandas."""
    result = table.to_pandas()
    for key in ["availability_flag", "stockout_flag"]:
        result[key] = result[key].astype("boolean")
    return validate_sales(result)


def audit(root, cfg):
    summary = []
    origin = None
    previous = None
    for split in ["train", "eval"]:
        path = Path(root) / cfg["paths"]["fresh_" + split]
        pf = pq.ParquetFile(path)
        if origin is None:
            origin = pc.min(pf.read(columns=["dt"])["dt"]).as_py()
        keys = []
        total = 0
        diff = 0
        max_error = 0
        for batch in pf.iter_batches(50000):
            tab = adapt(batch, origin)
            require(
                not any(batch.column(i).null_count for i in range(batch.num_columns)),
                "Fresh 字段有空值",
            )

            def vector(name):
                a = batch.column(name)
                require(
                    pc.all(pc.equal(a.value_lengths(), 24)).as_py()
                    and not a.flatten().null_count,
                    f"Fresh {name} 应为24个非空值",
                )
                return a.flatten().to_numpy().reshape(-1, 24)

            sales = vector("hours_sale")
            stock = vector("hours_stock_status")
            require(
                np.isfinite(sales).all()
                and (sales >= 0).all()
                and np.isin(stock, [0, 1]).all(),
                "Fresh 小时取值非法",
            )
            err = np.abs(sales.sum(axis=1) - batch.column("sale_amount").to_numpy())
            require(np.isfinite(err).all(), "Fresh 日销量非有限值")
            max_error = max(max_error, float(err.max()))
            total += int((err > 1e-6).sum())
            diff += int(
                (
                    stock[:, 6:22].sum(axis=1)
                    != batch.column("stock_hour6_22_cnt").to_numpy()
                ).sum()
            )
            keys.append(tab.select(["store_id", "sku_id", "period_id"]).to_pandas())
            if len(keys) == 1:
                sample = as_frame(tab.slice(0, 20))
                save(sample, Path(root) / "phase1" / f"fresh_{split}_sample.csv")
        a = pd.concat(keys, ignore_index=True)
        require(not a.duplicated().any(), "Fresh 重复店品日")
        by = a.groupby(["store_id", "sku_id"]).period_id.agg(["min", "max", "size"])
        require(((by["max"] - by["min"] + 1) == by["size"]).all(), "Fresh 非连续日")
        if previous is not None:
            require(
                by.index.equals(previous.index)
                and by["min"].eq(previous["max"] + 1).all(),
                "Fresh train/eval 未逐组合衔接",
            )
        require(total == diff == 0, "Fresh 日时校验失败")
        previous = by

        def day(k):
            return (pd.Timestamp(origin) + pd.Timedelta(days=int(k) - 1)).date()

        summary.append(
            dict(
                split=split,
                rows=len(a),
                pairs=len(by),
                start=day(a.period_id.min()),
                end=day(a.period_id.max()),
                duplicates=0,
                bad_sales=total,
                max_abs_error=max_error,
                bad_count=diff,
                source_fields=pf.metadata.num_columns,
            )
        )
    save(pd.DataFrame(summary), Path(root) / "phase1/fresh_checks.csv")
    return summary


if __name__ == "__main__":
    from .io import read_json

    print(audit(Path.cwd(), read_json("configs/benchmark.json")))
