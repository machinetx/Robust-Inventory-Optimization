"""Content-addressed handoff for validation development only."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import pyarrow
from .io import read_json, write_json, digest, save, verify
from .contracts import Snapshot, require, validate_links
from .validation import require_opening
from .history import History


def integrity(root):
    out = root / "phase1"
    for name, path in [
        ("original", root / "phase0/original_manifest.csv"),
        ("phase0", out / "phase0_snapshot.csv"),
    ]:
        df = pd.read_csv(path)
        if name == "phase0":
            require(
                set(df.path)
                == {
                    p.relative_to(root).as_posix()
                    for p in (root / "phase0").rglob("*")
                    if p.is_file()
                },
                "Phase 0 文件集合变化",
            )
        df["actual_sha256"] = [
            digest(root / f) if (root / f).is_file() else "" for f in df.path
        ]
        df["unchanged"] = df.sha256.eq(df.actual_sha256)
        save(df, out / (name + "_integrity.csv"))
        require(df.unchanged.all(), f"{name} 哈希变化")
        print(name, len(df), "unchanged")


def freeze(root):
    out = root / "phase1"
    cfg = read_json(root / "configs/benchmark.json")
    w = pd.read_csv(out / "time_split_manifest.csv")
    dates = w[w.split == "validation"].period_id
    entries = {
        "sales": "selected_sales.parquet",
        "products": "benchmark_product_master.csv",
        "inventory": "initial_inventory.csv",
        "pipeline": "initial_pipeline.csv",
        "resources": "resource_constraints.csv",
        "calendar": "time_split_manifest.csv",
        "selection": "sku_selection.csv",
        "initial_inputs": "decision_inputs.csv",
    }
    entries = {k: "phase1/" + v for k, v in entries.items()}
    entries["config"] = "configs/benchmark.json"
    files = list(entries.values()) + [
        p.relative_to(root).as_posix() for p in sorted((root / "src").glob("*.py"))
    ]
    for name in [
        "data_contract",
        "evaluation_protocol",
        "inventory_execution_protocol",
        "economic_assumptions",
    ]:
        files.append("phase1/" + name + ".md")
    sources = {
        cfg["paths"][k]: digest(root / cfg["paths"][k])
        for k in ("calendar", "sales", "prices")
    }
    meta = dict(
        version=cfg["version"],
        mode="benchmark",
        store=cfg["store"],
        first_period=int(dates.min()),
        last_allowed=int(dates.max()),
        scope="validation_only",
        sealed_test_periods=w[w.split == "testing"].period_id.tolist(),
        paths=entries,
        input_sha256={p: digest(root / p) for p in files},
        source_sha256=sources,
        runtime=dict(
            python=sys.version.split()[0],
            pandas=pd.__version__,
            numpy=np.__version__,
            pyarrow=pyarrow.__version__,
        ),
        entrypoint="src.freeze.load_frozen",
        inventory_timing="before_receipts",
        budget_timing="order",
        usage="Only development periods. No test observations included.",
        legacy_allowed=False,
    )
    write_json(out / "phase2_input_manifest.json", meta)


def load_frozen(root):
    root = Path(root)
    meta = read_json(root / "phase1/phase2_input_manifest.json")
    require(
        meta["mode"] == "benchmark"
        and meta["scope"] == "validation_only"
        and not meta["legacy_allowed"],
        "输入模式不合法",
    )
    for path, sha in meta["input_sha256"].items():
        require(digest(root / path) == sha, f"冻结输入变化 {path}")
    files = meta["paths"]

    def read(k):
        return pd.read_csv(
            root / files[k],
            dtype={"sku_id": str, "store_id": str},
            float_precision="round_trip",
        )

    cfg = read_json(root / files["config"])
    t = meta["first_period"]
    require(
        cfg["mode"] == "benchmark"
        and cfg["version"] == meta["version"]
        and cfg["store"] == meta["store"],
        "基准版本不一致",
    )
    w = read("calendar")
    periods = w.loc[w.split == "validation", "period_id"].tolist()
    require(periods == list(range(t, meta["last_allowed"] + 1)), "时间切分不一致")
    s = Snapshot(
        read("products"),
        read("resources"),
        read("inventory"),
        read("pipeline"),
        t,
        meta["store"],
    ).checked()
    require_opening(s)
    require(
        s.resources.period_id.tolist() == periods
        and s.products.as_of_period.eq(t).all(),
        "冻结资源不对应验证期",
    )
    h = pd.read_parquet(root / files["sales"])
    validate_links(h, s.products, meta["store"])
    require(
        h.period_id.max() == meta["last_allowed"]
        and h.period_id.min() == 1
        and len(h) == len(s.products) * meta["last_allowed"]
        and not h.period_id.isin(meta["sealed_test_periods"]).any(),
        "历史边界异常",
    )
    api = History(
        h, read("selection"), meta["last_allowed"], cfg["selection"]["max_price_age"]
    )
    require(
        api.cut == t - 1 and set(api.keys) == set(s.products.sku_id),
        "商品冻结时点或集合不一致",
    )
    return s, api


def artifacts(root):
    dest = root / "phase1/artifact_manifest.csv"
    rows = []
    for folder in ["configs", "src", "phase1", "tests"]:
        for p in sorted((root / folder).rglob("*")):
            if p.is_file() and p != dest and "__pycache__" not in p.parts:
                rows.append(
                    dict(
                        path=p.relative_to(root).as_posix(),
                        bytes=p.stat().st_size,
                        sha256=digest(p),
                    )
                )
    save(pd.DataFrame(rows), dest)
    require(not verify(root, dest), "文件校验失败")
    print("artifacts", len(rows))


if __name__ == "__main__":
    root = Path.cwd()
    integrity(root)
    if "--finish" in sys.argv:
        load_frozen(root)
        artifacts(root)
    else:
        freeze(root)
        load_frozen(root)
