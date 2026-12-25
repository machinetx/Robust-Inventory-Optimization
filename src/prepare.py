"""Run from project root with python -B -m src.prepare."""

from pathlib import Path
from .io import read_json, save
from .m5 import load_weekly, select_skus


def run(root):
    cfg = read_json(root / "configs/benchmark.json")
    out = root / "phase1"
    sales, w = load_weekly(root, cfg)
    save(w, out / "calendar_audit.csv")
    save(
        w[
            ["period_id", "wm_yr_wk", "start", "end", "days", "split", "complete"]
        ].assign(locked=w.split.isin(["testing", "excluded"])),
        out / "time_split_manifest.csv",
    )
    sales.to_parquet(out / "development_sales.parquet", index=False)
    cut = int(w.loc[w.split == "training", "period_id"].max())
    s = select_skus(sales, cfg["store"], cut, cfg["selection"])
    save(s, out / "sku_selection.csv")
    print(w.groupby("split").days.agg(["size", "sum"]))
    print(s.eligible.sum(), s[s.selected].to_string(index=False))


if __name__ == "__main__":
    run(Path.cwd())
