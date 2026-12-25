"""Non-writing upstream regression and file-level verification."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.io import digest, read_json
from phase2.delivery import verify_delivery
from tests import test_phase1, test_phase2, test_phase3a
from .study import ROOT, OUT, table

ANCHOR = "bd7087e353615a902fe8d5cde0f1dae9fa7666e0884547fc3e34c7cfc781716d"
LEGACY = "tests.test_phase1.Foundation.test_legacy"


def integrity():
    manifest = ROOT / "phase2/artifact_manifest.csv"
    if digest(manifest) != ANCHOR:
        raise ValueError("phase2 manifest changed")
    verify_delivery()
    records = []

    def check(group, path, expected):
        f = ROOT / path
        actual = digest(f) if f.is_file() else ""
        records.append(
            dict(
                group=group,
                path=path,
                expected=expected,
                actual=actual,
                status="PASS" if actual == expected else "FAIL",
            )
        )

    for r in pd.read_csv(ROOT / "phase2/integrity.csv").itertuples():
        check(r.group, r.path, r.expected)
    for r in pd.read_csv(manifest).itertuples():
        check("phase2", r.path, r.sha256)
    check("phase2_manifest", "phase2/artifact_manifest.csv", ANCHOR)
    table("integrity", records)
    for label in ("phase0", "phase1", "phase2"):
        keys = {x["path"] for x in records if x["path"].startswith(label + "/")}
        paths = {
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / label).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        if keys != paths:
            raise AssertionError(label + " paths")
    if len({r["path"] for r in records}) != 455 or any(
        r["status"] != "PASS" for r in records
    ):
        raise AssertionError("file integrity")
    print("455 protected hashes PASS")


def guarded_tests():
    original = pd.read_csv
    cfg = read_json(ROOT / "configs/benchmark.json")
    weekly = original(ROOT / "phase1/time_split_manifest.csv")
    train = weekly[weekly.split == "training"]
    week_keys = {str(x).encode() for x in train.wm_yr_wk}
    allowed = {"store_id", "item_id"} | {f"d_{n + 1}" for n in range(len(train) * 7)}
    prefix = cfg["store"].encode() + b","

    def training_prices(source, **kwargs):
        # Look at the store and week keys first. Parse only in-scope training prices.
        with open(source, "rb") as f:
            head = next(f)
            if head.strip() != b"store_id,item_id,wm_yr_wk,sell_price":
                raise ValueError("price header")
            block = io.BytesIO()
            block.write(head)
            for row in f:
                if row.startswith(prefix):
                    start = row.index(b",", len(prefix)) + 1
                    end = row.index(b",", start)
                    if row[start:end] in week_keys:
                        block.write(row)
            block.seek(0)
            yield from original(block, **kwargs)

    def guard(source, *args, **kwargs):
        if isinstance(source, (str, Path)):
            name = Path(source).name
            if name in ("m5_subset_weekly.csv", "sales_train_validation.csv"):
                raise PermissionError(name)
            if name == cfg["paths"]["prices"]:
                return training_prices(source, **kwargs)
            if (
                name == cfg["paths"]["sales"]
                and set(kwargs.get("usecols", ())) != allowed
            ):
                raise PermissionError("training columns only")
        return original(source, *args, **kwargs)

    tmp = tempfile.TemporaryDirectory

    def temporary(*args, **kwargs):
        return tmp(*args, **(kwargs | dict(dir=OUT)))

    rows = []

    class Result(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            rows.append(dict(suite=label, test=test.id(), status="PASS", detail=""))

    with (
        patch.object(pd, "read_csv", guard),
        patch.object(tempfile, "TemporaryDirectory", temporary),
    ):
        for module in (test_phase1, test_phase2, test_phase3a):
            label = module.__name__.split("_")[-1]
            tests = unittest.TestSuite()
            for group in unittest.defaultTestLoader.loadTestsFromModule(module):
                for item in group:
                    if item.id() == LEGACY:
                        rows.append(
                            dict(
                                suite=label,
                                test=LEGACY,
                                status="BLOCKED",
                                detail="按冻结协议排除旧课程封存周表",
                            )
                        )
                    else:
                        tests.addTest(item)
            stream = io.StringIO()
            result = unittest.TextTestRunner(
                stream=stream, resultclass=Result, verbosity=2
            ).run(tests)
            (OUT / (label + "_unittest.log")).write_text(
                stream.getvalue(), encoding="utf8"
            )
            print(label, result.testsRun, result.wasSuccessful(), flush=True)
            for item, reason in result.errors + result.failures + result.skipped:
                rows.append(
                    dict(suite=label, test=item.id(), status="FAIL", detail=reason)
                )
    table("unit_results", rows)
    if any(r["status"] == "FAIL" for r in rows) or [
        r["test"] for r in rows if r["status"] == "BLOCKED"
    ] != [LEGACY]:
        raise AssertionError("test suite")
    for k, n in (("phase1", 19), ("phase2", 17), ("phase3a", 13)):
        if sum(r["suite"] == k and r["status"] == "PASS" for r in rows) < n:
            raise AssertionError(k + " missing tests")


if __name__ == "__main__":
    guarded_tests()
    integrity()
