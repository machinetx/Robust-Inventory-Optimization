"""Non-writing upstream regression and protected file integrity checks for Phase 9."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from phase2.delivery import verify_delivery as verify_phase2
from phase3a.delivery import verify_package as verify_phase3a
from phase3b.delivery import verify_package as verify_phase3b
from phase3c.delivery import verify_package as verify_phase3c
from phase4.delivery import verify_package as verify_phase4
from phase5.delivery import verify_package as verify_phase5
from phase6.delivery import verify_package as verify_phase6
from phase7.delivery import verify_package as verify_phase7
from phase8.delivery import verify_package as verify_phase8
from src.io import digest, read_json, save
from tests import (
    test_phase1,
    test_phase2,
    test_phase3a,
    test_phase3b,
    test_phase3c,
    test_phase4,
    test_phase5,
    test_phase6,
    test_phase7,
    test_phase8,
    test_phase9,
)

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
LEGACY = "tests.test_phase1.Foundation.test_legacy"


def integrity() -> tuple[int, str]:
    """Verify all upstream protected hashes (original + Phase 0/1/2/3A/3B/3C/4/5/6/7/8) read-only."""
    verify_phase2()
    verify_phase3a()
    verify_phase3b()
    verify_phase3c()
    verify_phase4()
    verify_phase5()
    verify_phase6()
    verify_phase7()
    verify_phase8()

    records = []
    seen: set[str] = set()

    def record(group: str, path: str, expected: str) -> None:
        if path in seen:
            return
        seen.add(path)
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

    for r in pd.read_csv(ROOT / "phase8/integrity.csv").itertuples():
        record(r.group, r.path, r.expected)

    p8_manifest = ROOT / "phase8/artifact_manifest.csv"
    for r in pd.read_csv(p8_manifest).itertuples():
        record("phase8", r.path, r.sha256)
    p8_anchor = digest(p8_manifest)
    record("phase8_manifest", "phase8/artifact_manifest.csv", p8_anchor)

    save(pd.DataFrame(records), OUT / "integrity.csv")

    for label in (
        "phase0",
        "phase1",
        "phase2",
        "phase3a",
        "phase3b",
        "phase3c",
        "phase4",
        "phase5",
        "phase6",
        "phase7",
        "phase8",
    ):
        expected_set = {r["path"] for r in records if r["path"].startswith(label + "/")}
        actual_set = {
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / label).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        if expected_set != actual_set:
            raise AssertionError(f"{label} directory file set changed")

    if any(r["status"] != "PASS" for r in records):
        raise AssertionError("protected file hash mismatch")
    print(f"Protected files verified: {len(records)}/{len(records)} PASS")
    return len(records), p8_anchor


def guarded_tests() -> list[dict]:
    """Run Phase 1 (19 allowed, test_legacy BLOCKED) through Phase 8 guarded + Phase 9 unsealed tests."""
    original = pd.read_csv
    cfg = read_json(ROOT / "configs/benchmark.json")
    weekly = original(ROOT / "phase1/time_split_manifest.csv")
    train = weekly[weekly.split == "training"]
    week_keys = {str(x).encode() for x in train.wm_yr_wk}
    allowed = {"store_id", "item_id"} | {f"d_{n + 1}" for n in range(len(train) * 7)}
    prefix = cfg["store"].encode() + b","

    def training_prices(source, **kwargs):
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
            if name == cfg["paths"]["sales"] and set(kwargs.get("usecols", ())) != allowed:
                raise PermissionError("training columns only")
        return original(source, *args, **kwargs)

    tmp = tempfile.TemporaryDirectory

    def temporary(*args, **kwargs):
        kwargs["dir"] = OUT
        return tmp(*args, **kwargs)

    rows: list[dict] = []

    class Result(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            rows.append(dict(suite=label, test=test.id(), status="PASS", detail=""))

    def run_module(module) -> None:
        nonlocal label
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
        (OUT / f"{label}_unittest.log").write_text(stream.getvalue(), encoding="utf8")
        print(label, result.testsRun, result.wasSuccessful(), flush=True)
        for item, reason in result.errors + result.failures + result.skipped:
            rows.append(dict(suite=label, test=item.id(), status="FAIL", detail=reason))

    label = ""
    # Guarded Phase 1-8 suites (strictly enforcing training-only M5 read guard)
    with (
        patch.object(pd, "read_csv", guard),
        patch.object(tempfile, "TemporaryDirectory", temporary),
    ):
        for module in (
            test_phase1,
            test_phase2,
            test_phase3a,
            test_phase3b,
            test_phase3c,
            test_phase4,
            test_phase5,
            test_phase6,
            test_phase7,
            test_phase8,
        ):
            run_module(module)

    # Phase 9 authorized one-shot read-only Testing evaluation suite
    with patch.object(tempfile, "TemporaryDirectory", temporary):
        run_module(test_phase9)

    save(pd.DataFrame(rows), OUT / "unit_results.csv")
    if any(r["status"] == "FAIL" for r in rows) or [
        r["test"] for r in rows if r["status"] == "BLOCKED"
    ] != [LEGACY]:
        raise AssertionError("unit test suite failed")
    for k, n in (
        ("phase1", 19),
        ("phase2", 17),
        ("phase3a", 14),
        ("phase3b", 15),
        ("phase3c", 15),
        ("phase4", 10),
        ("phase5", 8),
        ("phase6", 8),
        ("phase7", 8),
        ("phase8", 8),
        ("phase9", 8),
    ):
        actual = sum(r["suite"] == k and r["status"] == "PASS" for r in rows)
        if actual < n:
            raise AssertionError(f"{k} expected >= {n} PASS, got {actual}")
    return rows


if __name__ == "__main__":
    guarded_tests()
    integrity()
