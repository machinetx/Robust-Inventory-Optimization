"""Read-only regression runner. No calls to Phase 1 report writers."""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import io
import unittest
import tempfile
import pandas as pd
from src.io import digest
from .experiments import OUT, save
from tests import test_phase1, test_phase2

ROOT = OUT.parent
ANCHOR = "4a94314704555e4e47fde5b4eb6a97d4afb570eb64efb4d344b2780e15021e53"
BLOCK = "Legacy 周表 2015-11-14 至 2016-04-23 与封存期重叠，阻止访问原需求及其模型快照"


def integrity():
    records = []
    anchor = ROOT / "phase1/artifact_manifest.csv"
    if digest(anchor) != ANCHOR:
        raise ValueError("Phase 1 artifact manifest changed")
    for label, path, count in [
        ("original", "phase0/original_manifest.csv", 233),
        ("phase0", "phase1/phase0_snapshot.csv", 107),
        ("phase1", "phase1/artifact_manifest.csv", 66),
    ]:
        frame = pd.read_csv(ROOT / path)
        if len(frame) != count or not frame.path.is_unique:
            raise ValueError(path)
        if label != "original":
            files = {
                f.relative_to(ROOT).as_posix()
                for f in (ROOT / label).rglob("*")
                if f.is_file() and f != anchor
            }
            if files != {k for k in frame.path if k.startswith(label + "/")}:
                raise ValueError(label + " file set changed")
        for row in frame.itertuples():
            f = ROOT / row.path
            actual = digest(f) if f.is_file() else ""
            records.append(
                dict(
                    group=label,
                    path=row.path,
                    expected=row.sha256,
                    actual=actual,
                    status="PASS" if row.sha256 == actual else "FAIL",
                )
            )
    records.append(
        dict(
            group="manifest",
            path="phase1/artifact_manifest.csv",
            expected=ANCHOR,
            actual=digest(anchor),
            status="PASS",
        )
    )
    save("integrity.csv", records)
    if not all(r["status"] == "PASS" for r in records):
        raise ValueError("protected file changed")
    print("SHA-256", len(records), "PASS")


def tests():
    # Guard original legacy reads at the file boundary. Byte-only hash checks stay available.
    read_csv = pd.read_csv
    read_text = Path.read_text
    temp = tempfile.TemporaryDirectory

    def protected_csv(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).name == "m5_subset_weekly.csv":
            raise unittest.SkipTest(BLOCK)
        return read_csv(file, *args, **kwargs)

    def protected_text(file, *args, **kwargs):
        if file.name == "model_input_data.json":
            raise unittest.SkipTest(BLOCK)
        return read_text(file, *args, **kwargs)

    def temporary(*args, **kwargs):
        return temp(*args, **(kwargs | {"dir": OUT}))

    class Record(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            self.passed.append(test.id())

        def startTestRun(self):
            self.passed = []

    rows = []
    for module, expected in ((test_phase1, 20), (test_phase2, None)):
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        stream = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.object(pd, "read_csv", protected_csv))
            stack.enter_context(patch.object(Path, "read_text", protected_text))
            stack.enter_context(patch.object(tempfile, "TemporaryDirectory", temporary))
            result = unittest.TextTestRunner(
                stream=stream, verbosity=2, resultclass=Record
            ).run(suite)
        label = module.__name__.split("_")[-1]
        (OUT / (label + "_unittest.log")).write_text(stream.getvalue(), encoding="utf8")
        print(
            label,
            result.testsRun,
            len(result.passed),
            "passed",
            len(result.skipped),
            "blocked",
            flush=True,
        )
        if expected and result.testsRun != expected:
            raise ValueError("unexpected test count")
        for k in result.passed:
            rows.append(dict(suite=label, test=k, status="PASS", detail=""))
        for k, reason in result.skipped:
            rows.append(dict(suite=label, test=k.id(), status="BLOCKED", detail=reason))
        for k, reason in result.errors + result.failures:
            rows.append(dict(suite=label, test=k.id(), status="FAIL", detail=reason))
    save("unit_results.csv", rows)
    if any(x["status"] == "FAIL" for x in rows):
        raise AssertionError("see unit_results.csv")


if __name__ == "__main__":
    tests()
    integrity()
