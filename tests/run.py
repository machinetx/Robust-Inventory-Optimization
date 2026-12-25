"""Execute from project root: python -B -m tests.run."""

import unittest
from collections import Counter
from pathlib import Path
from .test_phase1 import Foundation


class Record(unittest.TextTestResult):
    def startTestRun(self):
        self.rows = []

    def startTest(self, test):
        super().startTest(test)
        self.rows.append([test.id().split(".")[-1], test.shortDescription(), "PASS"])

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err:
            self.rows[-1][-1] = "FAIL"

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.rows[-1][-1] = "FAIL"

    def addError(self, test, err):
        super().addError(test, err)
        if not self.rows:
            self.rows.append(["setup", "环境或冻结包读取", "BLOCKED"])
        else:
            self.rows[-1][-1] = (
                "BLOCKED"
                if isinstance(err[1], (FileNotFoundError, ImportError))
                else "FAIL"
            )

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.rows[-1][-1] = "NOT APPLICABLE"


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2, resultclass=Record).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Foundation)
    )
    counts = Counter(r[-1] for r in result.rows)
    lines = [
        "# Phase 1 测试报告",
        "",
        f"实际执行 {result.testsRun} 项。"
        + "，".join(
            f"{k} {counts[k]}" for k in ["PASS", "FAIL", "BLOCKED", "NOT APPLICABLE"]
        )
        + "。",
        "",
        "执行 python -B -m tests.run。测试按行为分组，一项内多个输入断言不重复计数。Fresh 全量扫描由 src.fresh 执行，本套件另测批次和隔离。测试期扰动使用合成数据。历史遗留警告与预期拒绝的压力初态见参数与情景表，不计为新程序缺陷。",
        "",
        "|测试|检查范围|结果|",
        "|---|---|---|",
    ] + ["|" + "|".join(row) + "|" for row in result.rows]
    Path("phase1/test_results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    if not result.wasSuccessful():
        raise SystemExit(1)
