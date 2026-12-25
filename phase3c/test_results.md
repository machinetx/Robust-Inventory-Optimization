# Phase 3C 测试与完整性保护记录

运行环境：`D:\anaconda\python.exe`（Python `3.13.9`，NumPy `2.4.6`，pandas `2.3.3`，SciPy `1.16.3`，PyArrow `21.0.0`，Matplotlib `3.10.6`，ruff `0.12.0`）。未升级或安装任何依赖，未读取封存 Testing 数据（Period `226–277`）。新增代码严格限定在 `src/dp/`、`tests/test_phase3c.py` 与 `phase3c/` 目录内，未改动任何冻结目录或既有测试文件。

## 1. 测试与验证汇总

| 验收层级 | PASS | FAIL | BLOCKED | NOT APPLICABLE | 备注 |
|---|---:|---:|---:|---:|---|
| Phase 1 回归单元测试 | 19 | 0 | 1 | 0 | `tests.test_phase1.Foundation.test_legacy` 按冻结协议保持 BLOCKED |
| Phase 2 自动化单元测试 | 17 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3A 单元测试 | 14 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3B 单元测试 | 15 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3C 新增单元测试 | 15 | 0 | 0 | 0 | `SimplifiedLotSizing` 适配、边界退化、$I_0>0$ 冲减、非投机校验、双穷举交叉核验、M5 切片防泄露 |
| **单元测试合计** | **80** | **0** | **1** | **0** | 详见 `unit_results.csv` 与 `phase*_unittest.log` |
| Task 2 手算经典与边界案例 | 13 | 0 | 0 | 0 | 全部 13 组最大绝对误差 `0.000e+00`（详见 `hand_calculation_cases.csv`） |
| Task 3 独立穷举验算（$T \in [3, 10]$） | 60 | 0 | 0 | 0 | 45 组再生点穷举 + 15 组再生点与全整数动作空间双穷举；最大误差 `0.000e+00`（远低于 $10^{-8}+10^{-10}\max$） |
| Task 4 大规模随机性质验证（$T \in [1, 104]$） | 500 | 0 | 0 | 0 | 守恒最大误差 `5.68e-14`，成本重算误差 `0.0`，ZIO 乘积 `0.0`，100% 确定可复现 |
| Task 4 $O(T^2)$ 复杂度标定 | 6 | 0 | 0 | 0 | $T \in \{12, 24, 36, 52, 78, 104\}$ 各 40 次计时，二次拟合 $R^2 = 0.999992$ |
| Task 5 M5 12-SKU 简化离线基准 | 12 | 0 | 0 | 0 | Period `200–223`（24 周 Validation 切片，零 Testing 触碰），独立审计全部 PASS |
| 代码静态检查（Ruff） | 1 | 0 | 0 | 0 | `src/dp`、`tests/test_phase3c.py`、`phase3c` 零告警 |
| 受保护上游文件 SHA-256 校验 | 561 | 0 | 0 | 0 | 原始 233 + Phase 0 (107) + Phase 1 (67) + Phase 2 (48) + Phase 3A (55) + Phase 3B (51) 全部一致 |

## 2. 只读完整性与复现命令

只读完整性核查命令（在项目根目录执行）：

```powershell
D:\anaconda\python.exe -B -m phase2.delivery --verify
D:\anaconda\python.exe -B -m phase3a.delivery --verify
D:\anaconda\python.exe -B -m phase3b.delivery --verify
D:\anaconda\python.exe -B -m phase3c.delivery --verify
```

完整隔离复跑命令（仅读写 `phase3c/` 目录，不改写任何旧阶段冻结目录）：

```powershell
D:\anaconda\python.exe -B -m phase3c.validation
D:\anaconda\python.exe -B -m phase3c.benchmarks
D:\anaconda\python.exe -B -m phase3c.figures
D:\anaconda\python.exe -B -m phase3c.checks
D:\anaconda\python.exe -B -m phase3c.delivery
D:\anaconda\Scripts\ruff.exe check src/dp tests/test_phase3c.py phase3c
```
