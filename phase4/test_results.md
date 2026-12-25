# Phase 4 测试与完整性保护记录

运行环境：`D:\anaconda\python.exe`（Python `3.13.9`，NumPy `2.4.6`，pandas `2.3.3`，SciPy `1.16.3`，PyArrow `21.0.0`，Matplotlib `3.10.6`，gurobipy `13.0.3` 学术许可静默运行，ruff `0.12.0`）。未升级或安装任何依赖，未输出任何许可证密钥，未读取封存 Testing 数据（Period `226–277`）。新增代码严格限定在 `src/optimization/`、`tests/test_phase4.py` 与 `phase4/`。

## 1. 测试与验证汇总

| 验收层级 | PASS | FAIL | BLOCKED | NOT APPLICABLE | 备注 |
|---|---:|---:|---:|---:|---|
| Phase 1 回归单元测试 | 19 | 0 | 1 | 0 | `tests.test_phase1.Foundation.test_legacy` 按冻结协议保持 BLOCKED |
| Phase 2 自动化单元测试 | 17 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3A 单元测试 | 14 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3B 单元测试 | 15 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3C 单元测试 | 15 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 4 新增单元测试 | 10 | 0 | 0 | 0 | WW 退化、B5 强对偶/单调性/$\Gamma=0$、MOQ/包装/预算、引擎集成与防泄露 |
| **单元测试合计** | **90** | **0** | **1** | **0** | 详见 `unit_results.csv` 与 `phase*_unittest.log` |
| Task 2 Phase 3C WW Oracle 退化验算 | 24 | 0 | 0 | 0 | 12 组合成 + 12 个 CA_1 M5 SKU（Period 200–223），最大绝对误差 `3.638e-12` |
| Task 3 B5 强对偶与单调性验证 | 35 | 0 | 0 | 0 | 5 组 2–3 SKU 实例（Lost Sales & Backorder），$\Gamma=0$ 差 `7.11e-15`，强对偶 vs 顶点穷举差 `1.42e-14` |
| Task 4 信息公平性与防未来泄露校验 | 30 | 0 | 0 | 0 | 3 截面 × 2 未来字段 × 5 策略，采购量差 `0.0`、目标差 `0.0` |
| Task 5 Period 200 MILP 截面校验 | 8 | 0 | 0 | 0 | B4 + 7 档 B5 全部 `OPTIMAL`，100% 合法且零超预算 |
| Task 5 8 周滚动引擎集成轨迹（Period 200–207） | 11 | 0 | 0 | 0 | 7 条 Lost Sales + 4 条 Backorder，88/88 步 `OPTIMAL`，守恒/预算/仓容误差均为 `0`，账务误差 $\le 1.25\times 10^{-12}$ |
| 代码静态检查（Ruff） | 1 | 0 | 0 | 0 | `src/optimization`、`tests/test_phase4.py`、`phase4` 零告警 |
| 受保护上游文件 SHA-256 校验 | 596 | 0 | 0 | 0 | 原始 233 + Phase 0 (107) + Phase 1 (67) + Phase 2 (48) + Phase 3A (55) + Phase 3B (51) + Phase 3C (35) 全部一致 |

## 2. 只读完整性与复现命令

只读完整性核查命令（在项目根目录执行）：

```powershell
D:\anaconda\python.exe -B -m phase2.delivery --verify
D:\anaconda\python.exe -B -m phase3a.delivery --verify
D:\anaconda\python.exe -B -m phase3b.delivery --verify
D:\anaconda\python.exe -B -m phase3c.delivery --verify
D:\anaconda\python.exe -B -m phase4.delivery --verify
```

完整隔离复跑命令（仅读写 `phase4/` 目录，不改写任何旧阶段冻结目录）：

```powershell
D:\anaconda\python.exe -B -m phase4.validation
D:\anaconda\python.exe -B -m phase4.study
D:\anaconda\python.exe -B -m phase4.figures
D:\anaconda\python.exe -B -m phase4.checks
D:\anaconda\python.exe -B -m phase4.delivery
D:\anaconda\Scripts\ruff.exe check src/optimization tests/test_phase4.py phase4
```
