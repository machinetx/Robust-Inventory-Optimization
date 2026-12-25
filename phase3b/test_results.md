# Phase 3B 测试与完整性保护记录

运行环境：`D:\anaconda\python.exe`（Python `3.13.9`，NumPy `2.4.6`，pandas `2.3.3`，SciPy `1.16.3`，PyArrow `21.0.0`，Matplotlib `3.10.6`，ruff `0.12.0`）。未升级或安装任何依赖，未读取封存 Testing 数据（Period `226–277`）。新增代码仅位于 `src/allocation/`、`tests/test_phase3b.py` 与 `phase3b/`。

## 1. 测试与验证汇总

| 验收层级 | PASS | FAIL | BLOCKED | NOT APPLICABLE | 备注 |
|---|---:|---:|---:|---:|---|
| Phase 1 回归单元测试 | 19 | 0 | 1 | 0 | `tests.test_phase1.Foundation.test_legacy` 按冻结协议保持 BLOCKED |
| Phase 2 自动化单元测试 | 17 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3A 单元测试 | 14 | 0 | 0 | 0 | 原始断言零改动 |
| Phase 3B 新增单元测试 | 15 | 0 | 0 | 0 | 契约、15 组手算、R1/R2 数学与非凸、B1 Strict/Flexible、仓容模式、8 周引擎集成与防泄露 |
| **单元测试合计** | **65** | **0** | **1** | **0** | 详见 `unit_results.csv` 及 `phase*_unittest.log` |
| Task 7.1 手算逐值核验（15 组案例） | 53 | 0 | 0 | 0 | 最大绝对误差 $4.55\times 10^{-13}$（容差 $10^{-9}$ / 整件 $0$） |
| Task 7.2 小规模独立穷举验证 | 40 | 0 | 0 | 0 | 2–5 SKU 纯穷举（无 MILP）；保留 13 组 R2 次优与 2 组 R2 < R1 案例 |
| Task 8 随机化性质验证（14 项性质） | 1,000 | 0 | 0 | 0 | 1–100 SKU 全覆盖，含 Phase 2 `Engine.submit_orders` 严格验收 |
| Task 9 信息公平性指纹校验 | 130 | 0 | 0 | 0 | 5 截面 × 10 组合 + 8 滚动周 × 10 组合，同周期外生哈希唯一 |
| Task 9 未来销量/价格扰动检验 | 100 | 0 | 0 | 0 | 10 组合 × 2 字段 × 5 区间，无未来泄露 |
| Task 9 滚动集成轨迹独立审计 | 30 | 0 | 0 | 0 | 240 周步 / 2,880 商品周，守恒/预算/仓容误差均为 0 |
| 代码静态检查（Ruff） | 1 | 0 | 0 | 0 | `src/allocation/`、`tests/test_phase3b.py`、`phase3b/*.py` 零告警 |
| 受保护上游文件 SHA-256 校验 | 510 | 0 | 0 | 0 | 原始 233 + Phase 0 (107) + Phase 1 (67) + Phase 2 (48) + Phase 3A (55) 全部一致 |

## 2. 上游只读保护与复核命令

`phase3b/checks.py` 在执行回归测试时通过只读 CSV 守卫（禁止读取 `m5_subset_weekly.csv`、`sales_train_validation.csv` 及任何非训练期原始销售/价格行）与 `phase3b/` 临时目录隔离，确保 `phase0/`、`phase1/`、`phase2/`、`phase3a/` 目录及内容零变动。

只读完整性验证命令（在项目根目录执行）：

```powershell
D:\anaconda\python.exe -B -m phase2.delivery --verify
D:\anaconda\python.exe -B -m phase3a.delivery --verify
D:\anaconda\python.exe -B -m phase3b.delivery --verify
```

完整隔离复跑命令（重建 `phase3b/` 派生产物，不改写任何旧阶段目录）：

```powershell
D:\anaconda\python.exe -B -m phase3b.validation
D:\anaconda\python.exe -B -m phase3b.study
D:\anaconda\python.exe -B -m phase3b.figures
D:\anaconda\python.exe -B -m phase3b.checks
D:\anaconda\python.exe -B -m phase3b.delivery
```
