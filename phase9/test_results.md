# Phase 9 测试与全链路封版核验记录

- **执行环境**：`D:\anaconda\python.exe -B`（Python `3.13.9`，`gurobipy 13.0.3` 静默本地环境）
- **核验范围**：Phase 1（19 允许项 + `test_legacy` 保持 `BLOCKED`）+ Phase 2–8 全部回归单测 + 新增 Phase 9 终测单测（[`tests/test_phase9.py`](../tests/test_phase9.py)）+ Phase 0–8 受保护冻结文件 SHA-256 完整性审计 + `phase2`–`phase9` 全链路 `--verify` + Ruff 静态检查。

---

## 1. 全套自动化单测结果（[`unit_results.csv`](unit_results.csv)）

| 测试套件 | 测试数 | 通过（PASS） | 失败（FAIL） | 阻断（BLOCKED） | 状态 |
|---|---:|---:|---:|---:|:---:|
| `tests/test_phase1.py` | `20` | `19` | `0` | `1` (`test_legacy`) | **PASS** |
| `tests/test_phase2.py` | `17` | `17` | `0` | `0` | **PASS** |
| `tests/test_phase3a.py` | `14` | `14` | `0` | `0` | **PASS** |
| `tests/test_phase3b.py` | `15` | `15` | `0` | `0` | **PASS** |
| `tests/test_phase3c.py` | `15` | `15` | `0` | `0` | **PASS** |
| `tests/test_phase4.py` | `10` | `10` | `0` | `0` | **PASS** |
| `tests/test_phase5.py` | `8` | `8` | `0` | `0` | **PASS** |
| `tests/test_phase6.py` | `8` | `8` | `0` | `0` | **PASS** |
| `tests/test_phase7.py` | `8` | `8` | `0` | `0` | **PASS** |
| `tests/test_phase8.py` | `8` | `8` | `0` | `0` | **PASS** |
| **`tests/test_phase9.py`（新增）** | **`8`** | **`8`** | **`0`** | **`0`** | **PASS** |
| **合计** | **`131`** | **`130`** | **`0`** | **`1`** | **ALL PASS** |

### 新增 `tests/test_phase9.py` 8 项核心断言覆盖
1. `test_01_read_only_unseal_integrity_and_warm_start_parity`：核验 Period `1–225` 与冻结 `selected_sales.parquet` 比特级完全一致，Testing 精确覆盖 52 个完整零售周（`226–277`，`2015-05-23` 至 `2016-05-20`），零缺价，且暖启动初态（现货 `2,602` + 到货在途 `2,602`）与冻结商品参数同 Validation 100% 一致。
2. `test_02_online_causal_window_zero_future_leakage`：验证在线 `DecisionContext` 严格仅暴露已收盘窗口 `[t-24, t-1]`，零未来信息泄露，并严格拒绝第 `278` 残周访问。
3. `test_03_live_testing_rollout_zero_audit_violations`：在 Testing 前 4 周实时执行 `B0+R1`、`B4`、`B5`，核验零库存守恒误差、零超预算、零超仓、会计误差 $\le 10^{-8}$ 及全部 `OPTIMAL`。
4. `test_04_testing_52w_summary_zero_violations_and_b6_dominance`：核验 `testing_52w_summary.csv` 全部 20 条 52 周轨迹零审计违规，且 `B6_Oracle` 在 Lost Sales 与 Backorder 双模式严格支配全部在线策略（`milp_vs_engine_profit_diff <= 1e-6`）。
5. `test_05_lagrangian_52w_out_of_time_stability`：核验 `Lagrangian_B5_G1.0_K1.0` 在全部 52 周 Testing 期上 `0/52` 弱对偶违背（每步 `dual_lb <= primal_ub`）且子问题模型全程复用。
6. `test_06_value_decomposition_arithmetic_identity`：验证 Validation 与 Testing 双模式下 `JOV + VOR + EVPI == B6 - B1-Flex+R1` 精确成立（误差 $\le 10^{-6}$）。
7. `test_07_managerial_verification_zero_violations`：核验 `testing_managerial_verification.csv` 全部 9 组 52 周反事实回测零违规。
8. `test_08_final_deliverables_and_figures_present`：核验 4 张终测图表（PNG/SVG）与 3 份封版文档完整就绪。

---

## 2. 冻结文件完整性与代码静态检查

- **Phase 0–8 受保护冻结文件 SHA-256 核查**（[`integrity.csv`](integrity.csv)）：**`820 / 820 PASS`**（原始课程文件、外部数据、`configs/`、根目录 `README.md`/`requirements.txt`、冻结 `src/` 与 `phase0`–`phase8` 目录文件集合与哈希 100% 零改动）。
- **全链路交付校验**：`phase2`、`phase3a`、`phase3b`、`phase3c`、`phase4`、`phase5`、`phase6`、`phase7`、`phase8`、`phase9` 全部 `--verify` **PASS**。
- **Ruff 静态检查**（`src/final_evaluation`、`phase9`、`tests/test_phase9.py`）：**All checks passed!（0 报错）**。
