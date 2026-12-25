# Phase 3C 阶段交付报告 — Wagner–Whitin 动态规划验算工具（Verification Oracle）

> **定位声明**：本阶段实现的 Wagner–Whitin（WW）动态规划**不作为**主回测竞争策略接入在线经营引擎，而是作为**独立、精确的离线数学验算基准（Verification Oracle）**，用于在退化单商品确定性场景下为 Phase 4 确定性 MILP（B4）与 Phase 6 拉格朗日单品子问题提供零误差黄金对照。

---

## 1. 模块架构与契约对齐

新增独立包 `src/dp/`（不修改任何既有 `src/` 模块与历史冻结目录）：
- [`src/dp/wagner_whitin.py`](../src/dp/wagner_whitin.py)：核心 $O(T^2)$ 前向动态规划求解器 `solve_wagner_whitin`，直接原生接受 [`SimplifiedLotSizing`](../src/simulation/offline_contracts.py) 契约及扩展契约 `WagnerWhitinProblem`（支持按期变动成本 $c_t, K_t, h_t$、非零初始库存 $I_0 \ge 0$ 精确冲减与期初结转持有费计入、可选 `include_purchase` 与 `terminal_inventory_zero` 开关），输出包含总成本与三项分拆、订货计划、库存轨迹、再生点、完整 DP 值表、回溯指针与上三角状态转移表的不可变 `WagnerWhitinSolution`。
- [`src/dp/enumeration.py`](../src/dp/enumeration.py)：无 MILP 依赖的独立小规模穷举验算器，同时提供再生点子集穷举 `enumerate_regeneration_plans`（最高 $2^T$）与不预设 ZIO 的全整数动作空间穷举 `enumerate_integer_actions`。
- [`src/dp/validation.py`](../src/dp/validation.py)：独立成本重算、库存守恒检验、冲减后 ZIO 检验（$\tilde{I}_{t-1} q_t = 0$）、零需求期无故下单检验以及严格按 [`phase2/future_solver_validation_protocol.md`](../phase2/future_solver_validation_protocol.md) 预登记公式实现的 `compare_objectives` 容限判定器。
- [`tests/test_phase3c.py`](../tests/test_phase3c.py)：15 项自动化单元测试。

**非平稳成本保护**：`check_non_speculative` 逐期校验无投机条件 $c_t + h_t \ge c_{t+1}$；默认模式（`allow_speculative=False`）下若违背则显式抛出 `SpeculativeCostError`；仅在显式开启 `allow_speculative=True` 时运行通用凹批量 DP 并在结果中写入 `is_non_speculative=False` 与警告记录。

---

## 2. 三层独立数学验证结果

### 2.1 Task 2：13 组手算经典与边界案例（[`hand_calculation_cases.csv`](hand_calculation_cases.csv)）
覆盖教科书 4 期标准案例、6 期季节性案例、全零需求、间歇零需求（前导/中间/尾部零需求）、$K=0$ 退化逐期按需、$h=0$ 退化首正需求期一次买齐、大 $K$ 合并采购、小 $K$ 逐期采购、$I_0 = 7$ 多期冲减与结转持有费、单期 $T=1$、成本等价多最优解、非平稳无投机成本 $c_t$ 及 `include_purchase=False` 口径对照。
- 结果：**13 / 13 PASS**，与人工手算目标值及再生点穷举值的最大绝对误差均为 **`0.000e+00`**。

### 2.2 Task 3：60 组独立穷举验算（[`enumeration_validation.csv`](enumeration_validation.csv)）
在 $T \in [3, 10]$ 覆盖平稳、季节性、间歇零需求、高/低 $K/h$ 比值及 $I_0 > 0$ 等 6 类机制：
- **45 组**再生点子集穷举（$T \in [3, 10]$）+ **15 组**双穷举（$T \in [3, 5]$，同时运行再生点穷举与**不预设 ZIO 的全整数动作空间穷举**，累计评估 `4,907` 个再生计划与 `1,037` 个全整数动作向量）。
- 结果：**60 / 60 PASS**，再生点穷举与全整数动作穷举的最大绝对误差与相对误差均为 **`0.000e+00`**，严格满足预登记容限 $|J_{\text{DP}} - J_{\text{Enum}}| \le 10^{-8} + 10^{-10}\max(|J_{\text{DP}}|, |J_{\text{Enum}}|)$，并从实证层面独立验证了 ZIO 性质本身的全局最优性。

### 2.3 Task 4：500 组随机化性质验证与 $O(T^2)$ 复杂度标定（[`randomized_validation.csv`](randomized_validation.csv) / [`complexity_benchmark.csv`](complexity_benchmark.csv)）
固定随机种子覆盖 $T \in [1, 104]$ 周、不同 $K/h$ 比例（含 $K=0, h=0$）、最高 75% 零膨胀及全零需求、以及 `174` 组非零初始库存 $I_0 > 0$ 实例：
- **500 / 500 PASS**：
  - 库存守恒最大误差：`5.684e-14`（容限 $10^{-10}$）；
  - 期末库存与契约一致率：`100%`；
  - 冲减初始库存后最大 ZIO 乘积 $\max |\tilde{I}_{t-1} q_t|$：`0.0`；
  - 零净需求期无故触发固定订货费次数：`0`；
  - 成本独立重算最大误差：`0.0`（DP 末值误差 $\le 2.91\times 10^{-10}$，相对误差 $< 10^{-14}$）；
  - 确定性与重复运行一致性：`500 / 500` 比特级完全一致。
- **$O(T^2)$ 复杂度实测**（每规划期 40 次独立计时，纯 Python）：

| 规划期 $T$（周） | $T^2$ | 平均耗时（ms） | 中位耗时（ms） | P95 耗时（ms） | 单位 $\mu\text{s}/T^2$ |
|---:|---:|---:|---:|---:|---:|
| 12 | 144 | 0.1467 | 0.1437 | 0.1569 | 1.0186 |
| 24 | 576 | 0.3509 | 0.3496 | 0.3627 | 0.6091 |
| 36 | 1,296 | 0.6484 | 0.6470 | 0.6584 | 0.5003 |
| 52 | 2,704 | 1.1715 | 1.1711 | 1.2125 | 0.4332 |
| 78 | 6,084 | 2.3300 | 2.3165 | 2.3814 | 0.3830 |
| 104 | 10,816 | 3.8595 | 3.9122 | 3.9568 | 0.3568 |

二次多项式拟合 $R^2 = 0.999992$，随 $T$ 增大每单位 $T^2$ 摊销常数开销趋于稳定（$\approx 0.35\ \mu\text{s}/T^2$），确认严格 $O(T^2)$ 复杂度。

---

## 3. Task 5：CA_1 12 SKU M5 简化离线基准（供 Phase 4 验算）

> **严格边界声明**：本基准基于 Phase 1 冻结的 Validation 历史切片（Period `200–223`，共 24 周，经 `src.freeze.load_frozen` 读取，**零触碰封存 Testing Period 226–277**），假设 $L=0, I_0=I_T=0$、无共享预算/仓容与 MOQ 约束。**仅作为 Phase 4 退化确定性 MILP（B4）的离线验算黄金基准，不代表真实可实现的在线预测策略。**

全部 12 SKU 汇总结果（详见 [`m5_simplified_oracle_benchmarks.csv`](m5_simplified_oracle_benchmarks.csv)）：

| SKU | 24 周总需求 | 零需求周数 | 固定费 $K$ | 持有费 $h$ | 最优总成本 $J^*$（含采购） | 非采购运营成本（$K+h$） | 固定费合计 | 持有费合计 | 订货次数 | 订货周期（周） | 中位求解耗时（ms） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FOODS_2_197` | 3,118 | 0 | $37.19 | $0.0118 | $7,906.49 | $236.21 | $148.75 | $87.46 | 4 | 6.0 | 0.3494 |
| `FOODS_3_080` | 2,752 | 0 | $16.11 | $0.0061 | $3,573.55 | $106.03 | $48.32 | $57.71 | 3 | 8.0 | 0.3486 |
| `FOODS_3_090` | 8,134 | 7 | $61.76 | $0.0053 | $9,339.85 | $311.11 | $185.27 | $125.84 | 3 | 8.0 | 0.3518 |
| `FOODS_3_252` | 6,697 | 0 | $41.59 | $0.0057 | $8,190.40 | $254.45 | $124.77 | $129.69 | 3 | 8.0 | 0.3495 |
| `FOODS_3_318` | 1,147 | 11 | $9.74 | $0.0053 | $1,310.12 | $36.95 | $19.47 | $17.48 | 2 | 12.0 | 0.3507 |
| `FOODS_3_541` | 1,722 | 5 | $13.40 | $0.0036 | $1,348.09 | $56.59 | $26.80 | $29.79 | 2 | 12.0 | 0.3482 |
| `FOODS_3_555` | 3,478 | 0 | $18.36 | $0.0061 | $4,507.96 | $125.68 | $73.44 | $52.25 | 4 | 6.0 | 0.3463 |
| `FOODS_3_586` | 7,101 | 0 | $45.26 | $0.0061 | $9,230.23 | $282.97 | $135.77 | $147.21 | 3 | 8.0 | 0.3482 |
| `FOODS_3_587` | 4,471 | 0 | $25.58 | $0.0089 | $8,516.36 | $200.30 | $102.30 | $98.00 | 4 | 6.0 | 0.3477 |
| `FOODS_3_635` | 1,112 | 5 | $11.73 | $0.0036 | $875.16 | $41.16 | $23.47 | $17.69 | 2 | 12.0 | 0.3471 |
| `FOODS_3_714` | 4,421 | 0 | $24.30 | $0.0057 | $5,395.33 | $156.45 | $72.89 | $83.55 | 3 | 8.0 | 0.3463 |
| `FOODS_3_808` | 1,391 | 5 | $10.47 | $0.0036 | $1,087.03 | $43.78 | $20.94 | $22.84 | 2 | 12.0 | 0.3508 |
| **12 SKU 合计 / 中位** | **45,544** | **33** | — | — | **$61,280.57** | **$1,851.68** | **$982.18** | **$869.50** | **35 次（均 2.92）** | — | **中位 0.3484 / 合计 4.1848** |

经济结构观察：12 个 SKU 的固定订货费（`$982.18`，占非采购成本 `53.04%`）与持有费（`$869.50`，占 `46.96%`）呈现经典的近似均衡特征；间歇需求商品（如 `FOODS_3_318` 含 11 个零需求周）在闲置周严格保持零订货、仅于第 206 与 221 周触发 2 次订货。

研究图表（均含 PNG、SVG 与底层 CSV）：
- Figure 1：[`figures/01_ww_sawtooth_trajectories.png`](figures/01_ww_sawtooth_trajectories.png)（对比平稳商品 `FOODS_3_587` 与间歇商品 `FOODS_3_318` 的最优补货时机、锯齿库存与 ZIO 触零点）
- Figure 2：[`figures/02_complexity_and_cost_breakdown.png`](figures/02_complexity_and_cost_breakdown.png)（$T=12\text{–}104$ 周实测 $O(T^2)$ 缩放曲线及 12 SKU 固定费与持有费拆解）

---

## 4. Phase 4（确定性/鲁棒 MILP）接入说明

Phase 4 在构建确定性 MILP（B4）及退化验算套件时，可直接读取 [`phase3c/phase4_input_manifest.json`](phase4_input_manifest.json)：
1. **契约构造**：对每个单品退化实例（$L=0, I_0=I_T=0$、关闭共享预算/仓容/MOQ/缺货），统一构造 `src.simulation.offline_contracts.SimplifiedLotSizing(demand, purchase_cost, fixed_order_cost, holding_cost, include_purchase)`。
2. **Oracle 求解与对比**：调用 `sol_dp = src.dp.solve_wagner_whitin(spec)` 获取黄金基准 $J_{\text{DP}}$，将退化后的 Gurobi MILP 目标值 $J_{\text{MILP}}$（须为已证最优 `OPTIMAL`、原始可行且期末库存为 0）传入 `src.dp.compare_objectives(sol_dp.total_cost, j_milp)`，严格核验 $|J_{\text{DP}} - J_{\text{MILP}}| \le 10^{-8} + 10^{-10}\max(|J_{\text{DP}}|, |J_{\text{MILP}}|)$。
3. **12 SKU M5 基准直接复核**：直接加载 `phase3c/m5_simplified_oracle_benchmarks.csv` 中全部 12 SKU 的 Period `200–223` 需求序列与 `optimal_total_cost` / `optimal_cost_excl_purchase`，作为 Phase 4 B4 退化模式的首批真实 M5 黄金回归测试集。
4. **Phase 6 乘子扩展预留**：当拉格朗日乘子引入按期变动有效成本 $(c_t^{\text{eff}}, h_t^{\text{eff}})$ 时，先调用 `src.dp.check_non_speculative(c_eff, h_eff)` 核查逐期非负性与无投机条件；若违背则改用通用枚举/MILP 或显式开启带告警的凹批量 DP。
