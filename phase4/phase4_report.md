# Phase 4 阶段交付报告 — 确定性 MILP（B4）与 Bertsimas–Sim 鲁棒 MILP（B5）重构

> **研究边界声明**：本阶段严格限定于 Validation 期间（Period `200–207` 8 周滚动验证与 Period `200` 静态截面），全程调用 Phase 2 `Engine` 执行与审计，未修改任何冻结目录、冻结参数或历史测试，未触碰封存 Testing 数据（Period `226–277`），亦未提前开发 Phase 5（保守性差距专题研究）或 Phase 6（拉格朗日分解）。

---

## 1. 核心建模重构与新增代码清单

新增独立优化包 `src/optimization/` 与测试文件 `tests/test_phase4.py`（未修改既有 `src/` 冻结代码）：
- [`src/optimization/contracts.py`](../src/optimization/contracts.py)：定义不可变配置与求解诊断契约（`SolverConfig`, `OptimizationConfig`, `ForecastHorizon`, `MILPProblemInput`, `MILPSolution`, `SolveDiagnostics`）。
- [`src/optimization/forecast_inputs.py`](../src/optimization/forecast_inputs.py)：严格仅由 `DecisionContext`（`[t-24, t-1]` 历史窗口）构造 24 周样本均值 $\bar{d}_{i,\tau}$、样本标准差波动半宽 $\hat{d}_{i,\tau} = \sigma_{i,t}$、既有在途到货映射与冻结资源输入，绝不读取未来销量或价格。
- [`src/optimization/deterministic_milp.py`](../src/optimization/deterministic_milp.py)：B4 多商品多周期联合补货 MILP（默认 $H=8$ 周），完整纳入提前期 $L_i$、在手/在途/旧欠交状态转移、Lost Sales / Backorder 双模式、MOQ、包装倍数、整数性、共享变动采购预算（不含固定费 $K_i$）、期末与到货峰值共享仓容、紧致 Big-$M$ 及与 Phase 2 严格等价的终端调整运营损失目标（消除 Phase 0 截断清仓扭曲）；并通过同一建模器提供 `solve_simplified_lot_sizing_milp` 退化验算桥接。
- [`src/optimization/robust_milp.py`](../src/optimization/robust_milp.py)：B5 Bertsimas–Sim 鲁棒 MILP，采用**按 SKU 时间维预算不确定集** $\mathcal{U}_i(\Gamma) = \{z_i \in [-1,1]^H : \sum_s |z_{i,s}| \le \Gamma\}$（彻底修复 Phase 0 全局 $\Gamma$ 饱和缺陷并保障 Phase 6 SKU 级可分离性），通过 LP 强对偶引入连续对偶变量 $(p_{i,\tau}, \pi_{i,\tau,s})$ 线性化为确定性等价 MILP；同时提供无对偶变量的独立极端顶点穷举求解器 `solve_robust_milp_vertex_enumeration` 用于 Task 3 验算。
- [`src/optimization/rolling_policy.py`](../src/optimization/rolling_policy.py)：`MILPRollingPolicy` 适配器，每期仅提取当期决策 $q_{i,0}^*$ 经 `verify_order_legality` 核验后直接提交给 Phase 2 `run_period` / `Engine.submit_orders`。
- [`src/optimization/validation.py`](../src/optimization/validation.py)：合法性校验、Phase 3C WW Oracle 交叉核验、强对偶顶点核验与 $\Gamma$ 单调性检验工具。
- [`tests/test_phase4.py`](../tests/test_phase4.py)：10 项覆盖契约、数学等价性、引擎滚动集成与防未来泄露的自动化单测。

详细数学推导见 [`milp_formulation.md`](milp_formulation.md) 与 [`robust_milp_formulation.md`](robust_milp_formulation.md)。

---

## 2. 数学正确性与信息防泄露验证（Tasks 2 – 4）

### 2.1 Task 2：Phase 3C Wagner–Whitin Oracle 退化验算（[`ww_oracle_validation.csv`](ww_oracle_validation.csv)）
将 B4 退化为 `SimplifiedLotSizing`（单 SKU、$L=0, I_0=I_T=0$、无缺货与资源/MOQ 约束，`MIPGap=0.0`），测试 **12 组合成退化实例 + 全部 12 个 CA_1 M5 SKU（Period 200–223）** 共 24 例：
- **24 / 24 PASS**，全部达到 Gurobi 证明最优（`OPTIMAL`）、原始可行且期末库存为 0。
- **全部 24 例最大绝对误差 = `3.638e-12`**（12 SKU M5 基准最大绝对误差 **`3.638e-12`**，最大相对误差 `3.895e-16`），远严格于预登记容限 $10^{-8} + 10^{-10}\max(|J_{\text{DP}}|, |J_{\text{MILP}}|)$。

### 2.2 Task 3：B5 强对偶等价性、$\Gamma=0$ 退化与单调性验证（[`robust_math_validation.csv`](robust_math_validation.csv)）
在 5 组 2–3 SKU、$T \in [3, 5]$ 多商品实例（含 Lost Sales 与 Backorder、混合提前期 $L_i \in \{1, 2\}$、紧预算、MOQ 与包装倍数）上扫描整数与分数 $\Gamma \in [0, H]$ 共 **35 组测试**（`MIPGap=0.0`）：
- **$\Gamma=0$ 精确退化为 B4**：5/5 实例最大目标差 **`7.105e-15`**（机器浮点精度级别）。
- **LP 强对偶 vs. 原问题极端顶点穷举**：35/35 全部 `OPTIMAL`，最大绝对差 **`1.421e-14`**，独立验证强对偶线性化零误差成立。
- **$\Gamma$ 单调性**：35/35 满足 $J_{\text{B5}}(\Gamma_1) \le J_{\text{B5}}(\Gamma_2)$，无任何非单调异常。

### 2.3 Task 4：信息公平性与防未来泄露验证（[`information_parity.csv`](information_parity.csv)）
在 Period `200, 203, 207` 对 $t$ 期及之后的 `observed_sales` 与 `selling_price` 施加大幅未来扰动，覆盖 B4 与 B5（Lost Sales / Backorder 共 5 种策略 × 3 期 × 2 扰动字段 = **30 组测试**）：
- **30 / 30 PASS**：外生哈希 100% 一致，当期采购量最大差异 = **`0.0`**，目标值最大差异 = **`0.0`**。

---

## 3. 冻结真实数据集成结果（Task 5：Period 200 & 8 周滚动 Validation）

统一求解配置：`HORIZON = 8` 周、`SolverConfig(mip_gap=0.01, time_limit_seconds=20.0, threads=4, seed=42)`，通过 Phase 2 `Engine` 执行 8 周滚动验证（Period `200–207`，共 11 条完整轨迹 / 88 次单步 MILP 求解）。

### 3.1 Period 200 静态截面摘要（[`period200_milp_comparison.csv`](period200_milp_comparison.csv)）
- B4（$\Gamma=0$）与全部 B5 档位（$\Gamma \in \{0, 0.5, 1, 2, 3, 5, 7\}$）均达到 `OPTIMAL`（Gap `0.83%–1.00%`），预算利用率 **`99.28%–100.00%`**（支出 `$3,444.98–$3,470.00` $\le \$3,470.12$）。
- 相较 Phase 3B 的 B0/B3（12 SKU 全下单，当周固定费 `$315.47`）及 R2 单周期近视行为（Period 200 仅支出 `$1,483.26` 预算利用率 `42.74%`），B4/B5 主动在首周将预算集中错峰投放给 `5–8` 个商品（当周固定费 `$106.96–$194.16`），内部 8 周鲁棒最坏损失随 $\Gamma$ 从 `$825.00` 严格单调增至 `$1,860.28`。

### 3.2 8 周滚动集成对照（Period 200–207，[`rolling_integration.csv`](rolling_integration.csv)）

**主模式：Lost Sales（与 Phase 3B `budget_only` 冻结基线同口径对照）**

| 策略 | 8 周经济利润（USD） | 固定订货费（USD） | 持有费（USD） | 微观满足率 | 失销量（件） | 延期收货（件） | 平均单步耗时（s） | 最大 MIPGap | 审计状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 3B `B0` (R1/R2) | $4,272.38 | $2,236.37 | $144.26 | 99.74% | 40 | 0 | 0.002 | — | PASS |
| Phase 3B `B3` (R1/R2) | $4,308.64 | $2,196.08 | $148.66 | 99.74% | 39 | 0 | 0.001 | — | PASS |
| Phase 3B `B1-Strict+R1` | $4,791.45 | $324.54 | $253.40 | 81.02% | 2,882 | 5,337 | 0.001 | — | PASS |
| Phase 3B `B2+R2` / `B1-Flex+R2` | $4,986.52 | $1,487.86 | $130.96 | 98.97% | 157 | 0 | 0.008 | — | PASS |
| Phase 3B `B1-Flex+R1`（Phase 3B 最优） | $5,137.67 | $1,249.31 | $219.46 | 99.26% | 112 | 6,205 | 0.002 | — | PASS |
| **Phase 4 `B4`（$\Gamma=0.0$）** | **$5,389.43** | **$728.35** | **$238.38** | **96.01%** | **606** | **1,885** | **0.747** | **0.97%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=0.5$）** | **$5,532.58** | **$799.11** | **$226.92** | **98.45%** | **235** | **2,116** | **1.675** | **1.00%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=1.0$）** | **$5,564.86** | **$823.71** | **$226.91** | **99.20%** | **122** | **2,283** | **2.539** | **1.00%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=2.0$）** | **$5,516.48** | **$880.46** | **$224.88** | **99.25%** | **114** | **2,051** | **2.278** | **1.00%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=3.0$）** | **$5,509.40** | **$857.23** | **$231.60** | **98.87%** | **172** | **171** | **2.919** | **1.00%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=5.0$）** | **$5,372.08** | **$754.52** | **$234.36** | **95.05%** | **751** | **1,903** | **2.554** | **1.00%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=7.0$）** | **$5,298.59** | **$805.57** | **$227.35** | **95.38%** | **701** | **2,714** | **2.503** | **1.00%** | **PASS (8/8 OPT)** |

**辅助模式：Backorder（终端调整经济利润，Period 200–207）**

| 策略 | 终端调整利润（USD） | 固定订货费（USD） | 持有费（USD） | 微观满足率 | 期末欠交（件） | 平均单步耗时（s） | 最大 MIPGap | 审计状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 3B `B2+R2` | $4,246.87 | $1,130.77 | $112.84 | 91.85% | 309 | 0.010 | — | PASS |
| Phase 3B `B1-Flex+R1`（Phase 3B 最优） | $5,144.28 | $1,249.31 | $218.37 | 98.51% | 0 | 0.002 | — | PASS |
| **Phase 4 `B4`（$\Gamma=0.0$）** | **$5,028.64** | **$688.61** | **$222.57** | **93.12%** | **218** | **0.569** | **1.00%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=1.0$）** | **$5,533.80** | **$803.52** | **$222.13** | **97.25%** | **0** | **1.697** | **0.94%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=2.0$）** | **$5,585.29** | **$788.93** | **$224.74** | **98.17%** | **0** | **3.722** | **1.00%** | **PASS (8/8 OPT)** |
| **Phase 4 `B5`（$\Gamma=3.0$）** | **$5,418.90** | **$897.80** | **$222.51** | **96.60%** | **0** | **2.357** | **0.99%** | **PASS (8/8 OPT)** |

---

## 4. 核心发现与客观局限（严禁隐瞒不利发现）

1. **多周期联合优化有效破解 Phase 3B 近视困局**：在 Lost Sales 模式下，B4 与 B5 将 8 周固定订货费由 B0/B3 的 `$2,196–$2,236` 与 R2 的 `$1,488` 大幅压缩至 **`$728–$880`**（降幅 `41%–67%`），在保持高满足率的同时将 8 周经济利润提升至 **`$5,564.86`**（`B5 G=1.0`，较 Phase 3B 最优策略 `B1-Flex+R1` 高 `+$427.19`，较 `B2+R2` 高 `+$578.34`，较 `B0` 高 `+$1,292.48`）。
2. **鲁棒缓冲的倒 U 型保守性权衡已清晰显现**：
   - 确定性 B4（$\Gamma=0$）按均值排产无安全缓冲，Lost Sales 满足率仅 `96.01%`（失销 606 件），Backorder 模式下期末残留欠交 218 件，终端调整利润（`$5,028.64`）甚至低于 Phase 3B `B1-Flex+R1`（`$5,144.28`）。
   - 适度鲁棒保护（$\Gamma \in [1.0, 2.0]$）在两种模式下均取得显著正向收益：Lost Sales 在 $\Gamma=1.0$ 达到峰值利润 `$5,564.86`（满足率 `99.20%`），Backorder 在 $\Gamma=2.0$ 达到峰值调整利润 `$5,585.29`（期末欠交清零，较 B4 高 `+$556.65`）。
   - **不利发现（过度保守退化）**：当 $\Gamma \ge 5.0$（逼近全盒最坏界 $\Gamma=7.0$）时，受限于 `$3,470.12` 的周预算天花板，过度保护迫使模型把稀缺预算过度倾泻给高方差商品，反而挤出其余商品补货，导致 Lost Sales 利润跌至 `$5,298.59`（低于确定性 B4 的 `$5,389.43`）、满足率滑落至 `95.05%–95.38%`。
3. **不利发现（真实低需求波动触发的延期收货）**：尽管 MILP 内部显式施加了到货峰值硬仓容约束且内部松弛 `cap_slack = 0.0`，实际滚动执行中仍有 `171–2,714` 件延期收货（`deferred_receipt_rate = 0.96%–13.42%`，远低于 Phase 3B `B1/B2+R1` 的 `25%–30%`）。根因在于 MILP 基于名义需求 $\bar{d}$ 预估下周到货时剩余仓容，而当某周真实销量显著低于 $\bar{d}$（如间歇零需求周）时，实际现货偏高导致下周计划到货临时触碰 `7,788.5` 硬仓容上限并由 Phase 2 FIFO 安全顺延（全过程零仓容违规）。
4. **不利发现（单体 MILP 精细 Gap 长尾现象）**：在 1% `MIPGap` 下全部 88 步均于 `0.57–3.72 s`（单步最慢 `16.30 s`）证明最优；但将 `MIPGap` 收紧至 `0.01%`（`1e-4`）时，即使仅 12 SKU × $H=8$ 也会因周预算背包对称性出现 `>15 s` 分支定界长尾。这一计算瓶颈直接构成 Phase 6 拉格朗日分解（RQ2）的核心研究动机。
5. **零违规审计**：全部 11 条轨迹（88 周步 / 1,056 商品周）的 `balance_error = 0`、`budget_violation = 0`、`capacity_violation = 0`、`accounting_error <= 1.25e-12`。

---

## 5. 静态研究图表与 Phase 5 接入指引

3 张静态图表（均存至 `phase4/figures/`，含 PNG、SVG 与底层 CSV）：
- Figure 1：[`figures/01_rolling_profit_fixed_fill_comparison.png`](figures/01_rolling_profit_fixed_fill_comparison.png)（8 周滚动经济利润、固定订货费与满足率综合对比）
- Figure 2：[`figures/02_gamma_sensitivity_tradeoff.png`](figures/02_gamma_sensitivity_tradeoff.png)（$\Gamma$ 敏感性曲线与倒 U 型保守性权衡）
- Figure 3：[`figures/03_milp_runtime_and_scale.png`](figures/03_milp_runtime_and_scale.png)（88 步 Gurobi 求解耗时分布与模型规模诊断）

Phase 5（保守性差距专题研究 RQ1）可直接通过 [`phase4/phase5_input_manifest.json`](phase4/phase5_input_manifest.json) 接入：
- 复用 `src.optimization.make_milp_policy` 与 `OptimizationConfig`，在完整 26 周 Validation 期（Period `200–225`，仍严禁触碰 Testing `226–277`）系统开展 B4、B5（细粒度 $\Gamma$ 与波动半宽 $\kappa$ 网格）及离线完美信息上界 B6（`OracleContext`）的保守性差距（Price of Robustness / Value of Information / Joint Optimization Value）定量分解；
- 重点关注上述两项 Phase 4 实证现象：紧预算下高 $\Gamma$ 的“预算挤出效应”，以及下行需求波动引发的“名义仓容预测偏差与延迟收货”，为 Phase 5 的稳健性诊断与 Phase 6 的拉格朗日可分离分解做好铺垫。
