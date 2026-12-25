# Phase 3B 共享资源分配与可执行库存策略研究报告

**Multi-SKU Inventory Optimization under Demand Uncertainty**  
Robust Optimization, Lagrangian Decomposition and Resource Allocation  
版本 `3B.1.0` · Shared Resource Allocation and Feasible Policy Execution

---

## 1. 验收结论与研究边界

本阶段建立了独立于策略生成层（Phase 3A `src/policies/`）与统一执行引擎层（Phase 2 `src/simulation/engine.py`）的共享资源分配层（Stage D，`src/allocation/`），实现了 **R1（比例资源分配）** 与 **R2（边际经济价值分配）** 两种无 MILP 的传统协调机制，并将 B0、B1-Strict、B1-Flexible、B2、B3 封装为可直接接入 Phase 2 引擎的合法可执行库存策略。

- **验证通过情况**：15 组手算案例（53 项逐值核验，最大绝对误差 $4.55\times 10^{-13}$）全部通过；40 组 2–5 SKU 小规模独立穷举验证（无 MILP 求解器）全部通过；1,000 组固定种子随机化实例（1–100 SKU，14 项性质含 Phase 2 `Engine.submit_orders` 校验）1,000/1,000 通过；单元测试合计 **65 PASS / 0 FAIL / 1 BLOCKED**（Phase 1 允许 19 项 + `test_legacy` 保持 BLOCKED，Phase 2 17 项，Phase 3A 14 项，Phase 3B 新增 15 项）；510 项受保护历史文件（含原 455 项及 Phase 3A 54 项与清单本体）SHA-256 全部一致。
- **核心数值发现（Period 200 冻结基准，预算 `$3,470.121875`）**：
  - B0（`$2,351.895`，67.78%）与 B3（`$2,511.435`，72.37%）均无共享资源冲突，R1 与 R2 均原样保留 12 SKU 建议。
  - B1-Strict（请求 16,750 件 / `$20,352.285`，其中 `FOODS_3_090` 单批 `$3,983.79` 即超全店周预算）：R1 选中 1 个整批（2,317 件 / `$2,919.42`，84.13%）；R2 选中 3 个高波动整批（2,798 件 / `$3,083.07`，88.85%，单周期净值 `+$45.06` vs R1 `-$41.75`）。
  - B1-Flexible 与 B2：R1 按比例覆盖全部 12 SKU，资金利用率达 **99.98% / 99.99%**（2,856 / 2,873 件）；R2 在 1 周期前瞻与固定订货费约束下仅激活 5 个高 CV 商品（1,451 件 / `$1,483.26`，42.74%，单周期净值 `+$69.96`），因其余 7 个低 CV 商品期初已有 2 周现货、单周边际收益低于固定费 $K_i$ 而主动留存 `$1,986.86` 未用预算。
- **严格边界声明**：所有开发与回测严格限定在 Validation 期（Period `200–225`，滚动集成仅运行前 8 周 Period `200–207`），**未读取封存 Testing 期（Period `226–277`）**，未做最终最优策略排名或经营参数调优，未提前开发 Phase 3C（Wagner–Whitin）或任何 MILP/分解求解器。

相关规范：[接口与算法定义](allocation_definitions.md) · [R2 数学推导](marginal_value_derivation.md) · [可行性与仓容规则](feasibility_rules.md) · [B1 Strict vs Flexible](strict_vs_flexible.md) · [测试与完整性记录](test_results.md) · [Phase 3C 交接清单](phase3c_input_manifest.json)

---

## 2. 工程架构与新增文件

所有既有冻结目录（`phase0/`、`phase1/`、`phase2/`、`phase3a/`、`configs/`、`src/*.py`、`src/simulation/`、`src/policies/`、`tests/test_phase1–3a.py`）零改动。新增模块如下：

| 模块路径 | 职责 |
|---|---|
| `src/allocation/contracts.py` | 不可变 `AllocationConfig`、`AllocationRecord`、`AllocationSummary`、`AllocationResult`、`CapacityWaveProjection` 及规范升序 `canonical_inputs` |
| `src/allocation/feasibility.py` | MOQ/包装倍数/整件步长工具、B1 Strict/Flexible 约束与调用 Phase 2 `Product.quantity(x, lot=True)` 的独立可行性验证器 |
| `src/allocation/capacity.py` | 前瞻预计 FIFO 收货仓容模型 `ProjectedCapacityModel`（计入已有在途与历史延期、多提前期、历史均值消耗及 $O(1)$ 波次余量快检） |
| `src/allocation/proportional.py` | R1 比例资源分配算法（无冲突直通、比例缩减、步长下取整、MOQ 过滤、堆加速确定性残余资金再分配） |
| `src/allocation/marginal_value.py` | R2 边际经济价值分配算法（24 周连续经验路径、Lost Sales/Backorder 独立口径、固定费非凸拐点候选集、堆加速等斜率批量跳跃与价值曲线诊断） |
| `src/allocation/diagnostics.py` | `Allocator.allocate` 统一调度、完整决策链诊断汇总与 `ExecutablePolicy` / `make_executable_policy` 封装 |
| `src/allocation/__init__.py` | 公共 API 导出 |
| `tests/test_phase3b.py` | 15 项 Phase 3B 自动化单元测试 |
| `phase3b/` | `validation.py`（Task 7–8）、`study.py`（Task 9）、`figures.py`（Task 10）、`checks.py`（回归与 510 文件保护）、`delivery.py`（独立对账与交接）及全部报告、CSV、图表与交接清单 |

---

## 3. 独立数学验证（Task 7 & Task 8）

### 3.1 15 组手算案例（[hand_calculation_cases.csv](hand_calculation_cases.csv)）
共覆盖 15 个独立场景、53 项逐值检查，容差 `1e-9`（整件项容差 `0`），**53/53 PASS**，实测最大绝对误差 $4.55\times 10^{-13}$：
- 连续无约束精确 2/3 比例分割（Case 1）、无冲突原样保留（Case 2）、MOQ=10/包装=6 最小合法量 12 阻断与精确激活（Case 3）、高毛利优先（Case 4）、缺货风险优先（Case 5）、固定费仅首单收取（Case 6）、单件负值但 50 件批量覆盖固定费激活（Case 7）、零预算与全零请求（Case 8–9）、B1 单批超总预算下 Strict=0 vs Flexible=50（Case 10）、多到货期前瞻仓容（当期空余 0 仍合法下达 200 件，Case 11）、历史延期单按 FIFO 优先占满部分 $t+1$ 空间（Case 12）、随机打乱商品排列不变性（Case 13）、Period 200 未来销量/价格扰动不变性（Case 14）、异质包装倍数与体积耦合（Case 15）。

### 3.2 小规模独立穷举验证（[exhaustive_validation.csv](exhaustive_validation.csv)）
在 40 组 2–5 SKU 小规模离散实例（含 3 组显式构造的 0–1 背包/固定费/MOQ 碎片不利反例 `ADV_01–03` 与 37 组随机实例，覆盖 Lost Sales/Backorder、B1-Strict/Flexible、预算与前瞻仓容）上，通过纯笛卡尔积穷举全部合法整数动作组合（**严禁调用 MILP**）求得精确最优值 $V^*$：

| 指标 | R1（比例分配） | R2（边际经济价值） |
|---|---:|---:|
| 精确达到穷举最优 $V^*$ 次数 | 3 / 40（7.5%） | 27 / 40（67.5%） |
| 相对最优值的平均绝对 Gap（USD） | 27.36 | 3.94 |
| 相对最优值的最大绝对 Gap（USD） | 86.35（`EXH_08`） | 44.50（`ADV_03`） |
| 平均相对 Gap（以 $\max(1,|V^*|)$ 为分母） | 99.06% | 4.83% |
| R2 次优实例数（$\text{Gap}_2 > 10^{-9}$） | — | **13 / 40** |
| **R2 严格劣于 R1 实例数（$V_{\text{R2}} < V_{\text{R1}}$）** | — | **2 / 40**（`EXH_15`, `EXH_34`） |

**不利反例机制剖析**（如实保留）：
- `ADV_01 / ADV_02`（B1-Strict 0–1 背包）：预算 100，A 耗资 60 净值 66（得分 1.10），B/C 各耗资 50 净值 52（得分 1.04）；贪心 R2 优先选 A 后仅余 40 无法装入 B 或 C（净值 66），穷举最优为 B+C（净值 104，Gap = 38.00 / 36.54%）。
- `ADV_03`（MOQ/大包装碎片）：A 步长 55（净值 60.5），B/C 步长 50（净值各 52.5）；R2 选 A 后剩余 45 沦为不可用碎片，相对最优 B+C（105.0）产生最大 Gap = 44.50（42.38%）。
- `EXH_15`（5 SKU B1-Strict）与 `EXH_34`（2 SKU B0-Flexible）：R1 恰好选中总净值达到 $V^*$ 的组合（`70.16` / `33.20`），而 R2 因贪心先选高单价得分但资金占位不佳的 SKU，最终净值分别落于 `63.14`（落后 R1 `7.01`）与 `29.66`（落后 R1 `3.54`）。

### 3.3 1,000 组固定种子随机化验证（[randomized_validation.csv](randomized_validation.csv)）
固定种子 `31415926`，覆盖 1–100 个 SKU（全部 100 种规模精确全覆盖）、R1 500 组 / R2 500 组、Lost Sales 750 组 / Backorder 250 组、Budget-only 800 组 / Budget+Projected-Capacity 200 组、B1-Strict 137 组 / B1-Flexible 136 组、5 档预算紧度（`zero` 219、`severe` 204、`tight` 193、`moderate` 181、`ample` 203；无冲突实例 182 组，排列不变性抽查 438 组）。逐实例独立验证全部 14 项性质（含 Phase 2 `Engine.submit_orders` 原子接收），结果 **1,000 / 1,000 PASS，零失败**。

---

## 4. 冻结真实数据截面实验（Task 9.1）

### 4.1 Period 200 详细分配结果（Budget-only 主版本，预算 `$3,470.121875`）

| 组合 | 请求量（件） | 分配量（件） | 请求资金（USD） | 分配资金（USD） | 预算利用率 | 未用预算（USD） | 完整/部分/拒绝 SKU | MOQ 碎片（USD） | 单周期预计净值（USD） | 停止原因 |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---|
| B0 + R1 | 2,051 | 2,051 | 2,351.895 | 2,351.895 | 67.78% | 1,118.227 | 12 / 0 / 0 | 0.000 | −86.13 | `no_binding_constraint` |
| B0 + R2 | 2,051 | 2,051 | 2,351.895 | 2,351.895 | 67.78% | 1,118.227 | 12 / 0 / 0 | 0.000 | −86.13 | `no_binding_constraint` |
| B1-Strict + R1 | 16,750 | 2,317 | 20,352.285 | 2,919.420 | 84.13% | 550.702 | 1 / 0 / 11 | 550.702 | −41.75 | `budget_exhausted_no_feasible_lot` |
| B1-Strict + R2 | 16,750 | 2,798 | 20,352.285 | 3,083.070 | 88.85% | 387.052 | 3 / 0 / 9 | 387.052 | +45.06 | `budget_exhausted_no_feasible_lot` |
| B1-Flexible + R1 | 16,750 | 2,856 | 20,352.285 | 3,469.530 | 99.98% | 0.592 | 0 / 12 / 0 | 0.592 | −118.72 | `budget_exhausted_no_feasible_lot` |
| B1-Flexible + R2 | 16,750 | 1,451 | 20,352.285 | 1,483.260 | 42.74% | 1,986.862 | 0 / 5 / 7 | 0.000 | +69.96 | `non_positive_marginal_value` |
| B2 + R1 | 18,796 | 2,873 | 22,698.975 | 3,469.785 | 99.99% | 0.337 | 0 / 12 / 0 | 0.337 | −106.70 | `budget_exhausted_no_feasible_lot` |
| B2 + R2 | 18,796 | 1,451 | 22,698.975 | 1,483.260 | 42.74% | 1,986.862 | 0 / 5 / 7 | 0.000 | +69.96 | `non_positive_marginal_value` |
| B3 + R1 | 2,244 | 2,244 | 2,511.435 | 2,511.435 | 72.37% | 958.687 | 12 / 0 / 0 | 0.000 | −80.92 | `no_binding_constraint` |
| B3 + R2 | 2,244 | 2,244 | 2,511.435 | 2,511.435 | 72.37% | 958.687 | 12 / 0 / 0 | 0.000 | −80.92 | `no_binding_constraint` |

- **B1 拆批与单批超预算对比**：Period 200 中 `FOODS_3_090` 单批 EOQ（3,589 件，`$3,983.79`）超出全店预算。`B1-Strict` 拆分 SKU 恒为 0：R1 仅选中 `FOODS_3_586`（2,317 件），平均批量保留率 8.33%；R2 选中 `FOODS_3_587`（887 件）、`FOODS_3_635`（1,010 件）、`FOODS_3_808`（901 件），平均批量保留率 25.00%。`B1-Flexible` 下 R1 全部 12 SKU 均被拆批（保留率约 17.0%），R2 拆批 5 个高 CV SKU（保留率 22.3%–38.6%）并拒绝 7 个低 CV SKU。
- **Period 200 Budget-only vs Budget+Projected-Capacity**：在 Period 200 截面，预算约束已把总分配量压低至 1,451–2,873 件，远低于第 201 期预计可用收货空间（均值消耗后预计剩余约 5,180.7 位），故分配后预计峰值溢出为 `0.0`，两种仓容模式在 Period 200 静态截面结果完全一致（但在后续 8 周滚动执行中仓容模式产生显著差异，见第 5 节）。

![Figure 1: Requested vs Allocated Procurement Spending](figures/01_requested_vs_allocated.png)
![Figure 2: SKU-level Resource Allocation](figures/02_sku_level_allocation.png)
![Figure 3: Marginal Economic Value Curve](figures/03_marginal_value_curve.png)
![Figure 4: Strict vs Flexible EOQ Allocation](figures/04_strict_vs_flexible_eoq.png)

### 4.2 五个固定截面跨期演化（Period 200, 206, 212, 218, 225，[allocation_summary.csv](allocation_summary.csv)）
随着时间推移（在同一 5,204 件固定库存快照下滚动历史窗口移动），触发补货的 SKU 数由 12 降至 7，但冲突模式保持完全一致：
- **B0 与 B3** 在全部 5 个截面均低于预算上限（21.83%–72.37%），R1 与 R2 均无冲突直通。
- **B1-Flexible 与 B2** 在全部 5 个截面均超预算（325.8%–654.1%）：R1 持续将预算利用率打满至 **99.97%–99.99%** 并覆盖所有触发商品；R2 随窗口均值下降与固定快照充裕度提升，仅激活满足“单周期边际收益 > 固定费 $K_i$”的高波动 SKU（活跃 SKU 数从 Period 200 的 5 个逐步降至 Period 212–225 的 1 个，预算利用率由 42.74% 降至 8.47%，而单周期净值始终保持正值 `+$30.48` 至 `+$69.96`，对比 R1 的 `-$106.70` 至 `-$195.08`）。
- **B1-Strict** 在全部 5 个截面下 R1 仅资助 1–2 个完整批（利用率 84.13%–98.44%，单周期净值恒为负 `-$41.75` 至 `-$71.95`），R2 资助 1–3 个高收益完整批（利用率 49.58%–88.85%，单周期净值恒为正 `+$23.75` 至 `+$45.06`）。

---

## 5. Validation 前 8 周滚动集成验证（Period 200–207，Task 9.2）

在相同 Phase 1 暖启动初态与真实 M5 Validation 观测销量路径（8 周共 15,187 件观测销量代理）上，直接通过 Phase 2 `Engine` 与 `run_period` 完成 **30 条完整轨迹**（10 组合 × {Lost Sales Budget-only, Backorder Budget-only, Lost Sales Budget+Projected-Capacity}，共 240 周步、2,880 商品周）。完整结果见 [rolling_integration.csv](rolling_integration.csv) 与 [rolling_weekly.csv](rolling_weekly.csv)。

### 5.1 核心滚动集成结果（Lost Sales，主版本 Budget-only vs 前瞻仓容模式）

| 组合 | 仓容模式 | 冲突周数 | 8 周采购支出（USD） | 即时满足率 | 失销量（件） | 延期收货率 | 固定订货费（USD） | 持有费（USD） | 期间/终值利润（USD） | 审计违规 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| B0 + R1 / R2 | Budget-only | 0 | 19,364.24 | 99.74% | 40 | 0.00% | 2,236.37 | 144.26 | 4,272.38 | 0 |
| B3 + R1 / R2 | Budget-only | 0 | 19,596.05 | 99.74% | 39 | 0.00% | 2,196.08 | 148.66 | 4,308.64 | 0 |
| B1-Strict + R1 | Budget-only | 8 | 20,644.62 | 81.02% | 2,882 | 25.22% | 324.54 | 253.40 | 4,791.45 | 0 |
| B1-Strict + R2 | Budget-only | 8 | 20,503.29 | 79.88% | 3,055 | 18.66% | 321.94 | 235.17 | 4,716.41 | 0 |
| B1-Flexible + R1 | Budget-only | 6 | 23,026.50 | 99.26% | 112 | 25.53% | 1,249.31 | 219.46 | 5,137.67 | 0 |
| B1-Flexible + R2 | Budget-only | 8 | 18,539.69 | 98.97% | 157 | 0.00% | 1,487.86 | 130.96 | 4,986.52 | 0 |
| B2 + R1 | Budget-only | 6 | 27,099.53 | 98.43% | 238 | 30.06% | 1,389.44 | 218.88 | 4,961.27 | 0 |
| B2 + R2 | Budget-only | 8 | 18,539.69 | 98.97% | 157 | 0.00% | 1,487.86 | 130.96 | 4,986.52 | 0 |
| B1-Strict + R1 | Budget+Cap | 8 | 17,614.67 | 80.69% | 2,933 | **6.96%** | 279.28 | 255.57 | 4,833.35 | 0 |
| B1-Strict + R2 | Budget+Cap | 8 | 17,738.07 | 76.77% | 3,528 | **2.22%** | 279.28 | 229.11 | 4,666.68 | 0 |
| B1-Flexible + R1 | Budget+Cap | 8 | 23,224.52 | 99.32% | 104 | **13.71%** | 1,390.51 | 220.73 | 4,998.36 | 0 |
| B2 + R1 | Budget+Cap | 8 | 23,210.27 | 99.49% | 77 | **12.21%** | 1,448.21 | 218.91 | 4,970.10 | 0 |

### 5.2 关键机制发现（诚实披露 R2 劣于 R1 的实证现象）
1. **严格守恒与零违规**：全部 30 条轨迹（含 Backorder 辅助模式）满足 `max_balance_error = 0`、`max_budget_violation = 0`、`max_capacity_violation = 0`、`max_accounting_error <= 1e-8`，全部延期货物均按 FIFO 保留并在后续周收齐，无任何货物丢失或重复扣款。
2. **前瞻仓容协调的真实效果与边界**：开启 `budget_and_projected_capacity` 后，B1-Strict R1/R2 的延期收货率分别由 25.22%/18.66% 骤降至 6.96%/2.22%，B1-Flexible R1 由 25.53% 降至 13.71%，B2 R1 由 30.06% 降至 12.21%。但实际延期率仍不为零，实证验证了**基于历史均值的仓容投影不能保证绝对零延期**。
3. **单周期近视性导致 R2 在多周期滚动中部分指标弱于 R1**：
   - 在 Lost Sales `budget_only` 下，**B1-Flexible + R1** 8 周经济利润（`$5,137.67`）高于 **B1-Flexible + R2**（`$4,986.52`），原因在于 R1 在前几周用满预算补足多周缓冲，后期 2 周不再发生冲突，显著摊薄了跨周固定订货费（`$1,249.31` vs R2 `$1,487.86`）；而 R2 受限于单周期评价窗口（$E=1$），每次只补单周需求导致下单更频繁。
   - 在 **Backorder 辅助模式** 下（基准延期罚率仅 `$0.25`/件周，远小于固定费 $K_i$），单周期 R2 倾向推迟订货，导致 B1-Flexible / B2 期末累积 309 件未清欠交，终值调整利润（`$4,246.87`）显著低于 R1（`$5,144.28` / `$5,001.99`）。
   - 上述现象清晰揭示了**单周期局部资源分配启发式无法替代跨期联合优化**，为 Phase 4–6 引入多周期确定性/鲁棒 MILP 及拉格朗日分解提供了直接实证动机。
4. **评估边界**：8 周 Validation 滚动运行仅用于执行完整性与机制行为验证，**严禁据此确定最终最优策略或调整任何参数**。

---

## 6. 当前算法局限与 Phase 3C 建议

- **局限性**：(1) R1 忽略商品毛利、固定费与缺货风险差异；(2) R2 为单周期（$E=1$）近视贪心启发式，未计入多周期固定费摊薄与跨期预算协同，在 0–1 背包及大 MOQ 碎片下存在次优 Gap（最大 42.38%），且依赖 23 个重叠历史观测样本；(3) 两种分配器均未对共享仓容与跨期库存流动进行全局联合优化。
- **Phase 3C 建议**：严格依照 `phase2/future_solver_validation_protocol.md` 与 `src/simulation/offline_contracts.py` 的 `SimplifiedLotSizing` 契约，先实现单 SKU 零提前期无资源约束的 **Wagner–Whitin 动态规划精确求解器**，用独立小规模枚举交叉核验至 $10^{-8}+10^{-10}\max$ 误差容限，为 Phase 4 确定性 MILP（B4）退化验算建立黄金数学基准。继续封存 Testing 期（Period 226–277）。

**本阶段停止于 Phase 3B。**
