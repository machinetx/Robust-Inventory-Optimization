# Phase 5 — 离线完美信息基准 B6 数学与隔离规范（Perfect Information Oracle）

> **实现位置**：[`src/robust_analysis/perfect_information.py`](../src/robust_analysis/perfect_information.py)。  
> **严格隔离声明**：B6 是**事后理论收益上界（Hindsight Theoretical Upper Bound）**，仅用于计算 **完美信息价值（EVPI / VOI）** 与在线策略效率比（`% of B6`），**绝不代表任何在线可实现策略**，亦不参与任何在线决策路径。

---

## 1. 信息边界与代码隔离机制

1. **契约独占**：B6 严格仅通过 Phase 2 冻结的离线契约 [`OracleContext`](../src/simulation/offline_contracts.py) 接收 26 周真实观测需求向量 `realized_demand_by_period`（Period `200–225`），**零导入、零调用**在线模块 [`DecisionContext`](../src/decision_context.py) 与 `build_context`。
2. **封存测试集硬防线**：`build_oracle_context` 与 `load_validation_period_rows` 在入口处强制校验：
   - 所有期间严格满足 $t \le \text{history.limit} = 225 < 226$；
   - 全部观测行的 `split == "validation"`；
   - 对任意 $t \ge 226$（封存 Testing 期 Period `226–277`）立即抛出 `ValueError` 拒绝执行。
3. **可复现指纹锚定**：`OracleContext` 记录 4 项不可变 SHA-256 哈希——`scenario_hash`、`objective_hash`、`initial_state_hash`（与 Phase 1–4 冻结初态完全一致）与 `terminal_rule_hash`。

---

## 2. 全局多周期联合补货 MILP 形式化

给定完整 26 周验证期 $\mathcal{T} = \{0, 1, \dots, 25\}$（对应日历期 $t = 200, \dots, 225$）与真实需求路径 $\{d_{i,\tau}\}_{i \in \mathcal{I}, \tau \in \mathcal{T}}$，B6 与在线策略 B0–B5 处于**完全相同的物理与商业约束集合**：
- **期初暖启动对齐**：在 $\tau = 0$（Period `200`）先经由 Phase 2 [`receive`](../src/simulation/receiving.py) 精确复刻 `Engine.begin_period(200)` 收货结果（在手 `2,602` + 到期在途 `2,602` $\to$ 决策态现货 `5,204`、剩余在途 `0`、旧欠交 `0`）。
- **决策变量**：整数补货量 $q_{i,\tau} \in \mathbb{Z}_{\ge 0}$、订货开关 $y_{i,\tau} \in \{0, 1\}$、期末现货 $H_{i,\tau} \ge 0$、缺货量 $S_{i,\tau} \ge 0$（Lost Sales 为 $\ell_{i,\tau} \in [0, d_{i,\tau}]$，Backorder 为期末欠交 $U_{i,\tau} \ge 0$）。
- **提前期与库存守恒**（冻结 $L_i = 1$）：
  - 到货量 $a_{i,\tau} = A_{i,\tau}^{\text{pipe}} + q_{i,\tau-1}\mathbb{I}[\tau \ge 1]$；
  - Lost Sales：$H_{i,\tau} = H_{i,\tau-1} + a_{i,\tau} - d_{i,\tau} + \ell_{i,\tau}$；
  - Backorder：$H_{i,\tau} - U_{i,\tau} = (H_{i,\tau-1} - U_{i,\tau-1}) + a_{i,\tau} - d_{i,\tau}$。
- **商业与共享资源约束**：
  - MOQ 与包装倍数：$\text{MOQ}_i y_{i,\tau} \le q_{i,\tau} \le M_{i,\tau} y_{i,\tau}$，$q_{i,\tau} = r_i n_{i,\tau}$；
  - 共享变动采购预算（不含固定费 $K_i$）：$\sum_i c_i q_{i,\tau} \le B_\tau = \$3,470.121875$；
  - 共享硬仓容（期末与到货峰值双约束）：$\sum_i v_i H_{i,\tau} \le C_\tau = 7,788.5$，$\sum_i v_i (H_{i,\tau-1} + a_{i,\tau}) \le C_\tau$（$\tau \ge 1$）；
  - 末期到货截断：对 $\tau + L_i \ge 26$（即 Period `225` 下单），在终端全成本回收 $\rho_I = 1.0$ 下不产生毛利且徒增固定费 $K_i > 0$，最优解严格满足 $q_{i,25}^* = 0$。
- **与 Phase 2 严格等价的目标函数**：复用 `src.optimization.deterministic_milp.solve_deterministic_milp`，最小化 26 周运营损失 $J_{\text{B6}}$（Lost Sales：固定费 + 持有费 + 未实现毛利 + 额外失销罚 + 终端存货折减；Backorder：固定费 + 持有费 + 欠交延期费 + 末期欠交毛利与准备金 + 终端存货折减）。

---

## 3. Phase 2 Engine 核验与 26 周实测基准

求解 26 周全局 MILP（`MIPGap = 1e-3`, `TimeLimit = 90s`, `Threads = 4`, `Seed = 42`）后，将全 26 期计划 $(q_{i,0}^*, \dots, q_{i,25}^*)$ 逐期直接送入 Phase 2 `Engine`（`begin_period` $\to$ `submit_orders` $\to$ `settle_period` $\to$ `finalize`）完成独立审计：

| 履约模式 | 求解状态 | 证明 Gap | 求解耗时 | 26 周终端调整利润 | 固定订货费 | 持有费 | 微观满足率 | 失销 / 末欠 | 延期收货 | MILP vs Engine 利润差 | 24 项审计 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Lost Sales（主）** | `OPTIMAL` | `0.048%` | `61.7 s` | **`$19,385.43`** | `$1,178.94` | `$735.46` | `99.98%` | `11` / `0` | `0` | **`3.64e-12`** | **PASS** |
| **Backorder（辅）** | `OPTIMAL` | `0.099%` | `59.3 s` | **`$19,387.00`** | `$1,178.94` | `$735.41` | `99.98%` | `0` / `0` | `0` | **`0.00e+00`** | **PASS** |

### 关键物理与经济学核验要点
1. **零误差跨层等价**：在完整 26 周轨迹上，B6 内部 MILP 目标映射利润与 Phase 2 `Engine` 外部双路径会计核算利润的绝对误差分别仅为 **`3.64e-12`**（Lost Sales）与 **`0.00`**（Backorder），且 `max_balance_error = 0`、`max_budget_violation = 0`、`max_capacity_violation = 0`、`total_deferred_quantity = 0`（到货峰值最高 `7,787.0 <= 7,788.5`）。
2. **为何 B6 在 Lost Sales 模式下仍存在 11 件失销（`99.98%` 满足率）？**
   经逐期明细审计，这 11 件失销分布在 Period `201`（`FOODS_3_080` 7 件、失销毛利 `$2.94` vs 固定订货费 `$16.11`；`FOODS_3_586` 2 件、失销毛利 `$0.84` vs 固定订货费 `$45.26`）与 Period `205`（`FOODS_3_541` 2 件、失销毛利 `$0.50` vs 固定订货费 `$13.40`）。在存在非零固定订货费 $K_i$ 与紧预算 `$3,470.12` 约束下，主动放弃总计仅 `$4.28` 的边际毛利以避免提前触发 `$13–$45` 的额外订货批次，是严格的**经济最优行为**；同理在 Backorder 模式下允许这 11 件延迟 1 周履约仅支付 `$2.75` 延期费，因而 Backorder B6 利润（`$19,387.00`）比 Lost Sales B6（`$19,385.43`）恰好高 `$1.57`。
3. **理论上界校验**：在 Lost Sales（`$19,385.43` vs 最优在线 `$18,278.82`）与 Backorder（`$19,387.00` vs 最优在线 `$18,347.34`）两种模式下，B6 均严格高于全部 50 条在线策略轨迹，无任何违背。
4. **方法论边界提示（FIFO 延期非套利说明）**：B6 在 MILP 中显式施加了无延期到货峰值硬仓容约束 $\sum_i v_i(H_{i,\tau-1}+a_{i,\tau}) \le C_\tau$，确保计划轨迹与引擎收货轨迹严格零偏差且杜绝“借延期收货逃避在途持有费”的非物理套利，完全符合库存优化基准定义。
