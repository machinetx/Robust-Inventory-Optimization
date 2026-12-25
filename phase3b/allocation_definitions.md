# 共享资源分配接口与算法定义（v3B.1.0）

本文件冻结 Phase 3B 的统一共享资源分配接口、完整决策链以及 **R1（比例资源分配）** 与 **R2（边际经济价值分配）** 的正式定义。实现位于 `src/allocation/`。R1 与 R2 均属于传统库存策略的共享资源协调机制，**不使用任何 MILP 求解器**。

## 1. 统一接口与完整决策链

Phase 3B 严格保持策略生成层（Phase 3A `src/policies/`）与执行引擎层（Phase 2 `src/simulation/engine.py`）解耦，在两者之间新增无状态、确定性的资源分配层（Stage D）：

```text
Theoretical Proposal (Stage A)
  -> SKU-level Feasible Proposal (Stage B, src/policies/rounding.py)
  -> Resource Conflict Diagnostics (Stage C, src/policies/diagnostics.py)
  -> Resource Allocation (Stage D, src/allocation/: R1 / R2)
  -> Executable Order (AllocationResult.to_order_plan())
  -> Inventory Execution (Phase 2 Engine.submit_orders / settle_period)
  -> Economic Evaluation (Phase 2 accounting.py / audit.py / metrics.py)
```

### 核心调用接口

```python
from src.allocation import Allocator, AllocationConfig, make_executable_policy

allocator = Allocator()
allocation_result = allocator.allocate(decision_context, policy_proposals, allocation_config)
order_plan = allocation_result.to_order_plan()
```

端到端滚动执行封装 `make_executable_policy(policy_config, allocation_config)` 返回 `ExecutablePolicy` 可调用对象，直接传入 `src.evaluation.run_period(engine, t, history, exe_policy, reveal)`，每期按顺序留存 `(DecisionContext, tuple[PolicyProposal, ...], AllocationResult)`，**绝不覆写或修改原始 `PolicyProposal` 与 `DecisionContext`**。

### 配置对象 `AllocationConfig`

| 字段 | 允许值与默认 | 含义 |
|---|---|---|
| `allocation_rule` | `"R1"` / `"R2"` | 分配规则选择 |
| `fulfillment_mode` | `"lost_sales"`（主）/ `"backorder"`（辅） | 履约模式（决定 R2 价值函数与未来仓容投影的欠交逻辑） |
| `enforce_projected_capacity` | `False`（主版本 Budget-only）/ `True` | 是否启用前瞻预计收货仓容作为分配硬约束 |
| `capacity_forecast_basis` | `"historical_mean"`（默认）/ `"zero"` | 未来收货仓容投影的需求预测口径（仅使用历史均值或零消耗压力情景，严禁使用未来实销） |
| `b1_mode` | `"flexible"` / `"strict"` | 仅当 `policy_id == "B1"` 时区分可拆分版与忠实整批版 |
| `evaluation_periods` | 整数 $\ge 1$（默认 `1`，即检查周期 $R=1$） | R2 到货后评价窗口长度 $E_i$ |
| `include_fixed_order_cost` | `True`（默认） | R2 首次激活是否计入固定订货费 $K_i$ |
| `capacity_buffer_ratio` | $(0, 1]$（默认 `1.0`） | 仓容投影使用的仓库容量比例系数 |

### 输出对象 `AllocationResult`

- `records: tuple[AllocationRecord, ...]`：按规范升序 `sku_id` 排列，包含全部必选字段：`policy_id`, `allocation_rule`, `period`, `sku_id`, `requested_quantity`, `allocated_quantity`, `rejected_quantity`, `requested_spending`, `allocated_spending`, `remaining_budget`, `requested_volume`, `allocated_volume`, `priority_score`, `allocation_reason`, `binding_constraint`, `moq_effect`, `pack_size_effect`, `fixed_batch_preserved`, `expected_arrival_period`，并附带 `raw_order_quantity`, `policy_label`, `b1_mode`, `proportional_target_quantity`, `proportional_target_spending`, `estimated_total_value`, `estimated_marginal_value`, `fixed_order_cost_applied`, `batch_retention_ratio`, `single_batch_exceeds_budget`。
- `summary: AllocationSummary`：单期聚合诊断指标（含资金利用率、未用预算、MOQ 排除与资金碎片、整数化损失、残余再分配金额、B1 拆分与排除统计、分配前后预计收货峰值溢出与延期体积、绑定约束、停止原因、迭代次数与运行耗时）。
- `waves_before` / `waves_after`：分配前后按预计到货期展开的 `CapacityWaveProjection` 元组。

---

## 2. R1 — 比例资源分配（Proportional Resource Allocation）

实现于 `src/allocation/proportional.py`。算法完全确定性、无随机性且满足**输入排列不变性**（内部强制按 `sku_id` 字典升序规范化）。

### 2.1 无绑定约束直通规则
若 Phase 3A 合法提案 $r = (r_i)$ 已同时满足 $\sum_i c_i r_i \le B_t + \varepsilon$ 以及（当启用前瞻仓容时）预计收货仓容可行，则直接返回 $x_i = r_i$，记 `binding_constraint="none"`、`stopping_reason="no_binding_constraint"`、`scaling_ratio=1.0`。

### 2.2 比例缩减与确定性残余资金再分配
设 $S_{\text{req}} = \sum_i c_i r_i > 0$：
1. **比例因子 $\rho$**：
   - 仅受预算限制时：$\rho_{\text{bud}} = \min\!\big(1,\, B_t / S_{\text{req}}\big)$，$\rho = \rho_{\text{bud}}$。
   - 同时启用前瞻预计仓容时：按预计到货波次 $\tau$ 计算各波次新单需求体积 $V_{\text{new}}(\tau)$ 与已有在途收货后预计可用空间 $F_{\text{new}}(\tau)$，取 $\rho_{\text{cap}} = \min_{\tau: V_{\text{new}}(\tau)>0} \min\!\big(1, \max(0, F_{\text{new}}(\tau)) / V_{\text{new}}(\tau)\big)$，综合比例 $\rho = \min(\rho_{\text{bud}}, \rho_{\text{cap}})$。
   - 连续比例目标：$y_i = \rho r_i$，连续目标资金 $c_i y_i$。
2. **步骤 1（合法步长向下取整）**：
   - 非严格批量模式（B0/B2/B3/B1-Flexible）：整件商品按包装倍数 $a_i$ 向下取整 $x_i^{(1)} = \lfloor y_i / a_i \rfloor a_i$（带浮点边界吸附容差，防止精确整倍数因二进制尾差丢失 1 包）；连续无步长商品保留 $x_i^{(1)} = y_i$。记录整数化/取整损失 $\sum_i c_i (y_i - x_i^{(1)})$。
   - 严格批量模式（B1-Strict）：仅允许 $x_i \in \{0, r_i\}$，当 $\rho < 1$ 时初始阶段全部暂置零，进入步骤 4 按完整批量竞争。
3. **步骤 2（MOQ 暂置零过滤）**：
   - 令 $m_i^{\text{eff}} = \lceil \text{MOQ}_i / a_i \rceil a_i$（若 $\text{MOQ}_i=0$ 则取 $a_i$）。若 $0 < x_i^{(1)} < m_i^{\text{eff}}$，暂置 $x_i^{(2)} = 0$ 并记录 MOQ 排除 SKU 数及金额；否则 $x_i^{(2)} = x_i^{(1)}$。
   - 若启用多波次前瞻仓容且库存跨波次结转仍导致 $x^{(2)}$ 超限，则在 $[0, \rho]$ 上执行 32 步确定性二分缩减直至步骤 1+2 向量仓容可行。
4. **步骤 3（重算剩余预算）**：$B_{\text{rem}} = B_t - \sum_i c_i x_i^{(2)}$。
5. **步骤 4（按原比例目标偏差再分配剩余资金）**：
   - 迭代枚举所有仍有余量（$r_i > 0$ 且 $x_i < r_i$）的商品，确定下一合法增量 $\delta_i$：
     - B1-Strict：未激活时 $\delta_i = r_i$，已激活时无增量；
     - 普通模式：未激活时 $\delta_i = m_i^{\text{eff}}$（须满足 $m_i^{\text{eff}} \le r_i$），已激活时 $\delta_i = a_i$（不超过 $r_i - x_i$）。
   - 过滤不满足 $c_i \delta_i \le B_{\text{rem}} + \varepsilon$ 或（启用时）前瞻仓容不可行的增量。
   - 在全部可行增量中，按**无量纲比例目标缺口** $\frac{y_i - x_i}{r_i} = \rho - \frac{x_i}{r_i}$ 降序选择（优先弥补距离统一比例目标最远的商品，包括被 MOQ 暂排且此时可激活的商品）；同分依次按目标资金缺口 $c_i(y_i - x_i)$ 降序、目标件数缺口 $(y_i - x_i)$ 降序、`sku_id` 字典序升序确定性破平。
   - 若无任何可行增量，则停止并记录明确停止原因（`all_requests_satisfied` / `budget_exhausted_no_feasible_lot` / `projected_capacity_exhausted` / `budget_and_projected_capacity_exhausted`）。
   - 严禁向 $r_i = 0$ 的商品分配任何资金。

---

## 3. R2 — 边际经济价值分配（Marginal Economic Value Allocation）

实现于 `src/allocation/marginal_value.py`，详细推导见 [marginal_value_derivation.md](marginal_value_derivation.md)。

1. **无绑定约束直通规则**：与 R1 相同，当共享约束不绑定时原样保留 $x_i = r_i$，绝不在预算充足时擅自更改经典策略的补货量。
2. **迭代贪心框架**：
   - 从 $x = 0$ 出发，每轮为每个尚有余量（$x_i < r_i$）的商品生成可行候选增量：
     - 首次激活（$x_i = 0$）：B1-Strict 仅考察完整批量 $\{r_i\}$；普通模式考察包含最小合法 MOQ、全部经验需求分段拐点投影、当前最大可行部分量及完整请求量（若可行）的离散候选集合 $\mathcal{C}_i$，取使单位资金平均收益 $\text{Score}_i(\delta) = \frac{V_i(\delta) - V_i(0)}{c_i \delta}$ 最大的候选批量 $\delta_i^*$。
     - 后续扩充（$x_i > 0$）：B1-Strict 不可再扩；普通模式每次增加一个合法包装步长 $\delta_i = a_i$，计算 $\Delta V_i = V_i(x_i + \delta_i) - V_i(x_i)$（固定费 $K_i$ 已在首次激活扣除，不再重复计费）及 $\text{Score}_i = \frac{\Delta V_i}{c_i \delta_i}$。
   - 在全部满足预算与（若启用）前瞻仓容约束且 $\Delta V_i > 10^{-12}$ 的候选中，选取 $\text{Score}_i$ 最大者（同分依次按 $\Delta V_i$ 降序、增量资金 $c_i \delta_i$ 升序、`sku_id` 升序确定性破平）。
   - 当无剩余可行候选或全部可行候选均满足 $\Delta V_i \le 10^{-12}$ 时停止，分别标记 `budget_exhausted_no_feasible_lot`、`projected_capacity_exhausted`、`non_positive_marginal_value`（预算有余但继续采购边际经济价值为负或零）等原因。
3. **方法定位**：R2 为单周期前瞻启发式，面对固定订货费非凸性与背包组合约束（尤其是 B1-Strict 与大 MOQ/大包装情形）**不保证全局最优**，不得与后续 Phase 4/5 联合 MILP 混淆。
