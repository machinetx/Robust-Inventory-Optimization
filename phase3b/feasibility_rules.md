# 可行性条件与前瞻收货仓容协调规则（v3B.1.0）

本文件冻结 Phase 3B 的统一可行性约束（Task 2）及仓容与未来到货协调协议（Task 3），对应实现位于 `src/allocation/feasibility.py` 与 `src/allocation/capacity.py`。

---

## 1. 统一可行性条件（Task 2）

设商品 $i$ 在决策期 $t$ 经 Phase 3A Stage B 合法化后的采购建议为 $r_i \ge 0$，经 Phase 3B 分配后的可执行采购量为 $x_i$，最小订货量为 $\text{MOQ}_i$，包装步长为 $a_i$：

1. **上下界约束（严禁超建议或无中生有）**：
   $$0 \le x_i \le r_i, \qquad r_i = 0 \implies x_i = 0.$$
2. **MOQ 与零订货二选一**：
   $$x_i = 0 \quad \text{或} \quad x_i \ge \text{MOQ}_i.$$
3. **整数性与包装倍数**：
   - 不可分商品（`is_divisible=False`，主基准全部 12 SKU 属此类）：$x_i \in \mathbb{Z}_{\ge 0}$，且 $x_i > 0 \implies x_i \bmod a_i = 0$。最小合法正订单为 $m_i^{\text{eff}} = \max(1, \lceil \text{MOQ}_i / a_i \rceil)\cdot a_i$。
   - 可分商品（`is_divisible=True`）：有显式步长 $a_i$ 时须满足 $x_i / a_i$ 距正整数偏差 $\le 10^{-9}$；无步长时保留连续非负量。
4. **共享采购预算硬约束**：
   $$\sum_{i \in \mathcal{I}} c_i x_i \le B_t + 10^{-9}.$$
   - 仅**变动采购支出** $\sum c_i x_i$ 计入预算；固定订货费 $\sum K_i \mathbf{1}[x_i > 0]$ 单独记录并计入 Phase 2 经营损益，预算不跨期结转。
5. **B1-Strict 整批约束**：
   - 当 `policy_id == "B1"` 且 `b1_mode == "strict"` 时，额外要求 $x_i \in \{0, r_i\}$，严禁拆分完整合法 EOQ 批量。
6. **无绑定约束直通性**：
   - 若原始合法提案 $r$ 已满足共享预算约束且（当启用前瞻仓容时）满足前瞻预计收货仓容约束，R1 与 R2 均**必须原样输出 $x_i = r_i$**，严禁在无资源冲突时擅自削减或重排订单。
7. **Phase 2 引擎原子兼容校验**：
   - `validate_allocation_vector` 在每次 `Allocator.allocate` 返回前，逐商品调用 Phase 2 的 `Product.quantity(x_i, lot=True)`，确保输出字典 `AllocationResult.to_order_plan()` 100% 通过 `Engine.submit_orders`。

---

## 2. 仓容与未来到货协调（Task 3）

### 2.1 禁止项
**严禁使用 `warehouse_capacity - current_on_hand` 作为本期采购量的硬上限。** 原因在于本期订单最早于 $t + L_i\ (L_i \ge 1)$ 到货，到货前期间 $[t, t + L_i - 1]$ 会消耗库存，同时不同 SKU 的提前期 $L_i$ 不同、且已有在途与历史延期订单会在不同期次到达并按 FIFO 顺序优先占用空间。

### 2.2 前瞻预计收货仓容模型（`src/allocation/capacity.py`）
基于 `DecisionContext` 仅有的历史可见信息（**绝不读取未来实际需求**），按未来波次 $\tau = t+1, \dots, t + \max(\max_i L_i, \max_o (\text{arrival}_o - t))$ 执行确定性预计 FIFO 收货推演：

1. **初始状态**：取本期收货清欠后的决策库存 $OH_i(t)$、欠交 $BO_i(t)$ 与当前未收在途集合（已延期订单 `arrival_period <= t` 按 Phase 2 规则于 $t+1$ 重试，保留原始 `(arrival_period, order_period, sku_id, order_id)` FIFO 优先级）。
2. **需求预测口径（可配置）**：默认采用 24 周历史均值 $\hat d_i = \mu_i$（`capacity_forecast_basis="historical_mean"`），另支持零消耗压力口径（`capacity_forecast_basis="zero"`）；R1 与 R2 严格使用同一口径。
3. **逐波次推演**：
   - 先用 $\hat d_i$ 消耗上一期库存（`backorder` 模式累积预计欠交）；
   - 将所有到期 `arrival_period <= tau` 的已有在途（`order_period < t`）与本期新单（`order_period == t`）合并，严格按 Phase 2 的 `(arrival_period, order_period, sku_id, order_id)` 升序在 $C_t$ 硬仓容下接收（已有在途天然优先于本期新单）；
   - 任何超出 $C_t$ 的部分按 FIFO 记为预计延期并结转至下一波次 $\tau + 1$。
4. **前瞻仓容可行性判据**：
   记零新单基准下（$x = 0$）的预计已有在途延期总体积为 $D_{\text{exist}}(0)$。分配向量 $x$ 判定为前瞻仓容可行，当且仅当：
   $$D_{\text{new}}(x) \le 10^{-9} \quad \text{且} \quad D_{\text{exist}}(x) \le D_{\text{exist}}(0) + 10^{-9},$$
   即本期新单在预计均值消耗下于各自到期波次均可完整入库，且不会通过库存结转挤占后续波次的已有在途空间。该判据在 $x = 0$ 时恒可行，且满足向下单调性（$0 \le x' \le x$ 保持可行）。

### 2.3 两种协调模式与诚实边界

| 模式 | `enforce_projected_capacity` | 订单提交阶段行为 | 实际执行收货仓容 | 适用说明 |
|---|---:|---|---|---|
| **Budget-only（主版本）** | `False` | 仅以变动采购预算为分配硬约束；同时输出完整预计收货波次与溢出风险诊断 | 由 Phase 2 引擎在收货时执行硬仓容与 FIFO 延期 | 与 Phase 2 物理执行口径完全一致，不因预测偏差过度扼杀补货 |
| **Budget + Projected Receiving Capacity** | `True` | 同时以预算与前瞻预计收货仓容为分配硬约束（R1/R2 同一口径） | 仍由 Phase 2 引擎执行硬仓容与 FIFO 延期 | 提前平抑可预见的到货波峰，减少延期风险 |

**边界声明**：前瞻预计收货仓容依赖历史均值消耗估计，若未来实际销量显著低于历史均值，实际执行中仍可能触发 Phase 2 引擎的部分收货与 FIFO 延期；**任何前瞻容量检查均不得宣称保证绝对零延期**。
