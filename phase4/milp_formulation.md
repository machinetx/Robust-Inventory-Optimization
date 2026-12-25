# Phase 4 — 确定性多周期联合补货 MILP 数学规范（B4）

> **实现位置**：[`src/optimization/deterministic_milp.py`](../src/optimization/deterministic_milp.py)、[`src/optimization/forecast_inputs.py`](../src/optimization/forecast_inputs.py)、[`src/optimization/rolling_policy.py`](../src/optimization/rolling_policy.py)。  
> **严格对齐**：[`phase2/engine_specification.md`](../phase2/engine_specification.md)、[`phase2/accounting_protocol.md`](../phase2/accounting_protocol.md)、[`phase2/objective_equivalence.md`](../phase2/objective_equivalence.md) 与 [`phase2/future_solver_validation_protocol.md`](../phase2/future_solver_validation_protocol.md)。

---

## 1. 在线信息边界与滚动时域时序对齐

在决策期 $t$，Phase 2 `Engine.begin_period(t)` 已完成当期及更早到期的在途收货（FIFO 硬仓容）与旧欠交清偿，并进入 `decision` 状态。`build_context(history, engine)` 构造的 `DecisionContext` 是 B4 的**唯一**输入来源：
- **名义需求预测**：严格仅使用封闭历史窗口 $[t-24, t-1]$ 的 24 周样本均值 $\bar{d}_{i,\tau} = \mu_{i,t}$（对规划期内各步 $\tau = 0, \dots, H-1$ 保持平稳，与 B0–B3 信息完全对等，零未来泄露）。
- **默认滚动时域**：$H = 8$ 周（在 $L_i = 1$ 时提供 $7$ 周可控到货窗口，覆盖 CA_1 12 SKU 约 $6\text{–}12$ 周的经典经济订货周期）。
- **初态与在途映射**：
  - 决策边界现货 $H_{i,-1} = H_{i,t}^{\text{dec}}$、旧欠交 $U_{i,-1} = U_{i,t}^{\text{dec}}$（`lost_sales` 模式下恒为 $0$）；
  - 既有在途订单 $A_{i,\tau}^{\text{pipe}}$：因 `begin_period(t)` 已执行，故 $A_{i,0}^{\text{pipe}} = 0$；凡承诺到货期 $\le t+1$（含当期因仓容被延期收货的在途单）归入 $\tau = 1$，到货期 $t+\tau \in [t+2, t+H-1]$ 归入 $\tau$，到货期 $\ge t+H$ 归入期末在途常量 $A_{i,\ge H}^{\text{pipe}}$。
  - 资源上限：未来各步使用当期已知的冻结资源 $B_\tau = B_t$、$C_\tau = C_t$（不窥视未来资源表）。

---

## 2. 决策变量与状态转移

对 SKU $i \in \mathcal{I}$、规划步 $\tau \in \{0, \dots, H-1\}$（对应日历期 $t+\tau$）：
- $q_{i,\tau} \ge 0$：第 $\tau$ 步下单量（不可分商品为整数；若包装倍数 $r_i > 1$ 则引入整数包数变量 $n_{i,\tau} \in \mathbb{Z}_{\ge 0}$ 并约束 $q_{i,\tau} = r_i n_{i,\tau}$）；
- $y_{i,\tau} \in \{0, 1\}$：固定订货开关变量；
- $H_{i,\tau} \ge 0$：第 $\tau$ 步期末名义现货库存；
- $S_{i,\tau} \ge 0$：第 $\tau$ 步名义缺货变量（`lost_sales` 模式下为失销量 $\ell_{i,\tau} \in [0, \bar{d}_{i,\tau}]$；`backorder` 模式下为期末欠交量 $U_{i,\tau} \ge 0$）；
- $s_\tau^{\text{cap}} \ge 0$：极端外生在途仓容溢出松弛（仅作可行性兜底，赋予惩罚 $M_{\text{cap}} = 10^4$，常规最优解恒为 $0$）。

### 2.1 到货与库存守恒

第 $\tau$ 步总计划到货量为
$$a_{i,\tau} = A_{i,\tau}^{\text{pipe}} + \begin{cases} q_{i,\tau - L_i}, & \tau - L_i \ge 0 \\ 0, & \tau - L_i < 0 \end{cases}$$

- **Lost Sales 主模式**：
  $$H_{i,\tau} = H_{i,\tau-1} + a_{i,\tau} - \bar{d}_{i,\tau} + \ell_{i,\tau}, \qquad 0 \le \ell_{i,\tau} \le \bar{d}_{i,\tau}$$
- **Backorder 辅助模式**：
  $$H_{i,\tau} - U_{i,\tau} = (H_{i,\tau-1} - U_{i,\tau-1}) + a_{i,\tau} - \bar{d}_{i,\tau}, \qquad H_{i,\tau}, U_{i,\tau} \ge 0$$

### 2.2 MOQ、紧致 Big-$M$ 与共享资源约束

1. **MOQ 与紧致上界**：对 $\tau + L_i \ge H$ 的下单（到货超出规划期且无收益），置 $M_{i,\tau} = 0$ 直接关闭变量；对 $\tau + L_i < H$，令
   $$M_{i,\tau} = \min\!\left(\left\lfloor \frac{B_\tau}{c_i} \right\rfloor,\ \max\!\left(\left\lceil U_{i,-1} + \sum_{s=\tau+L_i}^{H-1} (\bar{d}_{i,s} + \hat{d}_{i,s}) \right\rceil,\ \text{MOQ}_i\right)\right)$$
   并向下对齐包装倍数。强制满足
   $$\text{MOQ}_i \cdot y_{i,\tau} \le q_{i,\tau} \le M_{i,\tau} \cdot y_{i,\tau}$$
   该紧致上界不会切掉任何最优解（含单次 MOQ 大于剩余需求的情形），显著强于仅按 $B_\tau / c_i$ 构造的松散上界。
2. **共享变动采购预算（不含固定订货费 $K_i$）**：
   $$\sum_{i \in \mathcal{I}} c_i q_{i,\tau} \le B_\tau, \qquad \forall \tau = 0, \dots, H-1$$
3. **共享仓容（期末库存与到货峰值双约束）**：
   $$\sum_{i \in \mathcal{I}} v_i H_{i,\tau} \le C_\tau + s_\tau^{\text{cap}} \quad (\forall \tau \ge 0), \qquad \sum_{i \in \mathcal{I}} v_i (H_{i,\tau-1} + a_{i,\tau}) \le C_\tau + s_\tau^{\text{cap}} \quad (\forall \tau \ge 1)$$
   到货峰值约束与 Phase 2 `receiving.py` 的先收货后履约 FIFO 硬仓容一致，从优化源头避免延迟收货积压。

---

## 3. 目标函数与 Phase 2 经济利润严格等价性证明

记单位毛利 $m_i = p_i - c_i$，规划期末在途存量 $I_{i,H-1}^{\text{pipe}} = A_{i,\ge H}^{\text{pipe}} + \sum_{\tau : \tau + L_i \ge H} q_{i,\tau}$，终端回收率 $\rho_H, \rho_I \in [0, 1]$（默认 $1.0$），终端欠交准备 $z_i$（默认 $c_i + d_i^{\text{BO}}$）。

### 3.1 Lost Sales 模式
由 `phase2/objective_equivalence.md`，固定需求路径下潜在毛利 $M = \sum_{\tau,i} m_i \bar{d}_{i,\tau}$ 为常数，最大化区间终端调整经济利润 $\Pi^*$ 严格等价于最小化运营损失：
$$J_{\text{B4}}^{\text{LS}} = \sum_{\tau=0}^{H-1}\sum_{i \in \mathcal{I}} \Big( K_i y_{i,\tau} + h_i H_{i,\tau} + (m_i + x_i)\ell_{i,\tau} \Big) + (1-\rho_H)\sum_i c_i H_{i,H-1} + (1-\rho_I)\sum_i c_i I_{i,H-1}^{\text{pipe}}$$

### 3.2 Backorder 模式
由 `phase2/accounting_protocol.md`，规划期内总交付量为 $\sum_{\tau=0}^{H-1}(f_{i,\tau} + b_{i,\tau}) = U_{i,-1} + \sum_{\tau=0}^{H-1}\bar{d}_{i,\tau} - U_{i,H-1}$，其中 $U_{i,-1} + \sum_\tau \bar{d}_{i,\tau}$ 为常数；结合终端欠交准备变动 $Z_0 - Z_H$ 与终端存货折减，最大化 $\Pi^*$ 严格等价于最小化：
$$J_{\text{B4}}^{\text{BO}} = \sum_{\tau=0}^{H-1}\sum_{i \in \mathcal{I}} \Big( K_i y_{i,\tau} + h_i H_{i,\tau} + d_i^{\text{BO}} U_{i,\tau} \Big) + \sum_{i \in \mathcal{I}} (m_i + z_i) U_{i,H-1} + (1-\rho_H)\sum_i c_i H_{i,H-1} + (1-\rho_I)\sum_i c_i I_{i,H-1}^{\text{pipe}}$$

**消除 Phase 0 截断清仓扭曲**：与 `phase0/original_model_reconstruction.md` 中直接将 $\sum c_i q_{i,\tau}$ 计入成本而忽略期末存货残值的旧课程模型不同，上述两个目标均依据资产守恒 $A_t - A_{t-1} = P_t - G_t$ 自动对冲存货资本化价值（默认 $\rho_H = \rho_I = 1.0$ 时无期末清仓惩罚），使滚动窗口末期的补货决策不再产生人为清仓扭曲。

---

## 4. 向 Phase 3C Wagner–Whitin Oracle 的精确退化

`solve_simplified_lot_sizing_milp(spec)` 复用完全相同的 `solve_deterministic_milp` 建模器，仅将问题配置退化为单 SKU、$L=0$、$H_{0,-1}=0$、$H_{0,T-1}=0$、`allow_shortage=False`、无限预算/仓容、关闭 MOQ/包装/整数约束、开启 `include_purchase_in_objective=spec.include_purchase`，直接对接 `SimplifiedLotSizing` 契约并在 Task 2 中验证与 Phase 3C WW DP 目标值零误差一致（最大差 $3.64\times 10^{-12}$）。

---

## 5. 滚动执行与可行性保证

在每个决策期 $t$，求解上述 $H$ 期 MILP 后**仅提取当期决策** $q_{i,0}^*$，经 `verify_order_legality` 核验整件/MOQ/包装倍数/变动预算后提交给 `Engine.submit_orders`，由 Phase 2 引擎揭示真实需求并独立审计状态转移与双路径账务，随后滚动推进至 $t+1$。
