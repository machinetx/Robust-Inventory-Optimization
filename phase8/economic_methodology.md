# Phase 8 — 供应链经营决策、资源定价与溢价上限数学方法论规范

> **对应实现**：[`src/decision_analysis/`](../src/decision_analysis/__init__.py)（`scenarios.py`, `diagnostics.py`, `resource_pricing.py`, `supplier_valuation.py`, `service_frontier.py`）。  
> **数据与执行契约**：全部反事实参数扫描严格限定在 CA_1 12 SKU **26 周 Validation 期（Period `200–225`，Lost Sales 主模式）**；所有参数扰动仅在内存不可变副本上构造，零修改冻结配置与历史产物；`L >= 1` 全部直接经由 Phase 2 冻结 `Engine` 执行与审计，`L = 0` 使用保持完全相同核算与硬仓容收货法则的审计算子。

---

## 1. 共享资源边际价值：有限差分 vs. 拉格朗日影子价格

### 1.1 26 周滚动有限差分边际价值
令 $\Pi(B, C)$ 表示在周变动采购预算 $B$ 与共享仓容 $C$ 下，策略经过 26 周 Phase 2 `Engine` 滚动执行并扣除终端调整后的实现总经济利润（单位：USD）。沿参数扫描网格 $R_0 < R_1 < \dots < R_M$，定义相邻档位的向后有限差分：
$$\text{MV}_{26\text{w}}(R_m) := \frac{\Pi(R_m) - \Pi(R_{m-1})}{R_m - R_{m-1}}, \qquad \text{MV}_{\text{weekly}}(R_m) := \frac{\text{MV}_{26\text{w}}(R_m)}{26}$$
- 预算扫描网格：$B = \mu_B \cdot \$3,470.121875$，$\mu_B \in \{0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.50\}$；
- 仓容扫描网格：$C = \mu_C \cdot 7,788.5$ 标准位，$\mu_C \in \{0.60, 0.80, 1.00, 1.20, 1.50\}$。由于基准初始收货前现货为 `2,602` 件（$\le 0.60 \times 7,788.5 = 4,673.1$），全部 5 档仓容均无需删减初始现货，第 200 期到货溢流由 Phase 2 FIFO 硬仓容引擎自动顺延。

### 1.2 单步对偶影子价格与精确单体 MILP 有限差分对照
在 Period `200`（8 周前瞻最小化运营损失 $\min J(x)$，精确 `MIPGap = 0.01%`）及三种资源制度（基准 `1.0B/1.0C`、紧预算 `0.8B/1.0C`、紧仓容 `1.0B/0.6C`）上，依据拉格朗日对偶函数 $L(\lambda) = \min_{x \in \mathcal{X}} [J(x) + \lambda^\top (Ax - b)]$ 的包络定理一阶近似：
1. **首周预算微扰**（$B_0 \to B_0 + \Delta B_0,\ \Delta B_0 = \$150$）：
   $$\text{FD}_{B_0} := \frac{J^*(B_0) - J^*(B_0 + \Delta B_0)}{\Delta B_0} \approx \lambda^{\text{bud}}_0$$
2. **全 8 周统一预算微扰**（$B_\tau \to B_\tau + \Delta B,\ \Delta B = \$150/\text{周}$）：
   $$\text{FD}_{B,\text{all}} := \frac{J^*(B) - J^*(B + \Delta B \mathbf{1})}{\Delta B} \approx \sum_{\tau=0}^{7} \lambda^{\text{bud}}_\tau$$
3. **全 8 周统一仓容微扰**（$C_\tau \to C_\tau + \Delta C,\ \Delta C = 300\text{ 槽位}$）：
   $$\text{FD}_{C,\text{all}} := \frac{J^*(C) - J^*(C + \Delta C \mathbf{1})}{\Delta C} \approx \sum_{\tau=0}^{7} \left(\lambda^{\text{end}}_\tau + \lambda^{\text{peak}}_\tau\right)$$

在非凸整数规划（含固定费 $K_i y_{i,\tau}$ 与 MOQ）中，最优价值函数 $J^*(b)$ 为分段非光滑阶梯函数而非光滑凸函数，因此对偶乘子 $\lambda^*$ 给出的是**拉格朗日凸包松弛的次梯度斜率**，与真实有限差分 $\text{FD}$ 之间必然存在由离散并单跳变造成的有限偏差（本实验量化了该偏差的量级与机制）。

---

## 2. 供应商交易条件改善与盈亏平衡单价溢价（Breakeven Price Premium）

### 2.1 MOQ 比例与提前期稳态暖启动口径
- **MOQ 扫描**：$\text{MOQ}_i(\rho) = \lceil \rho \cdot \bar{d}_i^{\text{ref}} \rceil$（$\rho = 0$ 时取 `0`），扫描 $\rho \in \{0\%, 10\%, 25\%\text{（基准）}, 50\%, 100\%\}$。
- **提前期扫描 $L \in \{0, 1\text{（基准）}, 2, 3\}$ 周（稳态无偏暖启动协议）**：
  - 为确保各提前期在 Period `200` 决策时刻拥有完全一致的可用现货（`5,204` 件），避免长提前期在前 $L-1$ 周因冷启动无货到达而产生人为缺货偏差：
    - $L = 1$（冻结基准）：初始现货 `2,602` + 第 200 期到货在途 `2,602`（决策态现货 `5,204`，余在途 `0`）；
    - $L \in \{2, 3\}$（Phase 2 `Engine` 直接执行）：初始现货 `2,602` + 连续 $L$ 笔稳态在途订单（每笔 `2,602` 件，分别于第 `200, 201, ..., 200+L-1` 期到达）。由于 Phase 2 会计公式 `economic_profit = rev - buy - fixed - hold + (oh1 + it1 - oh0 - it0)` 对期初在途按进价全额计入 `-it0`，稳态暖启动**零引入免费库存或账面补贴**；
    - $L = 0$（即时补货反事实）：因冻结 `Product` 强制 `lead_time >= 1` 且 `Engine` 将收货置于下单前，单独构造遵循完全相同 `account()`、`Terminal.close()`、FIFO 硬仓容 `receive()` 与 `[t-24, t-1]` 信息隔离的审计执行器，期初现货取 `5,204`（零在途），当周下单当周在硬预算与硬仓容约束下即时收货并履约。

### 2.2 最高可接受采购单价溢价双口径测算
比较基准条件供应商 $A$（单价 $c_i$，实现 26 周利润 $\Pi_A$）与改善条件供应商 $B$（如低 MOQ / 短提前期，单价 $c_i(1 + \alpha)$，固定售价 $p_i$ 与年持有率 $25\%$ 不变，$h_i(\alpha) = h_i(1+\alpha)$，实现利润 $\Pi_B(\alpha)$）：
1. **一阶利润增量摊薄法（Analytical Profit-Dilution Approximation）**：
   $$\Delta c_{\text{dil}} = \frac{\Pi_B(0) - \Pi_A}{Q^{\text{purch}}_B} \quad (\text{USD/件}), \qquad \alpha_{\text{dil}} = \frac{\Pi_B(0) - \Pi_A}{\sum_{t,i} c_i q_{B,i,t}} \times 100\%$$
2. **26 周滚动精确二分回测法（Exact Rolling Bisection）**：
   在区间 $\alpha \in [0, \alpha_{\text{hi}}]$ 上直接调用 Phase 2 `Engine` 运行二分搜索（6 轮细化），求解满足 $\Pi_B(\alpha^*) \approx \Pi_A$ 的精确盈亏平衡溢价 $\alpha^*$ 及等效均价增量 $\alpha^* \cdot \bar{c}$（$\bar{c} = \$1.2151/\text{件}$）。该方法完整计入了单价上涨带来的**周预算实际购买力缩水**（$\sum c_i(1+\alpha)q_i \le B$）、**持有费同步微增**以及**最优订货策略重优化**等二阶效应。

---

## 3. Cost–Service 有效前沿与成本拐点口径

在 26 周 Validation 上，通过向决策模型与 `Product` 注入额外失销惩罚 $x^{\text{extra}} \in \{0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0\}$ USD/件，并结合 B5 鲁棒旋钮 $\Gamma \in \{0.25, 0.5, 1.0, 2.0, 3.0\}$（$x^{\text{extra}} = 0$），同时追踪两项核心成本指标与微观即时满足率 $F \in [0, 100\%]$：
1. **现金总运营成本**：$C_{\text{cash}} = \text{Procurement Spending} + \text{Fixed Order Cost} + \text{Holding Cost}$；
2. **非货款运营费用**：$C_{\text{opex}} = \text{Fixed Order Cost} + \text{Holding Cost}$（剥离期末库存波动造成的采购现金流噪声，更清晰反映库存运营摩擦）；
3. **有效前沿（Pareto Frontier）与边际服务成本**：筛选非支配点集（不存在满足率更高且成本更低的点），按满足率升序计算每额外提升 `1` 个百分点（`+1 pp`）满足率的边际成本 $\Delta C / \Delta F_{\text{pp}}$，将斜率出现数量级跃升的区间定义为**成本拐点（Inflection Point）**。
