# Phase 3C — Wagner–Whitin 动态规划验算工具数学规范

> **定位**：离线精确数学验算基准（Verification Oracle），绝不作为在线回测竞争策略接入 `src/simulation/engine.py`。用于为 Phase 4 确定性 MILP（B4 退化检验）与 Phase 6 拉格朗日单品子问题提供零误差黄金参考解。

---

## 1. 数学模型与契约对齐

核心数据契约严格继承 [`src/simulation/offline_contracts.py`](../src/simulation/offline_contracts.py) 中冻结的 `SimplifiedLotSizing`，并在 [`src/dp/wagner_whitin.py`](../src/dp/wagner_whitin.py) 中通过 `WagnerWhitinProblem` 扩展支持按期变动成本 $(c_t, K_t, h_t)$ 与非零初始库存 $I_0 \ge 0$。

### 1.1 问题设定

给定单商品有限规划期 $t = 1, \dots, T$：
- 确定性非负需求：$d_t \ge 0$；
- 零提前期（$L = 0$）、无产能上限、无共享预算/仓容约束、无 MOQ 与包装倍数、不允许缺货/失销（需求 100% 满足）；
- 成本参数：单位变动采购成本 $c_t \ge 0$、固定订货成本 $K_t \ge 0$、单位期末持有成本 $h_t \ge 0$；
- 边界条件：初始库存 $I_0 \ge 0$（`SimplifiedLotSizing` 固定 $I_0 = 0$），期末库存约束 $I_T = 0$（`terminal_inventory_zero=True` 时要求 $I_0 \le \sum_{t=1}^T d_t$；若关闭该约束且 $I_0 > \sum_t d_t$，则最优计划为全零订货 $q_t = 0$）。

库存平衡与目标函数：
$$I_t = I_{t-1} + q_t - d_t, \quad I_t \ge 0,\ q_t \ge 0,\quad t = 1, \dots, T$$
$$J(q) = \sum_{t=1}^T \Big( K_t \mathbb{1}[q_t > 0] + h_t I_t \Big) + \mathbb{1}[\text{include\_purchase}] \sum_{t=1}^T c_t q_t$$

当 $c_t \equiv c$ 为常数且 $I_0 = I_T = 0$ 时，$\sum_{t=1}^T q_t = \sum_{t=1}^T d_t$，故变动采购项 $c \sum_{t=1}^T d_t$ 为常数，两种口径（`include_purchase=True/False`）具有完全相同的最优订货集合与精确常数差 $J_{\text{incl}}^* - J_{\text{excl}}^* = c \sum_{t=1}^T d_t$。当 $c_t$ 随期变动时，强制要求 `include_purchase=True`（否则报错），避免丢弃影响最优性的价格差异项。

---

## 2. 非零初始库存 $I_0 > 0$ 的精确冲减定理

设累计需求 $D_t = \sum_{s=1}^t d_s$（$D_0 = 0$）。定义：
- 不可避免的期初库存结转轨迹：$I_t^{\text{init}} = \max(0, I_0 - D_t)$；
- 冲减后的净需求序列：$\tilde{d}_t = \max(0, D_t - I_0) - \max(0, D_{t-1} - I_0) \ge 0$；
- 净库存轨迹：$\tilde{I}_t(q) = \sum_{s=1}^t (q_s - \tilde{d}_s)$（对应 $\tilde{I}_0 = 0$）。

**定理 1（精确分解）**：对任意非负订货计划 $q \in \mathbb{R}_{\ge 0}^T$ 及所有 $t = 1, \dots, T$，恒有
$$I_t(q) = I_t^{\text{init}} + \tilde{I}_t(q)$$
且原问题可行域 $\{q \ge 0 : I_t(q) \ge 0\ \forall t,\ I_T(q) = 0\}$ 与净需求问题可行域 $\{q \ge 0 : \tilde{I}_t(q) \ge 0\ \forall t,\ \tilde{I}_T(q) = 0\}$ **完全重合**。目标函数精确分解为
$$J(q) = \underbrace{\sum_{t=1}^T h_t I_t^{\text{init}}}_{H^{\text{init}} \text{（常量）}} + \underbrace{\sum_{t=1}^T \Big( K_t \mathbb{1}[q_t > 0] + h_t \tilde{I}_t(q) + \mathbb{1}[\text{incl}] c_t q_t \Big)}_{\tilde{J}(q)}$$

**证明要点**：
- 当 $D_t \le I_0$ 时，$\tilde{d}_1 = \dots = \tilde{d}_t = 0$，$I_t^{\text{init}} = I_0 - D_t \ge 0$，于是 $\tilde{I}_t(q) = \sum_{s=1}^t q_s \ge 0$ 且 $I_t(q) = I_0 - D_t + \sum_{s=1}^t q_s = I_t^{\text{init}} + \tilde{I}_t(q) \ge 0$ 自动满足；
- 当 $D_t > I_0$ 时，$I_t^{\text{init}} = 0$，$\sum_{s=1}^t \tilde{d}_s = D_t - I_0$，故 $I_t(q) = I_0 + \sum_{s=1}^t q_s - D_t = \sum_{s=1}^t (q_s - \tilde{d}_s) = \tilde{I}_t(q)$。

由此，求解带 $I_0 > 0$ 的问题等价于先调用 `net_initial_inventory` 计算 $(\tilde{d}, I^{\text{init}}, H^{\text{init}})$，在零初态净需求问题上求解最优 $\tilde{J}^*$，最终加回期初结转持有成本 $H^{\text{init}}$。**严禁直接忽略 $I_0$ 或遗漏 $H^{\text{init}}$**。

---

## 3. 零库存订货性质（ZIO）与适用边界

### 3.1 凹成本极点定理与 ZIO

在无产能上限条件下，采购函数 $p_t(q_t) = K_t \mathbb{1}[q_t > 0] + c_t q_t$（$K_t \ge 0$）与线性持有函数 $h_t \tilde{I}_t$ 均为凹函数，因此总成本 $\tilde{J}(q)$ 在有界多面体 $P = \{(q, \tilde{I}) \ge 0 : \tilde{I}_t = \tilde{I}_{t-1} + q_t - \tilde{d}_t,\ \tilde{I}_0 = \tilde{I}_T = 0\}$ 上为凹函数，必在某极点达到全局最小。由单源网络流生成树性质，极点不存在正流量环，故对所有 $t = 1, \dots, T$ 满足**冲减后零库存订货性质（ZIO）**：
$$\tilde{I}_{t-1} \cdot q_t = 0, \quad \forall t = 1, \dots, T$$
（当 $I_0 = 0$ 时 $\tilde{I} \equiv I$，直接退化为经典形式 $I_{t-1} \cdot q_t = 0$；当 $I_0$ 部分覆盖某期 $t^*$ 需求使得 $D_{t^*-1} < I_0 < D_{t^*}$ 时，原库存 $I_{t^*-1} = I_0 - D_{t^*-1} > 0$ 而必须订货 $q_{t^*} > 0$，但净库存 $\tilde{I}_{t^*-1} = 0$ 仍严格满足 ZIO。）

### 3.2 非投机条件（Non-Speculative / No-Arbitrage Condition）

对于按期变动的采购成本 $c_t$，经典 Wagner–Whitin 理论（及 `phase2/future_solver_validation_protocol.md` 中 Phase 6 乘子检查条款）要求逐期满足**无投机条件**：
$$c_t + h_t \ge c_{t+1}, \quad \forall t = 1, \dots, T - 1$$
（数值容差 $10^{-12}$）。
- 若某期违反 $c_t + h_t < c_{t+1}$，则提前在第 $t$ 期低价囤货并支付持有费 $h_t$ 严格优于在第 $t+1$ 期采购，从而破坏经典 WW 计划期单调性，且可能在零需求期（$\tilde{d}_t = 0$）甚至原初态未耗尽时触发套利性订货。
- 本实现默认采用严格模式（`allow_speculative=False`）：一旦检测到任意期违反 $c_t + h_t \ge c_{t+1}$，立即抛出显式异常 `SpeculativeCostError` 并指明违规期号，绝不静默返回错误或误导性结果。
- 仅当调用方显式指定 `allow_speculative=True` 时，才运行通用 $O(T^2)$ 凹批量 DP（对净需求问题仍全局精确），同时在 `WagnerWhitinSolution` 中标记 `is_non_speculative=False` 并写入 `speculative_violations` 与 `warnings`。

### 3.3 边界与退化情形处理

| 边界情形 | 精确数学行为 |
|---|---|
| 全零需求（$d_t \equiv 0$） | $q_t^* = 0$，再生点集合为空 `()`，总成本为 $H^{\text{init}}$（$I_0=0$ 时为 $0$） |
| 间歇零需求（部分 $d_t = 0$） | 当区间累计净需求 $Q(j, k) = 0$ 时区间成本严格为 $0$（不计 $K_j$）；同成本平局优先不在 $\tilde{d}_j = 0$ 期下单 |
| 单期问题（$T = 1$） | $q_1^* = \max(0, d_1 - I_0)$，$I_1^* = \max(0, I_0 - d_1)$ |
| $K = 0, h > 0$ | 严格退化为逐期按需采购（Lot-for-Lot，$q_t^* = \tilde{d}_t, \tilde{I}_t^* = 0$） |
| $h = 0, K > 0$ | 严格退化为在**首个正净需求期**一次买齐全部剩余需求（不在前导零需求期无故下单） |
| $K = 0, h = 0$（常数 $c$） | 所有可行解成本等价；确定性平局规则优先无零需求下单与较大 $j$（即 Lot-for-Lot 零库存解） |
| 多最优解成本等价 | 确定性平局规则保证完全可复现；独立枚举器同步统计 `optimal_plan_count` |

---

## 4. $O(T^2)$ 前向动态规划递推与无相减累加实现

令 $F(k)$（$k = 0, 1, \dots, T$）表示满足前 $k$ 期净需求 $\tilde{d}_1, \dots, \tilde{d}_k$ 且第 $k$ 期末净库存 $\tilde{I}_k = 0$ 时的最小增量成本，初值 $F(0) = 0$。

对每个状态 $k = 1, \dots, T$，枚举最近一次再生区间起点 $j \in \{1, \dots, k\}$：
$$F(k) = \min_{1 \le j \le k} \Big\{ F(j - 1) + C(j, k) \Big\}$$
其中区间 $[j, k]$ 的累计净需求为 $Q(j, k) = \sum_{s=j}^k \tilde{d}_s$：
- 若 $Q(j, k) = 0$，则 $C(j, k) = 0$；
- 若 $Q(j, k) > 0$，则
$$C(j, k) = K_j + \mathbb{1}[\text{incl}] c_j Q(j, k) + \sum_{s=j+1}^k \tilde{d}_s \sum_{r=j}^{s-1} h_r$$

**数值稳定性设计（无减法 $O(1)$ 内层递推）**：对固定 $k$，让 $j$ 从 $k$ 递减至 $1$：
- 初始化 `cum_q = 0`, `cum_hold = 0`；
- 每步当 $j < k$ 时更新 `cum_hold += h[j] * cum_q`，再更新 `cum_q += net_d[j]`。

该递推仅含非负加法、彻底避免前缀和相减引起的浮点有效数字抵消（catastrophic cancellation），每个 $(j, k)$ 仅需 $O(1)$ 算术操作，总时间复杂度严格为 $\Theta(T^2)$，回溯空间复杂度 $O(T)$（开启 `record_table=True` 记录完整上三角状态转移表时为 $O(T^2)$）。

---

## 5. 与 Phase 4 / Phase 6 衔接的验算误差容限

严格继承 [`phase2/future_solver_validation_protocol.md`](../phase2/future_solver_validation_protocol.md) 预登记标准：
- 目标值一致判定：
$$|J_{\text{DP}} - J_{\text{Ref}}| \le 10^{-8} + 10^{-10} \max(|J_{\text{DP}}|, |J_{\text{Ref}}|)$$
- 相对误差分母：$\max(1, |J_{\text{DP}}|, |J_{\text{Ref}}|)$；
- 独立重算一致性：库存守恒误差 $\le 10^{-10}$，成本分项独立重算误差 $\le 10^{-10}$，ZIO 检验 $\max_t |\tilde{I}_{t-1} q_t| \le 10^{-10}$；
- 允许存在成本等价的不同最优订货计划，判定以原始可行性、终端库存一致及最优目标值在容限内为准。
