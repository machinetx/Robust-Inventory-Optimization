# Phase 6 — 拉格朗日松弛、SKU 级分解、次梯度优化与原始可行解修复数学规范

> **实现位置**：[`src/decomposition/`](../src/decomposition/__init__.py)（`contracts.py`, `subproblem.py`, `subgradient.py`, `recovery.py`, `lagrangian.py`, `rolling_policy.py`, `validation.py`）。  
> **严格对齐**：[`phase4/milp_formulation.md`](../phase4/milp_formulation.md)、[`phase4/robust_milp_formulation.md`](../phase4/robust_milp_formulation.md) 与 [`phase2/future_solver_validation_protocol.md`](../phase2/future_solver_validation_protocol.md)。

---

## 1. 优化方向与对偶符号约定（杜绝上下界反转）

严格延续 Phase 4 B4/B5 MILP 的**最小化运营损失目标**（与最大化 Phase 2 终端调整经济利润 $\Pi^* = M_{\text{const}} - J^*$ 严格等价）：

$$\min_{x \in \prod_{i \in \mathcal{I}} \mathcal{X}_i,\ s^{\text{cap}} \ge 0} \ J(x, s^{\text{cap}}) = \sum_{i \in \mathcal{I}} J_i(x_i) + \sum_{\tau=0}^{H-1} M_{\text{cap}} s_\tau^{\text{cap}}$$

其中单品可行域 $\mathcal{X}_i$ 包含 SKU $i$ 自身的库存守恒、提前期 $L_i$、整件/MOQ/包装倍数、以及 B5 专属的按 SKU 时间维 Bertsimas–Sim 强对偶鲁棒约束 $(p_{i,\tau}, \pi_{i,\tau,s})$（当 $\Gamma = 0$ 时退化为 B4）。

**三族跨 SKU 耦合约束**（全部化为标准 $g(x) \le 0$ 形式）：
1. **每周变动采购预算**（$\tau = 0, \dots, H-1$，引入乘子 $\lambda^{\text{bud}}_\tau \ge 0$）：
   $$g^{\text{bud}}_\tau(x) := \sum_{i \in \mathcal{I}} c_i q_{i,\tau} - B_\tau \le 0$$
2. **期末共享仓容**（$\tau = 0, \dots, H-1$，引入乘子 $\lambda^{\text{end}}_\tau \ge 0$）：
   $$g^{\text{end}}_\tau(x, s^{\text{cap}}) := \sum_{i \in \mathcal{I}} v_i H_{i,\tau} - C_\tau - s_\tau^{\text{cap}} \le 0$$
3. **到货峰值共享仓容**（$\tau = 1, \dots, H-1$，引入乘子 $\lambda^{\text{peak}}_\tau \ge 0$；$\lambda^{\text{peak}}_0 \equiv 0$）：
   $$g^{\text{peak}}_\tau(x, s^{\text{cap}}) := \sum_{i \in \mathcal{I}} v_i \Big(H_{i,\tau-1} + A_{i,\tau}^{\text{pipe}} + q_{i,\tau - L_i}\mathbb{I}[\tau \ge L_i]\Big) - C_\tau - s_\tau^{\text{cap}} \le 0$$

### 对偶上下界与弱对偶定理
令 $\Lambda = \{(\lambda^{\text{bud}}, \lambda^{\text{end}}, \lambda^{\text{peak}}) \ge 0 : \lambda^{\text{end}}_\tau + \lambda^{\text{peak}}_\tau \le M_{\text{cap}},\ \forall \tau\}$。因对任意 $\lambda \in \Lambda$ 有 $(M_{\text{cap}} - \lambda^{\text{end}}_\tau - \lambda^{\text{peak}}_\tau) \ge 0$，紧急松弛变量 $s_\tau^{\text{cap}} \ge 0$ 在拉格朗日下界求解中恒取最优值 $s_\tau^{\text{cap}} = 0$，得到凹对偶函数：
$$L(\lambda) = \Phi(\lambda) + \sum_{i \in \mathcal{I}} L_i(\lambda)$$

- **损失最小化口径（与 Gurobi `ObjVal` 100% 对齐）**：
  - 拉格朗日对偶函数 $L(\lambda)$ 为**有效下界（Dual LB）**，对偶问题为 **$\max_{\lambda \in \Lambda} L(\lambda)$**；
  - 任意原始可行解 $\tilde{x}$ 给出**有效上界（Primal UB）** $Z(\tilde{x}) \ge Z^*$；
  - 弱对偶三明治不等式恒成立：$L(\lambda^{(k)}) \le L_{\text{best}} \le Z^* \le Z_{\text{best}}^{\text{primal}} \le Z(\tilde{x}^{(k)})$。
- **利润最大化等价口径**：$\Pi(\tilde{x}) = M_{\text{const}} - Z(\tilde{x}) \le \Pi^* \le M_{\text{const}} - L(\lambda)$（即 $M_{\text{const}} - L(\lambda)$ 构成利润的 Dual UB）。

---

## 2. SKU 级完全可分离结构与模型复用

整理各项系数后，常数项与单 SKU 子问题精确分离为：
$$\Phi(\lambda) = -\sum_{\tau=0}^{H-1} \lambda^{\text{bud}}_\tau B_\tau - \sum_{\tau=0}^{H-1} \lambda^{\text{end}}_\tau C_\tau + \sum_{\tau=1}^{H-1} \lambda^{\text{peak}}_\tau \left(\sum_{i \in \mathcal{I}} v_i A_{i,\tau}^{\text{pipe}} - C_\tau\right)$$

$$L_i(\lambda) = \min_{x_i \in \mathcal{X}_i} \left\{ J_i(x_i) + \sum_{\tau=0}^{H-1} \Big(\lambda^{\text{bud}}_\tau c_i + \mathbb{I}[1 \le \tau + L_i < H]\lambda^{\text{peak}}_{\tau+L_i} v_i\Big) q_{i,\tau} + \sum_{\tau=0}^{H-1} \Big(\lambda^{\text{end}}_\tau v_i + \mathbb{I}[\tau + 1 < H]\lambda^{\text{peak}}_{\tau+1} v_i\Big) H_{i,\tau} \right\}$$

**模型持久化与零重建工程设计（[`src/decomposition/subproblem.py`](../src/decomposition/subproblem.py)）**：
- 每个 SKU $i$ 仅在求解初构建**一次**单品 Gurobi MILP（B4 仅 `8` 个 0-1 变量、B5 保留自身 $(p_{i,\tau}, \pi_{i,\tau,s})$ 连续对偶变量）；
- 每次迭代仅就地更新 `2H = 16` 个变量的线性 `.Obj` 属性（`q_{i,\tau}` 与 `H_{i,\tau}`），严禁重建模型；
- 使用每个子问题的 `model.ObjBound` 汇总 $\Phi(\lambda) + \sum_i \text{ObjBound}_i$ 作为严格 Dual LB，即使子问题设置微小 `MIPGap`（默认 `1e-4`）仍数学保证弱对偶零违背。

---

## 3. Polyak 次梯度上升与自适应步长

在迭代步 $k$，求得子问题解 $x^{(k)}$ 后计算三族约束的次梯度（即资源超用量）$g^{(k)} = (g^{\text{bud}}, g^{\text{end}}, g^{\text{peak}})$。为避免大量未激活且有巨大负松弛的仓容分量（$\lambda_j^{(k)} = 0$ 且 $g_j^{(k)} < 0$）压垮分母范数，构造**有效投影次梯度** $d_j^{(k)} = 0\ (\text{若 }\lambda_j^{(k)}=0 \text{ 且 } g_j^{(k)}<0)$，否则 $d_j^{(k)} = g_j^{(k)}$，并采用可选 Camerini–Fratta–Maffioli（CFM）偏转阻尼（默认 $w = 0.25$，当 $\langle d^{(k)}, s^{(k-1)} \rangle < 0$ 时 $s^{(k)} = d^{(k)} + w s^{(k-1)}$）：

$$\alpha^{(k)} = \beta^{(k)} \frac{\max\big(0,\ Z_{\text{best}}^{\text{primal}} - L(\lambda^{(k)})\big)}{\|s^{(k)}\|_2^2 + \varepsilon}$$

$$\lambda^{(k+1)} = \text{Proj}_{\Lambda}\!\left(\lambda^{(k)} + \alpha^{(k)} s^{(k)}\right)$$

- **自适应衰减**：默认 $\beta^{(0)} = 1.5$，连续 `no_improve_limit = 6` 轮无对偶改进则 $\beta \leftarrow \max(10^{-3}, 0.5\beta)$；
- **终止条件**（满足任一即停）：(1) 原始可行且互补松弛成立（全局最优）；(2) 对偶–原始相对 Gap $\le 1\%$；(3) 步长 $\alpha^{(k)} \le 10^{-9}$；(4) 达到最大迭代次数（默认 `60`）。

---

## 4. 纯启发式原始可行解修复伪代码（Primal Feasibility Recovery）

严禁调用整店单体 MILP 兜底。基于纯 Python 精确单品评估器 `evaluate_sku_exact`（$O(H)$ 闭式计算 B4 失销/欠交成本与 B5 精确累计鲁棒失销 $R_{i,\tau}^*$），每次修复仅需约 `5–15 ms`：

```text
Algorithm: Pure-Heuristic Anti-Crowding-Out Primal Feasibility Recovery
Input:  Subproblem candidate orders q^(k), current multipliers lambda^(k), exact beta_{i,tau}(Gamma)
Output: Strictly feasible order matrix q_best satisfying integrality, MOQ, pack, budget & peak/closing capacity

1. Compute two anti-crowding-out SKU priority orderings:
     - order_urgency: descending by (zero-order loss avoided / nominal procurement spend)
     - order_compact: ascending by nominal procurement spend (packs low-CV staples cleanly)

2. Candidate A (Repair Lagrangian Candidate + Polish):
     (a) Forward Budget Repair (tau = 0..H-1):
         While sum_i c_i q_{i,tau} > B_tau:
           For each SKU i with q_{i,tau} > 0, evaluate exact marginal loss per dollar freed
           for (i) pure trim/drop to {0, MOQ, exact-excess, 25%-chunk} and
               (ii) trim + shift to tau+1 weighted by 0.5 * lambda_bud[tau+1].
           Apply minimum marginal-loss-per-dollar action.
     (b) Forward Capacity Repair (tau = 0..H-1):
         While max(closing_vol_tau, peak_vol_tau) > C_tau:
           Trim latest controllable order q_{i, tau - L_i} minimizing exact marginal loss / unit volume.
     (c) Local Polish (merge adjacent lots to save K_i + profitable shortfall top-up + uneconomic drop).
     (d) Single-SKU Gauss-Seidel Coordinate-Descent Lot Staggering (up to 3 sweeps, O(H^2) closed-form
         0/1/2/3-order timing patterns under residual weekly budget & capacity; ZERO MILP calls).

3. Candidates B & C (Lagrangian-Guided Staggered Packing from q = 0):
     For sku_order in (order_urgency, order_compact):
       - Sweep 0: Place each SKU's best staggered 0/1/2/3-order pattern under residual resources,
         scored by Lagrangian-penalized cost J_i(q_i) + sum_tau lambda_bud[tau] * c_i * q_{i,tau}
         (prevents early SKUs from hoarding scarce Week 0-1 budget).
       - Sweeps 1..3: Unpenalized exact single-SKU coordinate-descent sweeps monotonically lowering J(q).

4. Verify exact feasibility (lot rules, budget, closing & peak capacity <= 1e-7) and return minimum-cost q_best.
```
