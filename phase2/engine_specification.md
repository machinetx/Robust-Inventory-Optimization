# 统一库存执行引擎 v2.0.0

本阶段为 Multi-SKU Inventory Optimization under Demand Uncertainty 提供库存执行和独立评价基础设施。研究范围包括决策质量、计算效率与资源经济价值。此引擎只接收外部动作，未接入优化器，也不预测或修复采购量。

## 接口和数据边界

- [state.py](../src/simulation/state.py) 定义单店 Scenario、Product、Resource、State、Order。Scenario.from_snapshot 在既有 Snapshot.checked 之后按 SKU 字典序投影字段。产品、资源、订单和状态使用冻结数据类与元组。所有数量向量按 case.keys 对齐。订单保留原始量与剩余量，库存位置只能由余额推导。
- [engine.py](../src/simulation/engine.py) 提供 Engine(case, mode, terminal)。默认 lost_sales，可选 backorder。reset() 重建原开场，reset(initial_state) 接受同一期、同一商品顺序的替代合法初态。Phase 1 的暖启动与企业样例均有测试。接续既有企业单按其承诺日期收货，新单才按当前交期推算。
- 只接受同一数量量纲、币种、时间和容量单位。整件不可分，连续量支持缩放单位及小数订货步长。外部金额与数量必须另有匹配配置。FreshRetailNet 没有美元成本，合成连续测试用 synthetic 记账单位。
- [receiving.py](../src/simulation/receiving.py) 实现唯一 FIFO。[accounting.py](../src/simulation/accounting.py) 计算外部经济利润及终值。[audit.py](../src/simulation/audit.py) 不调用收货、状态更新和记账函数，直接查验事件及总账。[metrics.py](../src/simulation/metrics.py) 汇总。
- [decision_context.py](../src/decision_context.py) 构造在线信息。[evaluation.py](../src/evaluation.py) 的 run_period 先调用 propose(ctx)，提交成功后调用 reveal(t)。外部动作失败时不揭示需求。引擎仍处于 decision，可显式提交另一组合法动作，运行器不会自动重试或缩量。
- [offline_contracts.py](../src/simulation/offline_contracts.py) 隔离完美信息数据契约与零交期数学验算输入。

## 调用示例

以下示例使用冻结开场和合成零需求，仅作接口演示。真实路径由受信运行器在提交之后提供。

```python
from src.freeze import load_frozen
from src.simulation.state import Scenario
from src.simulation.engine import Engine
from src.evaluation import run_period

snapshot, history = load_frozen(".")
case = Scenario.from_snapshot(snapshot)
engine = Engine(case)
result = run_period(engine, case.initial.period, history,
                    lambda ctx: {}, lambda t: dict.fromkeys(case.keys, 0))
summary = engine.finalize()
```

|进入阶段|唯一正常操作|返回与变化|
|---|---|---|
|ready|begin_period(t)|必须是下一期且有资源。收货并清旧欠，返回决策态，转 decision|
|decision|submit_orders(plan)|映射或键值对列表、元组。按 SKU 原子校验，返回本期新单，转 committed|
|committed|settle_period(demand)|要求每商品一项，校验数量后生成 PeriodResult，审计成功才写账。状态时间推进至 t+1，转 ready|
|至少一期已结算的 ready|finalize()|汇总一份账本，转 final。重复调用返回结果副本|
|final|reset()|清除本次轨迹，开始新实验|

reset 是显式重开整条轨迹，不能在已有账本中撤单。get_state 返回当前冻结状态，get_ledger 返回逐期元组，包含 opening、decision、closing、receipts、submitted、flows、money、audit。错误顺序抛 RuntimeError，输入违规抛 ValueError，守恒或独立复算冲突抛 AuditError。结算失败不追加流水，已提交订单保持锁定。生产实验遇到审计异常必须停止并留证。

## 确定性及边界

每 SKU 每期最多一笔正订单。未列 SKU 等同明确零订货，需求表必须完整。新单号为 p{期号}/{SKU}，跨期防重，冲突即拒绝。整数库存用整数加减严格相等。连续量守恒、实数资源检查绝对容差 1e−9，连续包装按倍数商距整数至多 1e−9 且正单至少一包。独立账务检查绝对容差 1e−8 记账单位，不在中间步骤舍入。审计记录未经截去正浮点尾差的原始最大超额。单位成本固定，不支持滚动批次成本、易腐损耗、实际未来价格重估。资源逐期读取，现货本身已超过新容量时停止，不在运行中偷偷减库存。

在途按到期顺序处理，每期复杂度主要来自在途排序 O(M log M) 和 SKU 遍历 O(N)，M 为当期未收订单数。内存保留完整轨迹及订单事件，长期积压会增加开销。[性能记录](performance_benchmark.csv) 仅涵盖合成执行、独立审计和核算。
