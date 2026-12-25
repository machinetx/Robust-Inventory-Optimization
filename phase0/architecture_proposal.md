# Multi-SKU Inventory Optimization and Replenishment Decision System

仅为后续设计建议。本次没有创建下列业务模块或变动原目录。建议课程代码与历史结果固定为可回归的旧版本，未来新实现单独放置。

|建议相对路径|职责与接口|现有资产及处置|
|---|---|---|
|src/adapters/|Data Adapter 输出门店、商品、周期、观察量、价格、可用时间和质量标记|封装 数据.py 的 melt、日历关联与周求和。重写选样、完整周、价格补齐和截点过滤|
|configs/ 与 src/config/|Parameter Configuration 校验单位、证据、静态值和生效范围|保留 models.py 的非负、唯一键与全网格检查，扩展为可见性、物理单位及跨字段校验。移出硬编码|
|src/state/|Inventory State 记录期初现货、欠单、按到期日和 SKU 的在途、剩余资源|现有净库存作回归依据。重写显式管道、期初与容量处理|
|src/policies/|Replenishment Policy 从可见快照返回建议订单及依据|未来 B0、B1 独立规则，B2、B3 共用模型构件。B4 单独离线入口，禁止进入真实决策|
|src/optimization/|Optimization Model 分离数据、约束生成、求解器和结果|保留 MOQ、预算、提前期平衡、支持函数分组与验证。封装 Gurobi、Gap 和条件 LP。区分保守上界与精确联合目标，补终值和实际执行限制|
|src/simulation/|Simulation Engine 按统一事件顺序推进、每期只兑现当前动作|重写 experiments.py 22–70 的固定回放循环；清欠顺序可复用为测试。分离收货溢出、失销/欠货和订单可执行性|
|src/metrics/|KPI Evaluation 从不可变流水计算成本、即时满足、件周、末欠、资源峰值|复用 shortage_breakdown 的恒等式及分项口径，封装 resource_stats。拆分计划、回放、跨期成本|
|src/scenarios/|Scenario Analysis 定义参数覆盖与外生历史、压力路径|封装 SCENARIOS、预算倍数和情景标签，禁止策略直接访问未来样本|
|src/experiments/、runs/、tests/|Experiment Management 固化版本、输入哈希、随机种子、日期、求解日志、结果目录与回归|现有 write_csv 和 plots.py 可直接用于兼容列的历史展示，重写主循环、实验编号、独立验证与比较|

## 数据契约

- 统一键 (source,store_id,sku_id,period_start)，附 period_end、observed_at、available_at、frequency、days_covered、quantity_unit、currency、sales_obs、stockout_mask、availability、demand_method、sell_price、促销和缺失原因。保留原始 d、wm_yr_wk、dt 和来源行，区分观测销量、潜在需求估计与仿真需求。时间有效性优先于文件顺序。
- SKU 与供应条款按店品、供应商和生效区间提供 unit_cost、fixed_cost、holding_rate 与时间基准、backorder_penalty、lost_margin、MOQ、pack_size、lead_time、unit_volume、可分割性。共享预算、容量、初始现货、旧欠、在途、接收和终端规则单独输入。每项带单位、证据、版本和默认值来源。未知值不得静默填成零。
- 建议订单和可执行订单分别记录。共享资源下 B0/B1 也须统一分配和取整规则，记录截减理由，不能给启发式无限预算。策略只拿快照和合法外生计划，仿真端持有真实未来路径。模型和流水都能重构到货、成本与资源。
- M5 与 Fresh 可共用事件推进、在途和 KPI 框架，前提是时间步、可分割性和计量契约一致。Fresh 需额外的小时删失、折扣解释、缩放换算与可选保质期/报损模块。M5 需上市/价格可见性和长期周映射。没有真实转换时禁止共用美元或整件比较。MABIM 只借鉴到货队列、容量接收和多情景组织，不能照搬先销后收的时序或其费率。

## 依赖与阶段建议

1. Phase 1 先落实只读数据契约、完整周验证、时点隔离、参数单位和版本、旧结果金标准、初态与成本定义。保留所有 M5 原表、原周表、JSON、课程代码、README、结果及参考包来源。用现有 Python、pandas、NumPy；Parquet 依赖现有 PyArrow。
2. 契约稳定后先验证状态转移、库存守恒、超仓和跨界账户，再接单期决策与 B0/B1，建立共享约束下的比较基线。
3. 在同一状态与计费规则上封装 Gurobi 和 B2/B3，再单独建离线 B4。先小例枚举对账，再放大 SKU 和时域。保持 Γ 行支持函数、检查单向保证范围，按业务目标决定是否需要联合最坏成本。
4. 最后才做滚动实验、敏感性、压力与独立评估。不同店品或配置应仅替换适配器输出和参数文件。新业务机制先扩契约与状态测试，再接政策。无需前端、RL、额外预测器或自研求解器。
