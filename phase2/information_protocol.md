# 在线信息与离线参考的边界

## 普通接口

B0 正态目标库存、B1 EOQ + 周期 (s,Q)、B2 周期 (s,S)、B3 经验分位数目标库存、B4 确定性 MILP、B5 鲁棒 MILP 未来只接收 DecisionContext。以最新编号为准，Phase 1 文档中完美信息旧编号 B4 自此对应 B6。未修改旧协议文件，未实现任何正式策略。

运行器持有 History、引擎和需求提供器。引擎不持有销售历史。build_context 只在 decision 阶段调用。History.get_sales_history(t,24) 在内部按已结算历史校验后返回固定窗口，向策略发放的内容严格限制如下。

|字段|口径|
|---|---|
|period、as_of_period|均为当前期 t 的收货、清欠之后，采购提交之前|
|history_window_start、history_window_end|t−24 至 t−1，含端点。首次 176–199|
|store_id、sku_ids、units|同门店、同训练冻结 SKU 顺序，数量、币种、容量、时间量纲|
|historical_observed_sales、historical_known_prices|按 SKU 排列的 24 项历史序列，期序升序。缺价为 None，无未来补值|
|historical_mean、historical_std、historical_quantiles|24 期均值、样本标准差 ddof=1、线性插值 10%、50%、90% 分位数。缺期拒绝构建|
|product_parameters|已知的冻结合同和实验成本、参考售价、交期、MOQ、包装、体积、可分性。只投影 Product 声明字段|
|resource_constraints|本期共享采购预算和仓容|
|allowed_future_information|空元组。没有未来需求、未来实际售价或可查询历史的回调|
|current_inventory、current_backorders、pipeline_orders、inventory_position|本运行器独有的决策状态，未收余额包含延期单|

不得把 Phase 1 全历史均值、未来成交记录、全量 DataFrame、History、引擎或者需求提供器放进策略。训练冻结合同保持固定，历史价格序列滚动。不同估计方法只能在相同窗口上构造。旧欠和商品价格均按固定参考售价核算。初态相同，运行后不共享内生状态。

通过冻结数据类、原始数值与不可变元组传值，产品、资源、订单重新构造。exogenous_hash 对除最后四项内生字段外的规范化 JSON 计算 SHA-256，另记期初和决策状态哈希。相同门店、时期、商品及资源情景内要求外生哈希相同。不同容量不得强制相等。提交失败不揭示需求，提交后不允许改订单。此处提供 Python 对象级隔离，不能阻止恶意代码主动读取磁盘或检查解释器调用栈。将来若接入不可信策略，须另外隔离进程和文件权限。

## 仅离线的 B6

OracleContext 位于独立模块，普通引擎和在线入口均不导入它。字段仅定义情景、目标、初态、终值哈希，SKU、期序及未来需求和价格矩阵。没有生成实例或读取测试路径。B6 未来必须使用同一可行域、需求口径、经济目标、成本、初态、资源和终端处理，且得到可证明的最优解，才能称为对应目标的完美信息理论参考。限时可行解需另报界和间隙。
