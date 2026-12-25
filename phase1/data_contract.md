# 数据契约 v1.0.0

实现位于 src/contracts.py。表以单个来源、单个门店、一个版本为业务快照。HistoricalSales 可按店拆分。业务表的门店由 Snapshot.store_id 与清单绑定，禁止跨门店直接拼接相同 SKU。时间用从 1 开始的整数 period_id，M5 按零售周，Fresh 按自然日，企业示例按周。日期以本地经营日表示，无时区偏移。ID 使用非空字符串，读 CSV 时保留前导零。数值必须有限。除明示可空外，字段都必填。扩展列允许保留。

## HistoricalSales

主键 (source,store_id,sku_id,period_id)，同店品日期也唯一。validate_sales 校验。原始销量仅代表成交的观测量，真实潜在需求未提供，禁止默认补造 demand 列。

|字段|类型及约束|含义和单位|
|---|---|---|
|date|datetime64|M5 周六或 Fresh 自然日|
|period_id|正整数|同一来源日期和序号单调一一对应|
|store_id、sku_id、source|字符串|门店、商品、数据来源|
|observed_sales|非负数|M5 为整数 item，Fresh 为连续 scaled_sales_unit|
|selling_price|正实数或空|每销售单位售价。M5 按 USD，缺价为未知，Fresh 无价|
|availability_flag|nullable boolean|整期可售证据。未知保留空|
|stockout_flag|nullable boolean|M5 全未知，Fresh 为营业时间曾缺货|
|quantity_unit|字符串|禁止同表混合不同量纲|

M5 扩展列 category、wm_yr_wk、period_end、split、price_record、zero_sales 保留原分类、零售周、周五、开发阶段、价格是否缺失、是否零成交。用缺价和零成交作为风险信号，不据此断言下架或缺货。销售和价格统一假定期末结算后才可用。Fresh 在 Arrow 批次保留源字段，store_id 规范化为字符串，product_id 原值保留，并提供 sku_id。

## ProductMaster

主键 sku_id。校验 validate_products。下表金额均用 currency、数量用 quantity_unit、周期用 time_unit、体积用 capacity_unit 表示。

|字段|类型和范围|量纲与含义|
|---|---|---|
|sku_id、category|字符串|商品及类别|
|purchase_cost、selling_price_reference|正实数|金额/单位，进价和参考售价，负毛利另报警|
|holding_cost、backorder_cost|非负实数|金额/单位/期，分别针对期末现货及未清欠货|
|lost_sales_penalty|非负实数|金额/单位，失销的额外损失，不含未实现毛利|
|fixed_order_cost|非负实数|金额/SKU 正订单|
|minimum_order_quantity|非负数|MOQ 下限，0 表示无最低量|
|order_multiple|正数|正订单必须符合的最小步长，和 MOQ 独立|
|lead_time|整数 ≥1|下单到到货的周期数|
|unit_volume|正数|容量单位/数量单位|
|quantity_unit、is_divisible|字符串、布尔|item 不可分，MOQ 与倍数也须整数。scaled_sales_unit 必须可分|
|currency、capacity_unit、time_unit|字符串|全店一致，同资源表逐项匹配|

基准附加 reference_weekly_demand、unit_margin、unrealized_margin、minimum_feasible_order、gross_margin、annual_holding_rate、price_period 和历史估计元数据。最后两个率为无量纲比例和年率。最小可行正单取 max(1,ceil(MOQ/倍数))×倍数。历史回归表允许未建模项为空，不能通过新主表接口导入。

## ResourceConstraints

主键 period_id，正整数连续升序。purchasing_budget 为每期可用的正金额，warehouse_capacity 为正容量。currency、capacity_unit、time_unit 均必填非空字符串。基准 USD、standard_slot、week。商品和资源表必须使用同一单位，首次决策期必须存在。真实资源不能仅凭换单位标签转换。

## InventoryState

每份快照每个 sku_id 一行，跨快照主键 (as_of_period,sku_id)。as_of_period 为正整数，所有行同一时点。on_hand、backorders 为非负数量，quantity_unit 匹配商品。库存取本期期初收货前。in_transit 按未到订单 remaining_quantity 求和，inventory_position = on_hand + in_transit − backorders，可负。两项派生结果由 with_position 计算，传入冲突值报错。企业模板不要求输入派生列。

## PipelineOrders

order_id 非空字符串且唯一，sku_id 必须在主表中。order_period、arrival_period 为正整数，满足 order_period < as_of_period ≤ arrival_period。订单日期采用实际计划，企业已下订单可反映延期，新建模拟订单遵循 L。order_quantity > 0 符合 MOQ 与倍数，0 < remaining_quantity ≤ order_quantity，部分收货后余额可非整包。quantity_unit 与商品一致。允许多个订单同商品、不同到货期。无在途时用带表头空表，不构造零数量订单。不可分商品的库存和两种订单数量都为整数。

## 跨表检查与异常

Snapshot.checked 先核主表、资源及时间约束，再核库存键与主表相等、在途键为子集，最后重算库存位置。validate_links 核销售与业务快照门店、商品集、单位。require_opening 检查现货加当期到货体积，超限报告具体总额与差额。ContractError 继承 ValueError，错误包含对应字段或违规条件，例如“重复主键”“库存数量单位不符”“在途日期须满足下单期 < 初态期 <= 到货期”。源文件不存在或无法解析保留底层文件错误。配置缺关键键时显式抛 KeyError。经济性风险另见 parameter_validation.csv。

## 估计时间元数据

所有 History 查询带 as_of_period、latest_source_period、window_start、window_end、observation_count、estimation_method。统计窗口左闭右闭 [t−w,t−1]，不足 w 个观测标 insufficient_history 并留空滚动统计。历史均值仅对全部已知记录求均值。决策表的历史/价格同名列分别增加 history_、price_ 前缀。价格窗口为历史可搜索区间，最新来源为最后非空价格期，完全缺价时最新期和间隔为空。参数冻结后资源不随滚动统计自动重算。

配置比例和倍数含义见 economic_assumptions.md。selection 中 min_history、min_nonzero、max_price_age 用周，min_price、min_active 用比例，count 用商品个数，seed 为整数。配置路径相对项目根目录，数值保留未展示舍入的精度。
