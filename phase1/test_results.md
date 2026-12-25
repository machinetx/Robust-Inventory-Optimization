# Phase 1 测试报告

实际执行 20 项。PASS 20，FAIL 0，BLOCKED 0，NOT APPLICABLE 0。

执行 python -B -m tests.run。测试按行为分组，一项内多个输入断言不重复计数。Fresh 全量扫描由 src.fresh 执行，本套件另测批次和隔离。测试期扰动使用合成数据。历史遗留警告与预期拒绝的压力初态见参数与情景表，不计为新程序缺陷。

|测试|检查范围|结果|
|---|---|---|
|test_bad_calendar|B 注入重复日、断档、错周码后拒绝处理|PASS|
|test_clock_guards|C 禁止提前使用冻结商品集、在决策时读取当期、重新冻结资源或进入测试|PASS|
|test_contract_links_and_units|A 商品资源单位、主外键与缺失成本拒绝|PASS|
|test_contract_shape_and_types|A 销售主键、必要字段、类型、未知标志与 M5 整数量纲|PASS|
|test_custom|D 企业样例按文件直接覆盖，不接受缺失关键参数|PASS|
|test_economics|D 进价、年周换算、延期和失销、MOQ、参考采购额、冻结预算和仓容|PASS|
|test_fresh|F Fresh 全量审计、保留小时与协变量、封闭日期过滤、连续单位隔离|PASS|
|test_future_shocks|C 当前期、未来验证期、合成测试期销量及价格扰动不改变选品、统计或冻结资源|PASS|
|test_generation_options|D 固定金额、固定件数、包装、单品交期和额外流失系数|PASS|
|test_illegal_opening|E 非法库存、矛盾派生值、余量、订单号、到货期、超容必须拒绝|PASS|
|test_integrity|G 原始 233 文件及 Phase 0 快照逐项 SHA-256 校验|PASS|
|test_legacy|G 复算 Legacy 全商品参数、偏差、库存、预算、容量与回归隔离|PASS|
|test_opening|E 暖启动和冷启动，期初管道、库存位置和收货容量|PASS|
|test_prices|C 价格只向前延用，年龄、过期、缺价和跨商品隔离|PASS|
|test_scenarios|D 42 条单因素配置，双预算语义，明确区分紧预算与开场不可行|PASS|
|test_selection_options|C 筛选门槛、稳定同分排序、种子、白名单和扩容|PASS|
|test_split_calendar|B 独立逐日核对周码、无重叠、199/26/52 及残周隔离|PASS|
|test_statistics|C 全历史与四种窗口，样本标准差、均绝差、分位数、零均值和不足历史|PASS|
|test_trace_and_determinism|D 参数来源登记与相同配置逐值重复性|PASS|
|test_train_reconstruction|B 从原始训练日列独立还原全店周销量和价格键|PASS|
