# 最小独立审计验收

共 46 项。PASS 34，FAIL 8，BLOCKED 2，NOT APPLICABLE 2。

基于当前已生成的两套结果。FAIL 记录实际数据、执行或精确复现未满足的条件，未把近优性当作数值相等。BLOCKED 表示原材料不足。测试不改动原项目。

|检查|结果|证据|
|---|---|---|
|数据表可读性|PASS|全读统计见 data_inventory，含 38 张 MABIM CSV|
|主键|PASS|按清单 key 列验证，含两套销量、周价、日期和店品日|
|M5 时间范围|PASS|原始天列与日期连续性另见 tests/data.py|
|正销量周价格覆盖|PASS|无价格仍须单列|
|Fresh 日时关系|PASS|每个文件5万组合，小时和及缺货计数全量验证|
|24 个完整周|FAIL|最后一周仅2天|
|MABIM 配置路径|FAIL|348/350，详见 mabim_paths.csv|
|代码副本及冻结输入一致|PASS|对比 SHA-256|
|原始筛选与周表重建|PASS|12 SKU，288 行，原始销量独立周聚合见 data.py|
|完整 JSON 逐值重建|FAIL|不同字段 ['capacity_limit']|
|参数单位与证据|PASS|只验证登记量纲，不认证商业真实性|
|逐 SKU 参数复算|PASS|前16周均值与半径、24期均价、费率、MOQ、交期、体积及预算|
|期初容量按硬上限解释|FAIL|2535.70 对 2155.35，代码未约束期初|
|frozen 输出完整|PASS|10主扫描+6增量求解，48个不重复情景|
|frozen 解与界|PASS|时限解 7/16，均有 incumbent|
|frozen 库存平衡与延迟到货|PASS|含10份存档计划，最大误差 1.36e-12|
|frozen 预算仓容|PASS|含10份存档计划，最大误差 4.55e-13|
|frozen MOQ 和上界|PASS|含10份存档计划，最大误差 0|
|frozen 非负与二元整数性|PASS|含10份存档计划，最大误差 0|
|frozen 累计风险|PASS|含10份存档计划，最大误差 3.64e-12|
|frozen 成本四项及对偶|PASS|含10份存档计划，最大误差 2.33e-09|
|frozen 回放和成本分解|PASS|30存档+48复现情景，最大误差 1.16e-10|
|frozen 回放全期不超仓|FAIL|actual 下 13/16 个方案超仓|
|frozen 24 与 288 饱和|PASS|比较固定开关 LP 目标|
|frozen 全部历史目标与回放成本一致|FAIL|目标相同 9/16，成本相同 27/48。此项为精确重现诊断|
|frozen 同输入上下界区间相交|PASS|16组。不能推断相同最优解|
|frozen 原输入关键基线|PASS|Γ 0、0.5、1 目标、成本和即时满足率|
|frozen 额外预算情景复现|PASS|6额外预算组合×3场景|
|frozen 997 与 216 口径|PASS|即时未满足量降幅与回放成本增幅|
|rebuilt 输出完整|PASS|10主扫描+6增量求解，48个不重复情景|
|rebuilt 解与界|PASS|时限解 9/16，均有 incumbent|
|rebuilt 库存平衡与延迟到货|PASS|含10份存档计划，最大误差 1.36e-12|
|rebuilt 预算仓容|PASS|含10份存档计划，最大误差 1.36e-12|
|rebuilt MOQ 和上界|PASS|含10份存档计划，最大误差 0|
|rebuilt 非负与二元整数性|PASS|含10份存档计划，最大误差 0|
|rebuilt 累计风险|PASS|含10份存档计划，最大误差 1.82e-12|
|rebuilt 成本四项及对偶|PASS|含10份存档计划，最大误差 2.56e-09|
|rebuilt 回放和成本分解|PASS|30存档+48复现情景，最大误差 1.16e-10|
|rebuilt 回放全期不超仓|FAIL|actual 下 13/16 个方案超仓|
|rebuilt 24 与 288 饱和|PASS|比较固定开关 LP 目标|
|rebuilt 全部历史目标与回放成本一致|FAIL|目标相同 0/16，成本相同 0/48。此项为精确重现诊断|
|存档非基准预算的逐 SKU 计划核验|BLOCKED|原结果无6份额外订单明细，仅能比较汇总、资源表与本次捕获计划|
|独立课程报告及 Notebook 交叉验证|BLOCKED|目录中没有这两类文件|
|订单量整数约束|NOT APPLICABLE|原模型 q 连续，测试二元 y|
|失销及滚动策略执行|NOT APPLICABLE|未在原项目实现|
|原始 SHA-256 及路径集合|PASS|开始 233，结束 233，差异 0|
