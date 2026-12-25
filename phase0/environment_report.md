# Phase 0 环境与原始项目边界

2026-12-23，本地 Windows，项目根目录为「多周期库存补货与安全缓冲优化」。基线见 original_manifest.csv（相对路径、字节、SHA-256）及 project_inventory.csv（按角色和来源补充）。递归记录 233 个文件，1,082,875,118 字节。排除 .git、虚拟环境、缓存、phase0。特意保留 MABIM 的 env 源码目录和第三方自带历史实验文件。未读取输出任何密钥。

## 来源和版本控制

- 初次 Git 检查遇到目录所有者不同。后续仅对单条只读命令指定当前路径 safe.directory 和 --no-optional-locks，未写 Git 配置。main 跟踪 origin/main，本地唯一可见提交 9be586e，作者 machinetx，Publish robust inventory optimization study。起始状态仅 ?? external_data/，无已跟踪文件变更。未 fetch，不能判断远端实时状态。保留原署名，未推断其他团队成员分工。
- Git 记录 23 个文件（以 git ls-files 实际列表为准）。根目录 .gitignore 排除了 M5、派生输入、三张详细结果表等。README 第24行说明再分发不确定。当前本地比仓库快照丰富，审计副本也应留在本地。
- 四个课程脚本分别为 数据.py、models.py、experiments.py、plots.py。另有 README.md、requirements.txt、.gitignore、两份中间输入、5 份 M5 文件。results 有 12 CSV、summary.json、6 PNG。未发现课程 Notebook、独立课程论文、PDF/Word、演示稿、独立 LP/MPS、环境锁文件、压缩包或课程 IDE 解释器配置。README 仅作为随附说明。第三方目录内配置、W&B 记录和依赖文件仅属参考包。
- external_data 下 M5 3 份、FreshRetailNet 2 份、MABIM 195 份。第三方代码 87 个 Python 文件，未执行。入口和下载出处见 README 第18行与 external_resource_review.md。

## 解释器、包和许可证

默认登录 PowerShell 的 python 是 D:\anaconda\python.exe，Python 3.13.9。全部数据统计、原始脚本、求解、复核均显式优先这一环境。baseline_results/packages.csv 为该解释器的已安装发行包版本，frozen/packages.csv 为第二次快照。无登录配置的壳会选 D:\python\python.exe 3.14.4，最初建清单使用该解释器，installed_packages.csv 仅代表此备用环境，缺 pyarrow，直接读 Parquet 会失败。历史作者的确切解释器、包版本、处理器与许可证未在课程文件锁定。

|组件|复现环境版本|用途|
|---|---|---|
|gurobipy|13.0.3|models.py 第9–10、65–158行直接建模和求解 MILP、固定开关 LP|
|numpy / pandas|2.4.6 / 2.3.3|预处理和审计|
|matplotlib|3.10.6|plots.py 使用 Agg|
|pyarrow|21.0.0|审计 Parquet，原 requirements 未列|
|scipy|1.16.3|已安装，课程未调用 scipy.optimize.milp|

四项课程依赖已满足，requirements.txt 未固定版本。未发现 PuLP、Pyomo、独立 highspy、OR-Tools 发行包或课程调用，未使用这些接口。未安装或改动任何包。Gurobi 默认环境返回学术许可标记，能实际求解 2,001 个变量的独立线性探针（状态 2，目标 2001），也完成两批全部原模型。无本规模的许可阻塞，未核实到期日或未来规模授权上限。不要从探针推断无上限。当前确定性模型 1,152 变量、912 约束，正 Γ 有 2,016 变量、1,488 约束，均含 288 个二元变量（每行仅一个正偏差组，预求解前）。异质半径时对偶变量及约束最坏随 SKU 数乘时域平方增长。紧时限已实际影响解。

## 操作边界

未执行原目录的写结果入口。tests/reproduce.py 在两套全新 isolated 目录内运行复制的原脚本，仅在内存包装 solve 返回值记录额外计划。启用 -B，Matplotlib 缓存在审计目录。未运行 MABIM、未安装 RL、未改原配置或调参。外部资料仅用于核对来源与字段含义，数值均由本机文件计算。建议复核时明确选用上面的 Anaconda 解释器。
