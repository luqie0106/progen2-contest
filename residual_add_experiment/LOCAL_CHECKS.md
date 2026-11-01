# 本地准备检查

- 日期：2026-11-01（Asia/Shanghai）。
- Python：3.13.7；Torch：2.11.0+cpu；HIP：None。
- `python residual_add_experiment/check_offline.py`：19项CPU工具测试通过。
- `python -m py_compile`：common/kernel/run/review/check_offline通过。
- capture/replay/review CLI帮助可用。
- CPU-only环境执行capture：返回非零，result.json记录failed，未产生capture.pt，符合预期。
- Triton未安装，本地没有编译或运行候选Kernel，没有加载真实模型或采集DCU成绩。

最初CPU测试因系统临时目录权限失败；经批准在沙箱外重跑通过。这是文件权限处理，不是GPU验收。运行时未自动安装依赖。

下一步由用户执行README服务器流程并回传完整原包。当前结论NEED MORE EVIDENCE，未修改集成入口。


## 首次服务器反馈后的修复

用户回传 session.npzZDn 日志：live_reconstruction.bitwise_equal=true，1536元素零差异；replay在保存compiled.metadata时因vars不支持该容器类型而失败。此结果不能视为候选数值通过或性能成绩。读取器已补充namedtuple `_asdict()`、Mapping、dataclass和普通属性对象支持，CPU回归覆盖四种容器及不支持类型的明确拒绝，并以namedtuple贯穿产物保存流程。未改变Kernel、数值门或计时逻辑。

runner源码变化会触发原有严格source_sha256检查，因此更新后应使用新目录重新capture和replay，保留旧失败目录；不修改旧manifest或绕过身份校验。


## 嵌套target元数据修复

用户回传 session.9Vr3mF 的replay日志：外层metadata已能读取，但内部GPUTarget对象在json.dumps时失败，仍未进入计时。元数据转换现递归处理dataclass、namedtuple、mapping、list/tuple及属性对象，保留bool/int等原始类型，拒绝不支持对象，不用default=str掩盖结构。新增嵌套GPUTarget贯穿metadata.json的CPU回归，8项测试通过。

同时先记录局部数值结果，再记录编译产物；编译汇编先于metadata写入。故后续记录器失败仍可保留已完成的数值与汇编证据。数值和编译门仍均须通过才计时，Kernel未改动。仍需新目录采集，不能修改旧源码身份清单。


## 原始gfx936编译证据回归

已读取并归档session.URElbB原包；39项源码哈希与记录提交一致，6项编译产物哈希通过。实际<1 x float>依赖Add通过修正后的检查器，reassoc反例仍被拒绝。9项CPU测试通过。新增非有限值位模式诊断入口，未在本地运行任何GPU。原包edge_0仍不通过，未启动计时。


## diagnostic.9THfbp原包离线核验

40项源码哈希与运行提交一致，6项产物哈希通过；原始编译门全部通过。118个差异全为NaN对；已保存16个差异输出仅符号位不同。当前不计时，未改Kernel或豁免NaN样例。本次仅做原包哈希、统计及报告检查，无新增设备实验。


## 原生传播矩阵准备检查

新增nan-propagation入口，当前Kernel未变。11项CPU测试通过；新增测试核对4096组合唯一性、整数bitcast输入（含signaling NaN）、末批补零排除和原生中间t的记录与输入不变。CLI帮助和Python语法检查通过。没有在本地运行新GPU诊断，尚无矩阵硬件结果。服务器命令改用子shell，并在工具失败时也打包原始目录。


## 4096组回传矩阵离线审查

41项源码/6项编译产物哈希、完整case顺序、矩阵与Trace哈希、3次重复性均通过。重算得到1552个NaN对差异（512符号、1040payload），经验传播规则无例外。离线分析脚本确定性复算与语法检查通过；本次未更改运行时或Kernel，无新增DCU运行。


## nan-right准备

新增隔离候选，原Kernel及replay默认均保留。13项CPU检查通过；执行新Kernel实际AST，用整数位模拟tl.cast/where，4096组结果与归档目标原生y一致。新的select/bitcast编译依赖门对正例通过、丢失第一Add依赖的反例拒绝。CLI/语法检查通过。目标Kernel尚未在本机编译/运行，不能冒充目标数值验收或性能成绩。


## nan-right.ANvHcx目标原包复核

42项源码、6项原编译产物、矩阵和Trace哈希核验通过；4096组矩阵及3组edge零位差异。原依赖门未识别单元素向量lane0转换；修复后对实际IR通过，并拒绝多元素/错误lane反例。14项CPU检查通过。只改离线依赖识别，未改Kernel或重跑GPU。


## extended准备检查

新增60组shape/输入族/offset扩展验证和CPU原包复核器。16项CPU工具检查通过；新增输入族确定性、finite/NaN分类、signaling NaN位保留、连续view真实storage_offset及前后canary检查，另验证failed原包不能被复核为通过。CLI和Python语法检查通过。Kernel未变，未在本机运行新的目标实验，未启用模型或计时。


## extended.vI9djg离线复核

44项源码、600文件、60组覆盖及完整输入/输出位模式、重复性、存储保护与编译门全部通过。修复跨Torch版本seed重建假设：显式记录不一致并使用完整已哈希原始位模式核验；同版本或固定极值不一致仍拒绝。19项CPU工具测试通过。没有修改Kernel、没有运行新GPU实验，真实输入与性能验收仍待下一阶段。


## nan-right真实回放/微计时准备

显式variant与扩展证据门已准备。19项CPU测试通过；实际60组原包完整复核及当前Kernel源码关联通过（环境关联正例使用记录的服务器环境，非本机伪装GPU）。新增检查拒绝Kernel变更、运行环境变更、60组不完整、variant混用或证据缺失。CLI/语法检查通过。保存真实output_bits.pt以供独立核验；本机未加载模型或运行新GPU/性能实验。


## real-input.VH7Vr1最终离线审查

两阶段各45项源码身份、扩展证据关联、真实Tensor位模式、编译/Trace与计时样本均独立复核通过。确认A/B实际Kernel为2/1、正分配为12288/6144字节；但五区块host/event均更慢，当前候选NO-GO停止。新增audit_real_archive.py在实际原包上完整运行通过，语法检查通过。未修改Kernel或进行新GPU运行。
