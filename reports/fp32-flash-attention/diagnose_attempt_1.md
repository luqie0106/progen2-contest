# DIAGNOSE 启动报错修复：独立回放不依赖当前模型目录

日期：2026-11-01。设备诊断仍未完成，原数值结论仍为NUMERICAL_FAILURE；本次回传是preflight基础设施失败，不是新的Kernel编译或数值失败。

## Confirmed

- 回传目录：`data/fp32-flash-attention/20261101T032808Z-diagnose-e_arbb0b/`。
- 归档SHA256：`d114b38672254bb6aaceabb6624ca440d91e6064563830a69b5b1e40e36e412d`；17个归档文件与展开文件相同，artifact manifest及handoff中源码hash一致。执行源码来自诊断提交`b91ca1185c32219cfdab04c33b764929663d3fea`。
- R/preflight.json记录服务器当前分支为`codex/low-precision-review`，HEAD为`a5d5bca44ab52f949e3e257a0d04d75935a88fc0`，区别于历史集成HEAD；完整未跟踪状态保留在原记录中，没有清理或切换服务器分支。
- 可见进程/设备占用检查已通过：没有竞争compute进程，HCU为0.0%，设备句柄扫描没有blocker/error。这个快照不代表整个运行期或隐藏命名空间的排他预约。
- 随后冻结布局探针的末尾整仓源码校验尝试读取`qkv_fp32_optimized/core.py`而报FileNotFoundError。status为INCOMPLETE/PAUSE、step=preflight、controls_completed=0，尚未导入Torch或开始DCU计算。没有environment.json或任何新的.pt/编译产物。

## 修复范围

旧布局探针要运行集成Attention，确实需要模型源码；新诊断直接从冻结bundle导入独立原型并恢复保存输入，不导入当前checkout的集成QKV/模型模块。复用整个旧preflight造成了无关的文件依赖。

新增`experiments/fp32_flash_attention/diagnose/resource_preflight.py`，函数体直接复用旧函数在源码hash循环之前的资源检查部分，并以AST一致性测试确认资源谓词不变。旧`probe_layout.py`及其固定SHA256不修改。服务器Git身份/原状态依然记录并在本次会话内检查不变。

原始归档/tensor SHA256、4份冻结原型/协议/运行器/检查脚本、已安装Torch/Triton相关源码hash，以及两次原型/Math SDPA完整输出逐bit重放，都继续是必需门槛。新增scope记录明确哪些源码实际参与执行，并保存已安装库的期望/实际hash。没有把资源、数值或忠实性标准放宽；也不将当前分支误记成历史集成身份。

未修改capture/tree Kernel、原始FP32 Kernel、IR忠实性检查、控制链数/shape/重复数、900秒资源预算、阈值、参考或环境依赖。只是修复一个尚未触达设备阶段的启动条件，不增加数值候选或设备搜索。

## 本地检查与后续状态

CPU回归覆盖：当前checkout没有任何集成模型文件时，空闲资源检查可通过；竞争进程、非零利用率或句柄读取错误时仍拒绝；资源函数AST与旧资源前缀相同；worker仍在资源失败时先于Torch导入停止。原有AST、host参数、IR、timeout/仅自身进程组停止和部分归档检查继续保留。

## Inferred / Unknown

修正后应可进入冻结独立回放，而不要求服务器切回集成分支。已安装库身份、历史输出的逐bit重放、新Kernel编译和插桩忠实性仍须本次上机验证；不能由本地检查视为已通过。如果实际环境/重放/忠实性失败，仍按原方案保存并PAUSE，不继续搜索。

旧报错包保持原样。后续使用新版本的自包含命令创建新目录；不恢复/覆盖服务器模型文件、不修改服务器分支、不跑185组、Benchmark或Profiler，不自动修Kernel、push或merge。
