# 本地准备检查

- 日期：2026-11-01（Asia/Shanghai）。
- Python：3.13.7；Torch：2.11.0+cpu；HIP：None。
- `python residual_add_experiment/check_offline.py`：7项CPU工具测试通过。
- `python -m py_compile`：common/kernel/run/review/check_offline通过。
- capture/replay/review CLI帮助可用。
- CPU-only环境执行capture：返回非零，result.json记录failed，未产生capture.pt，符合预期。
- Triton未安装，本地没有编译或运行候选Kernel，没有加载真实模型或采集DCU成绩。

最初CPU测试因系统临时目录权限失败；经批准在沙箱外重跑通过。这是文件权限处理，不是GPU验收。运行时未自动安装依赖。

下一步由用户执行README服务器流程并回传完整原包。当前结论NEED MORE EVIDENCE，未修改集成入口。


## 首次服务器反馈后的修复

用户回传 session.npzZDn 日志：live_reconstruction.bitwise_equal=true，1536元素零差异；replay在保存compiled.metadata时因vars不支持该容器类型而失败。此结果不能视为候选数值通过或性能成绩。读取器已补充namedtuple `_asdict()`、Mapping、dataclass和普通属性对象支持，CPU回归覆盖四种容器及不支持类型的明确拒绝，并以namedtuple贯穿产物保存流程。未改变Kernel、数值门或计时逻辑。

runner源码变化会触发原有严格source_sha256检查，因此更新后应使用新目录重新capture和replay，保留旧失败目录；不修改旧manifest或绕过身份校验。
