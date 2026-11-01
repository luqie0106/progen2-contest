# 本地准备检查

- 日期：2026-11-01（Asia/Shanghai）。
- Python：3.13.7；Torch：2.11.0+cpu；HIP：None。
- `python residual_add_experiment/check_offline.py`：6项CPU工具测试通过。
- `python -m py_compile`：common/kernel/run/review/check_offline通过。
- capture/replay/review CLI帮助可用。
- CPU-only环境执行capture：返回非零，result.json记录failed，未产生capture.pt，符合预期。
- Triton未安装，本地没有编译或运行候选Kernel，没有加载真实模型或采集DCU成绩。

最初CPU测试因系统临时目录权限失败；经批准在沙箱外重跑通过。这是文件权限处理，不是GPU验收。运行时未自动安装依赖。

下一步由用户执行README服务器流程并回传完整原包。当前结论NEED MORE EVIDENCE，未修改集成入口。
