# 正式数值门 v2：原生 FP32 Decode GEMV

本轮只补审计，不修改两个冻结 Kernel、FP32数学、M=1/4/8、每样本最多3次和首次失败停止规则。详情见 [静态审核](../docs/attention-output-projection/FORMAL_GATE_AUDIT.md)。尚未运行此次正式DCU数值门。

frozen_protocol.json 冻结12个capture文件、负载/层/M及SHA256，M1三样本、M4六样本、M8三样本。每个(M,variant)独立判定；参考不稳定与候选失败单独记录，未完成不产生survivor。全部通过也只进入待审核状态。

run.sh 使用POSIX supervisor：300秒超时，TERM后最多10秒再KILL整个worker进程组（含编译后代），保存退出码、状态、日志、部分输出并打包。编译90秒、数值120秒软预算。不重试。宿主失效或磁盘写入失败无法保证归档，不能当成功。

--timing 已锁定，必须另行审核数值包并批准后才允许启用性能代码。

服务器使用已有工作区：

```bash
set -euo pipefail
cd /root/attention-output-projection
git status
git branch --show-current
test "$(git branch --show-current)" = feat/attention-output-projection
test -z "$(git status --porcelain)"
git pull --ff-only origin feat/attention-output-projection
git rev-parse HEAD
ls -lh attention_output_projection/{run.py,run.sh,supervise.py,protocol.py,frozen_protocol.json,decode_gemv.hip}
python attention_output_projection/check_protocol.py
CAPTURE=/root/attention-out-proj-results/capture.IUOXOjWi/20261101T092001.973644Z
test -f "$CAPTURE/manifest.json"
test -f "$CAPTURE/timing/sample_inventory.json"
# 前置检查通过后只执行一次，不自动重试。
bash attention_output_projection/run.sh "$CAPTURE"
```

提交推送后方可服务器拉取。回传打印的确切decode-gemv-formal时间戳.tar.gz，失败也回传；本机没有DCU远程执行连接。

离线完整包审核：

```bash
python attention_output_projection/audit_result.py /实际路径/本轮包.tar.gz --output /tmp/formal-audit.json
```

超时或不完整包需读process.json、report.json和日志分类诊断，不得晋级。
