# custom-GELU 正式四负载验收：y2IZff

## 验收结果

原始Baseline与custom-GELU通过官方run_recorded_test.sh → run_public_test.sh → public_test.py运行，四进程按A1→B1→B2→A2，每负载预热1次/计时1次，不启用Profiler。16项正式计时均生成一致率100%，8个候选配对全部耗时下降。支持保留FP32激活融合；两次对照不证明任意环境下的固定收益或统计显著性。

提交：`084dc76a8fe218493c317784cdb81162d9cb38e3`。归档SHA-256：`f576588671cd2f107c9789502628f1103f441e7bbe3cc100e6ebeed428aa6ab7`。

A1/A2入口为未修改baseline/solution.py；B1/B2为mlp_fusion，配置文件记录custom-gelu/float32。与本地origin/main比较baseline/solution.py、public_test.py、run_public_test.sh无差异。此比较针对已缓存远端引用，未联网更新。

四组退出码均0；JSON purpose=contest_test_record、设备BW、Torch2.4.1/HIP6.1.25065，日志环境检查均通过。Python3.10.16、厂商Torch2.4.1+das.opt2.dtk2504、Transformers4.46.3、Tokenizers0.20.3、Accelerate1.5.2、NumPy1.24.3。公共权重字节数3060333315，环境检查跳过权重SHA-256；不宣称本轮重验权重完整哈希。

核验目标路径、完整4负载及其batch/prefix/new_tokens、全部same/total/exact_match、JSON计时与日志四位小数一致、原始metadata提交/分支/退出码。外层配置记录FP32；官方结果不输出运行时参数dtype，因此FP32参数元数据的证据仍引用此前完整精度诊断，不伪称此JSON独立记录了dtype。

## 全部正式计时（秒）

|负载B/L/G|A1 Baseline|B1 custom|B2 custom|A2 Baseline|
|---|---:|---:|---:|---:|
|b1_l32_g256|8.823559|8.745089|8.723297|8.841943|
|b8_l32_g256|8.864833|8.628994|8.705926|8.795838|
|b4_l32_g512|17.900009|17.691566|17.573208|17.698814|
|b4_l512_g64|2.365513|2.290506|2.310619|2.338173|

## 同轮配对

耗时下降=1-custom/baseline；加速比=baseline/custom。每对都是完整四负载进程，不挑选负载最优值，不以平均值代替原始正式记录。

|负载|B1/A1耗时下降|B2/A2耗时下降|A1/B1加速比|A2/B2加速比|
|---|---:|---:|---:|---:|
|load1_b1_l32_g256|0.889%|1.342%|1.00897×|1.01360×|
|load2_b8_l32_g256|2.660%|1.022%|1.02733×|1.01033×|
|load3_b4_l32_g512|1.164%|0.710%|1.01178×|1.00715×|
|load4_b4_l512_g64|3.171%|1.178%|1.03275×|1.01192×|

## 稳定性与证据边界

本轮Baseline A2相对A1：B1+0.208%、B8-0.778%、长生成-1.124%、长输入-1.156%。虽然候选两次配对均正向，幅度仍受进程状态影响；不能将最大3.171%写成稳定全面收益，也不能把A1/A2当完全等价的固定基准。

结合此前两轮3 warmup/5 repeat开发Benchmark，方向重复得到支持；正式与开发结果分别报告，不合并为独立样本，也不将Profile墙钟当正式性能。既有B8异常仍保留：主机提交延迟放大，后续采集扰动对照未复现，不编造唯一根因。

目前不再重复同类Profiler，不创建或准备RoPE/SDPA组合分支。仅完成本次正式记录和证据归档，候选是否进入后续阶段由用户决定。

## 本地归档与复现

original/包含原压缩包的四组原始JSON、run.log、driver.log、metadata及processes快照，文件未改写。analysis.json记录精确数值和核心文件hash。

```bash
python analyze.py /本地归档/mlp-formal-custom-gelu.y2IZff.tar.gz --output /本轮派生目录
```

本次归档包含原始正式记录、离线复算脚本、报告和派生数据；不改实验实现，不创建组合分支。归档提交不代表已推送。
