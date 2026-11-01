# 原始证据（模型级验收）

`result-ctl4.json` 与 `result-grp4.json` 都是服务器原始产物，未做任何改动，仅从下载目录复制并重命名。

## 来源

| 文件 | 服务器原始路径 | git 提交 | 配置 |
|---|---|---|---|
| `result-ctl4.json` | `/tmp/qkv-ctl4/20261031T072519Z-feat-qkv-grouped-v4d8lwrd/result.json` | `22bd38af1e0b72cd8ccaf8eb2fb40b53ee9c420b` | `PROGEN_QKV_GROUPED=0` |
| `result-grp4.json` | `/tmp/qkv-grp4/20261031T072926Z-feat-qkv-grouped-lpkb_veb/result.json` | `22bd38af1e0b72cd8ccaf8eb2fb40b53ee9c420b` | `PROGEN_QKV_GROUPED=1` |

共同参数：分支 `feat/qkv-grouped`，`--submission qkv_grouped --warmup 2 --repeat 3`，
设备 `BW`，torch `2.4.1`，hip `6.1.25065`。

> `PROGEN_QKV_GROUPED=0/1` 的开关身份：`result.json` 本身不记录该环境变量，启动命令与
> `QKV grouped experiment` metadata 的现场证据见 `run-config-transcript.txt`（终端转抄）。
> 完整 stdout 未重定向到文件，**完整运行日志未记录**。

## 分析

| 负载 | 对照 avg (s) | 方案 B avg (s) | 变化 | 方案 B 一致率 |
|---|---|---|---|---|
| load1_b1_l32_g256 | 9.6430 | 8.9205 | −7.5% | 100% |
| load2_b8_l32_g256 | 9.5544 | 8.9551 | −6.3% | 100% |
| load3_b4_l32_g512 | 19.2859 | 18.0002 | −6.7% | 100% |
| load4_b4_l512_g64 | 2.5381 | 2.3690 | −6.7% | 100% |

四负载 Token 一致率全部 100%（对照与方案 B 的 `same/total` 均满），端到端快 6.3%~7.5%。
