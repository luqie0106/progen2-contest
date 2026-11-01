# 证据索引

路径除特别说明外相对比赛仓库根目录。源码引用均固定提交，不以远端main未来内容替代本轮审查。关键派生核对、原文件哈希及原Trace成员路径见 [offline_audit.json](offline_audit.json)。未保存到Git的 `data/` 原产物必须另行保留；本报告没有把外部仓库或大Trace复制进比赛仓库。

## A：Anthropic 固定源码

根目录 `/Users/hualaiwu/Documents/uplifting-biomolecular-modeling`；远端 `https://github.com/anthropics/uplifting-biomolecular-modeling.git`；审查提交 **`f4f62fa6592ae4938d49b1757bea0cfeff9f468e`**。下面链接为该SHA的永久链接。

| ID | 文件、类/函数、行号 | 支持内容 |
|---|---|---|
| A1 | [progen2/opt/progen2_opt/api.py L17–34](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/progen2_opt/api.py#L17-L34)，load；[generate.py L64–95、109–115](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/progen2_opt/generate.py#L64-L115) | API route sample、load及Handle.unit调用 |
| A2 | [progen2/opt/serving/pipeline_v0_4/progen2_decode.py L236–278](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/serving/pipeline_v0_4/progen2_decode.py#L236-L278)，load；同文件L175–210 Handle.unit、L286–314 _install_sampler | 模型加载/组件安装、sanity后seed、临时generate shadow、host SHA及恢复 |
| A3 | [progen2/opt/serving/pipeline_v0_4/sampler_exact.py L25–96](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/serving/pipeline_v0_4/sampler_exact.py#L25-L96)，_skip_topk、generate_exact、install | 实际采样循环、缓冲、RNG、EOS同步、有限调用域与替代install入口 |
| A4 | [progen2/stock/src/progen2/sample.py L38–45、69–87](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/stock/src/progen2/sample.py#L38-L87)，set_seed、sample、truncate | stock调用参数、按行CPU解码和截断；不是比赛20候选贪心 |
| A5 | [progen2/opt/serving/pipeline_v0_4/components/plm_transfer_t1_v0/kit_t1.py L18–24、57–119](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/serving/pipeline_v0_4/components/plm_transfer_t1_v0/kit_t1.py#L57-L119)，_State、_static_kv、attn_forward_static | (layer,B)槽、zeros、两次copy、prefill原输入、decode前缀、边界assert |
| A6 | [同kit_t1.py L122–208](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/serving/pipeline_v0_4/components/plm_transfer_t1_v0/kit_t1.py#L122-L208)，install、KEY_SLOT_DTYPE、kv_bytes_per_sample、allocate、release | dtype策略、内存公式、通过两次forward触发分配、同步及淘汰 |
| A7 | [同progen2_decode.py L38–131](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/serving/pipeline_v0_4/progen2_decode.py#L38-L131)，bucket、kit_fits、Handle.resize/ensure_slots | 桶、显存余量、释放旧槽/重装、具名失败 |
| A8 | [progen2/stock/src/progen2/models/progen/modeling_progen.py L98–145](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/stock/src/progen2/models/progen/modeling_progen.py#L98-L145)，_merge_heads、_attn | contiguous、FP32 QK、scale/mask/softmax、V dtype转换及AV；slot未替换这些 |
| A9 | [progen2/opt/progen2_opt/tests/test_decode_memory.py L133–157](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/opt/progen2_opt/tests/test_decode_memory.py#L133-L157) | tiny CPU槽/shape/dtype、torch.equal断言的测试代码；本轮未执行 |
| A10 | [progen2/README.md](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/README.md)、[CHANGES.md](https://github.com/anthropics/uplifting-biomolecular-modeling/blob/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/progen2/CHANGES.md)、opt/serving/pipeline_v0_4/components.json | 栈/NVIDIA适用声明、exact说明、组件t3s绑定；README不是单独正确性证据 |

stock版本在项目文档中固定为salesforce/progen `c27a419c`；本轮真正读取的是Anthropic树中携带的stock。没有安装其Torch2.8.0+cu128环境，没有加载预编译so，没有运行外部测试或NVIDIA/HIP Benchmark。

## C：比赛当前实现（8a0d526）

| ID | 文件/行号、函数 | 支持内容 |
|---|---|---|
| C1 | `baseline/solution.py:90–152`，Solution.generate；其中123–137模型/选择循环 | 直接forward、20候选贪心、G步、结束一次cat/cpu；无HF generate |
| C2 | `qkv_fp32_optimized/solution.py:1–24`、`attention_rope_layout/solution.py:1–13`、`rope_fp32_fused_mlp/solution.py:1–47`、`rope_fp32_fused/solution.py`、`rope_expanded/solution.py`、`rope_sdpa/solution.py:1–60`、`rope_cache/solution.py:1–40` | 完整继承/安装链，Math上下文、baseline循环继承；FP32/compile/KV配置 |
| C3 | `progen2/models/progen/modeling_progen.py:372–535` ProGenModel.forward，特别407–418、445–504；`578–604` prepare_inputs_for_generation；`609–674` LM forward | 模型position构造与未消费、RoPE/past路径；HF准备函数存在但比赛不调用 |
| C4 | `attention_rope_layout/core.py:57–91` transform/install_full_head；`qkv_fp32_optimized/core.py:8–51` grouped_split/install_grouped_full_head；`rope_cache/core.py:44`起install | AST改写仅QKV与rotary组装，不移除原动态KV；安装身份 |
| C5 | `attention_core/core.py:8–72` install_sdpa/core/forward；`progen2/models/progen/modeling_progen.py:150–223` ProGenAttention.forward | native不强制contiguous、Math SDPA选择、prefill causal及单token decode mask=None；原KV cat |
| C6 | `tools/benchmark_inference.py:84–140`；`public_test.py:67–80、173–197` | 动态加载、计时、reset/同步边界、逐字符公开参考一致率 |
| C7 | `docs/INTERFACE.md` 第1–5节；`baseline/solution.py:36–60` | 允许内部优化，接口/20候选并列顺序/禁止随机及EOS；实际模型从tokenizer旁models包加载 |

局部源码的`models.progen`来自资产目录导入；本轮没有加载模型核验实际module.__file__。N1有实际安装metadata与源码哈希、Trace算子支持，但下一轮新实验仍应保存实际加载模型类文件路径/哈希，排除资产或sys.path漂移；不可把本地源树位置自动视为未来服务器必然加载位置。

## H：历史KV及decode证据

### H1：历史实现

固定提交 `47214c661aa708e4f645cb4bf76458ac54b15def`，分支 `exp/kv-rope`。

- `submission/kv_static/solution.py:60–67,86–151`：reset、容量P+G−1、G1、请求独立、原贪心。
- `submission/kv_static/kv_static_model/modeling_progen.py:97–113,223–270`：_prepare_kv_buffers、静态copy/views、prefill原布局。
- 同文件 `133–169`：stock QK/AV attention；`kv_rope/solution.py:1–32`：组合继承/安装。
- 用 `git show <SHA>:<path>` 读取，未切换历史分支或复制运行时代码。本轮确认该模型文件与 `b4d2a6c3bab76a367529613edf93c5e291b8b81e` 逐字节相同，SHA256在offline_audit。

### H2：完整Benchmark与聚合Profiler

原始目录 `data/data/20261029T143921Z-exp-kv-rope-1uclehr0/`；`profile/{baseline,kv_static,rope_cache,kv_rope}/*/metadata.json` 均记录 `47214c6`、`exp/kv-rope`、Torch2.4.1/HIP6.1.25065/device BW。B1 8步CPU+DCU模块报告，trace=false；每版CSV调用计数和输入哈希本轮重新核对。

完整结果在该目录 `bench/` 的两轮各版 `result.json`，四负载按比赛定义。数值汇总与逐轮行在 `data/decode-bubble-analysis/kv-results.json:benchmarks`；来源与限制在 `data/decode-bubble-analysis/REPORT.md:135–234`。报告引用保存的完整比较结果，不声称本轮重新运行或独立重算所有参考输出。

### H3：布局/QK/AV独立探针

`data/data/pair.IFfYRr/{rope_cache,kv_rope}/<load>/*/result.json` 与 `decode-{1,127,255或相应采样点}.trace.json`（真实文件名按各result.samples与offline_audit trace字段）。来源 `exp/kv-rope@b4d2a6c3bab76a367529613edf93c5e291b8b81e`，Torch2.4.1/HIP6.1.25065/BW。四负载每版3个历史位置，共24 trace；第一层热数据独立matmul，非完整Attention/生成Benchmark。

本轮24组geometry对原result.json核对；原result路径、hash和完整trace路径已写offline_audit。已有时间/kernel名统计在 `data/decode-bubble-analysis/kv-results.json:layouts[].groups`；B8 T159 21.76/22.08/79.52µs从已有报告引用，未在本轮重新计算全部重复范围时长。probe不能排除完整模型带宽竞争或证明当前SDPA路径无copy。

### H4：旧decode bubble

`data/decode-bubble-analysis/REPORT.md:13–133`、`results.json`、`validation.json`；源 `data/data/pair.mpW1Vc` 对应提交 `31b0a4534234dac758f9844eb57a4d5c47a64d6a`。B1、P32、G8，baseline/RoPE+SDPA显式decode1–7；只用于旧主机提交节奏证据。没有把旧bubble比例推广到当前集成或sampler。

## N1：当前集成可追溯实测

- 运行身份 `integration/fp32-optimized@11e27f85bf3e64202c0e3772bf19571eae762a28`。
- 原包 `reports/fp32-current-evidence/artifacts/batch.8ByxOJ.tar.gz`，SHA256 `ead39ce86e9b8acbf73b5c4dcc14a33160484e6ad91d8e443084e07af0eb0f75`（本轮重算相同）。成员根 `data/fp32-current/batch.8ByxOJ/session-4ttwak0u/`。
- 其中 `manifest.json` 含SHA、环境、argv及阶段状态；`A1/B1/B2/A2` 各 `command.json/runtime.json` 与 `raw/*/result.json` 保存四负载warmup3/repeat5完整ABBA。旧summary失败及本地复核边界在 `reports/fp32_integration_current_state.md:1–35`，不能抹去原退出状态。
- `profile-B1/raw/20261031T132220Z-integration-fp32-optimized-vxcrxwni/load1_b1_l32_g256.trace.json`；B8为 `profile-B8/raw/20261031T132245Z-integration-fp32-optimized-s7zc3rg7/load2_b8_l32_g256.trace.json`，各同目录metadata/CSV/模块文件。profile命令见已有报告第4节；G8、CPU+DCU、module scopes/report、trace、measure-unprofiled；FP32/Math/native/grouped/full-head/fused RoPE/GELU，KV/compile关闭。
- Torch2.4.1/HIP6.1.25065，device记录BW。任务目标gfx936；不将设备显示名当成ISA独立核验。本轮无服务器访问。
- 已有摘要 `reports/fp32-current-evidence/summary.json`、`profile-B1-launches.json`、`profile-B8-launches.json`，说明文档 `reports/fp32_integration_current_state.md:116–225`。launch明细的operator关联复用既有算法，本轮没有新恢复模块归属。
- 本轮直接读取原包两Trace，统计cpu_op范围及copy/sync类别，arange嵌套overload不双算launch。完整结果、Trace SHA在offline_audit。
- 模块归属仍partial；accounting pass只代表捕获数据守恒。Profiler约2倍扰动；设备Duration、API wall、idle补集不可相加或称正常推理可回收预算。

## 未解决的证据缺口

1. 当前Math SDPA接容量stride K/V的真实隐式copy/kernel与更新关键路径。
2. 当前无Profiler的整数position/选择链开销占比及可重复增益。
3. 任何新实现完整四负载逐Token一致性与请求交叉边界。
4. Anthropic exact在gfx936/HIP的输出、RNG与性能；其NVIDIA声明不提供这项证明。
5. 历史KV无稳定收益的唯一瓶颈归因，以及allocator实际成本。无证据项保留Unknown。
