# main 阅读与交付指引

## 当前程序

统一入口为 `submission/solution.py`，导出 `Solution(model_dir,
tokenizer_path, device='cuda:0')`；`generate(prefixes, max_new_tokens)` 返回
规定数量、顺序和长度的新生成后缀。推理依赖均在 `submission/src/`，
无需仓库根目录实验包、测试数据或实验环境变量。

| 负载 | 路径 | 主要实现（相对于 submission/src/） |
|---|---|---|
| Load1 | K16 多 Token 验证生成 | multi_token_verification/、load14_multi_token_attention/ |
| Load2 | 有效长度 Attention + scoped F168 Joined + 单步 Graph | cap288_effective_length/、load23_scoped/、load23_joined/ |
| Load3 | 长 KV Tile128 + scoped F168 Joined + 单步 Graph | long_kv_attention/、load23_scoped/、load23_joined/ |
| Load4 | K16 多 Token 验证生成 | multi_token_verification/batched.py |

其他共享优化包括静态 KV、联合 QK RoPE、Joined Projection、原生 FP32
MLP、自定义 GELU、RoPE 直写 KV、compiled residual/LayerNorm。
全程 FP32，不启用 TF32、FP16、BF16 或量化。多 Token 仅用于 Load1/4。

`src/reference_api.py` 是原基准类的独立源码副本（供继承及常量复用），
不是运行时回退，不依赖评测器的 baseline/。`src/progen2/models/` 是
源码结构检查所需的统一模型源码，不包含权重或 Tokenizer。

## 验收记录与边界

集成源为 `integration/fp32-optimized@179ad19a0bb0a557aed3550db731122c7f0c3694`。
用户确认执行提交 `cb251585fca6212d663fb26eea2ac1daeac7df12` 的服务器结果
`20261103T141500Z-exp-load14-k16-load23-scoped-premerge-bzkpcwri`
显示 MERGE_ACCEPT，授权真实合并。该轮原始包未提供给本地，具体数值和
离线复核状态不在此补造；旧交替确认 NO_GAIN 保留。

main 的交付整理仅移动实际依赖、将两个运行时函数从 probe/benchmark
抽出、改为包内引用，并为已冻结的 Attention batches 提供 `1,4,8` 默认值。
full_step_graph 的常量导入变更使文件 SHA 改变，源码身份检查同步记录新 SHA；
计算表达式未改。整理后的独立目录尚未做真实 DCU 回归，不能把旧 ABBA
直接声称为这一新文件布局的硬件验收。最终官方四负载测试须用此目录完成。

本地已通过全运行源码语法检查、与 integration 原源码逐文件对应检查、
两个拆出函数的 AST 等价检查、包内依赖路径及源码 SHA 检查。
本地没有 Torch/Triton，未执行真实导入、模型构造或 DCU 测试。

## 环境与正式运行

需要 HIP PyTorch（验收环境为2.4.1）、对应 DTK/rocBLAS 头文件和库、
Triton、Transformers、Tokenizers、Accelerate、NumPy，以及 C++ 构建工具。
原生扩展在构造时加载/构建；若 DTK 不由 PyTorch 正确发现，运行前设置
`MLP_NATIVE_DTK_ROOT` 为真实安装路径，不要硬编码个人服务器目录。
输入无关编译在初始化中准备；必须确认正式测量期间无新增编译。

从仓库根目录使用未修改的官方脚本运行：

```bash
mkdir -p results
bash run_baseline.sh 2>&1 | tee results/baseline.log
bash run_public_test.sh submission 2>&1 | tee results/submission.log
```

以上是使用说明，不是已执行记录。服务器产物请使用本轮明确的 results
目录；遵循项目约定将其放到共享 results 根下并保存完整日志和退出码。

## 报告与最终 ZIP

先读 `docs/SUBMISSION.md`、`docs/INTERFACE.md`、
`docs/FP32_OPTIMIZED_BASELINE.md`。历史设计说明在
`docs/implementation-history/`，完整实验脚本和原证据继续由 integration
及实验分支保留；部分历史链接需到对应分支查看。

**当前不是材料齐全的最终作品包**。组员仍须补入：

1. `submission/report.pdf` 或 `submission/report.docx`，二选一。
2. `submission/evidence/` 中最终版本的完整本队测试 JSON/日志，及同规格
   FP32基准 JSON/日志；不能拿 integration-relative ABBA 代替基准对照。
3. 在报告填写真实队名、队长学号、成员分工、环境和运行步骤，不填推测数值。

最终只压缩 `submission/` 为 `progen2_<队长真实学号>.zip`，唯一顶层目录
必须是 `submission/`。不要带入仓库根目录、baseline/、公共权重、Tokenizer、
测试工具、缓存、pyc 或无关临时文件；不另交作品 README。
