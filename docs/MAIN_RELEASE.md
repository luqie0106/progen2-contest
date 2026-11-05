# main 阅读与交付指引

## 当前程序

统一入口为 `submission/solution.py`，导出 `Solution(model_dir,
tokenizer_path, device='cuda:0')`；`generate(prefixes, max_new_tokens)` 返回
规定数量、顺序和长度的新生成后缀。推理依赖均在 `submission/src/`，
无需仓库根目录实验包、测试数据或实验环境变量。

| 负载 | 路径 | 主要实现（相对于 submission/src/） |
|---|---|---|
| Load1 | K16 多 Token 验证，宽度 17 预捕获验证 Graph（FP16 权重 M=17 tiled HIP 投影，RoPE+KV 融合） | load1_rope/、load1_w16/、hip_gemv/、load14_verify_graph/、multi_token_verification/ |
| Load2 | tiled HIP FP16-weight GEMV（Joined/out_proj+fc_out 合并，fc_in+GELU 融合）+ split-KV Attention + 单步 Graph | joined_one/、outfc_merged/、gelu_fused/、hip_gemv/、hip_gemv_load2/、hip_gemv_load3/、w16a32/、w16a32_outproj/、fc_out_integration/、cap288_effective_length/、load23_scoped/ |
| Load3 | tiled HIP FP16-weight GEMV（Joined 融合 RoPE/KV，out_proj+fc_out 合并，fc_in+GELU 融合）+ split-KV Attention + 单步 Graph | joined_b4_rope/、joined_one/、outfc_merged/、gelu_fused/、hip_gemv/、hip_gemv_load2/、hip_gemv_load3/、w16a32/、w16a32_outproj/、fc_out_integration/、long_kv_attention/、load23_scoped/ |
| Load4 | 一次 FP32 前向完成 prefill 与前缀历史查找候选（至多 63）的贪心校验，未完成行续接 K16 验证 | load4_oneshot/、multi_token_verification/ |

其他共享优化包括静态 KV、联合 QK RoPE、Joined Projection、原生 FP32
MLP、自定义 GELU、RoPE 直写 KV、compiled residual/LayerNorm。
计算、累加、激活、KV 均为 FP32，不启用 TF32。Load2/3 的 Joined、fc_out 与 Attention out_proj 权重从公共 FP32 权重
就近舍入为 FP16 存储，载入后转 FP32 计算；Load1 宽 17 验证 Graph 复用同一 FP16 权重；Load4 与 prefill 权重保持 FP32。多 Token 仅用于 Load1/4。

`src/reference_api.py` 是原基准类的独立源码副本（供继承及常量复用），
不是运行时回退，不依赖评测器的 baseline/。`src/progen2/models/` 是
源码结构检查所需的统一模型源码，不包含权重或 Tokenizer。

## 验收记录与边界

当前提交源码为 main `5afa28f9141f3d6f687a49f37a2e02ba34d8144c` 的
`submission/`：在下述 prefill Graph 版本之上，Load1 的 K16 草稿在已观察的
请求内历史片段末尾按周期继续候选，仍由完整模型逐 Token 校验后接受。
合并记录引用 `official-abba-20261105T121451Z`：Load1 耗时下降 20.89%，
四负载均为 100%；该百分比相对于上一版 main，不是相对原始 FP32 baseline。

重新生成最终提交 evidence：在服务器 fetch 更新 `origin/main` 后运行
`python tools/submission_evidence.py`。它默认导出 `origin/main` 的独立 `submission/`
和 FP32 `baseline/`，分别通过未修改的 `run_public_test.sh` 完成一次完整四负载
测试，不重试、不拼接轮次。无需切换当前分支或清理已暂存的 evidence；
测试脚本也从同一提交导出，仅模型资源和缓存通过软链接复用原目录。
结果放在本轮明确打印的
`SUBMISSION_DIR/evidence/`：`baseline_public.json`、`submission_public.json`、
`baseline.log`、`submission.log`。程序保留运行 SHA、源码哈希、逐次退出码；
成功或失败退出均设置本轮产物权限并生成 `.tar`，路径由 `EVIDENCE_TAR` 打印。
离线复核使用 `python tools/submission_evidence.py --check <本轮 EVIDENCE_RUN 路径>`，
核对源码哈希、四负载规格、两臂 100% 一致率和环境信息，不调用 DCU。
脚本未通过或缺失的结果不能视为验收通过；报告仍需另行加入本轮
`SUBMISSION_DIR/report.pdf` 或 `report.docx`。下载包含测试辅助资料，最终 ZIP
仅压缩本轮 `SUBMISSION_DIR` 为顶层 `submission/`，遵守 `docs/SUBMISSION.md`。

以下为历史记录。

最终冻结版本 main `e29989d`（用户 2026-11-05 决定冻结）：官方测试 `bash run_public_test.sh submission`
0.2258/0.7933/1.3737/0.1396 s（合计 2.5324 s，低于上一版 `32447a5` 的 2.5461 s），四负载 100%，
`PREFILL_GRAPH_CAPTURED` 四个形状齐全；`results/submission.log` SHA-256
`398cb85de38c8be777f803c9bd012ca864973f8dff8e915411debd9a010735ff`，复制到 `submission/evidence/`。
ABBA 显示合计差异部分属漂移。冻结时未继续的方向：Load2/3 多 Token（B8/B4 受最慢行拖累，已实测变慢）、
HIP residual+LayerNorm 尾部（`b1bb759` 仅探针，无 DCU 结果）、整模型低精度（数值风险）。

prefill Graph（用户 2026-11-05 授权合入 main）：四个公开 prefill 形状（B1/B8/B4×32、B4×575）的原 FP32 前向在构造时捕获为 CUDA Graph，计时内回放（`src/prefill_graph/`），kernel 与顺序不变。官方测试 ABBA（`tools/official_abba.sh`，A=main 32447a5、B=exp/prefill-graph a3af3c8，各一次官方进程）：四次全部 100%；均值合计 2.5443→2.5114 s（降 1.30%），Load1 降 6.98%（镜像 +7.31%/+6.64%）、Load4 降 2.57%（+3.37%/+1.76%），Load2/3 镜像异号视为漂移；证据包 `official-abba-20261105T102330Z.tar`。官方回归以 main 上 `run_public_test.sh submission` 为准。

最新集成源 `integration/fp32-optimized@3d5bcc8`（用户 2026-11-05 授权合入 main）：Load1 宽 17 验证 Graph 内 RoPE、q/k 转置与 KV scatter 合为一次 Triton launch（`src/load1_rope/`），算子探针 q/K/V 逐位一致。快筛（仅 Load1）降 20.71%（镜像 21.98% / 19.42%），完整 Token 一致；结果目录 `20261105T095532Z-exp-load1-rope-b6hul6_8`（runner 复核阶段失败后以 `36c0796` 离线复核）。官方回归以 main 上 `run_public_test.sh submission` 为准。

最新集成源 `integration/fp32-optimized@0df65b1`：用户 2026-11-05 明确授权只接入 Load3。
独立入口改为 `joined_b4_rope.solution.Solution`，`src/joined_b4_rope/solution.py` 与 `src/hip_gemv/gemv.hip`
和该 integration 原文件逐字节相同。仅 B4、key `(4, 544)` 的 Joined 新增 RoPE/KV 融合；Load2 委托原实现。
执行提交 `0871d77f357d61fd543cdedf0b86bc00a35c4e2d` 快筛：Load3 1.467260→1.377299 s，降时 6.13%，
镜像 4.58%/7.66%，样本严格分离；Load2 虽未走新计算路径，仍实测 0.774228→0.799807 s（回退 3.30%，
镜像回退 3.04%/3.56%），原因未确定，不宣称其合并后性能不变。Load2/3 两臂 28 次非预热完整输出一致，
Graph 与编译观测门槛离线复核通过；Load1/4 本轮未跑，未跑正式 ABBA。
原始包 `20261105T062941Z-exp-joined-b4-rope-2kgohwit.tar`，SHA-256
`0b9536f6c3aa8cc38d8ce2c9b6b40bad38c3ebe6c387af2d4d2bc10aae34ed34`。
合并后官方四负载回归尚未执行，本记录不是新官方成绩。

最新集成源 `integration/fp32-optimized@5d09cd3`（用户 2026-11-05 授权按快筛合入 main）：Load2/3 每层 Joined 的 Q 块（B8 含 RoPE+KV）与 MLP+GELU 合为一次 HIP launch（`src/joined_one/`、`src/hip_gemv/` 新增 `gemv_joined`），算子探针逐位一致。执行提交 `ffb7009` 快筛（仅 Load2/3）Load2 降 7.60%、Load3 降 7.26%，两镜像均为正，完整 Token 一致；证据包 `20261105T061216Z-exp-joined-one-zz62jtxv.tar`，SHA-256 `425d577cd24bf860fd75daf1f7e5b9244d5d65b64edcbfa262701f4d74800e47`。官方回归以 main 上 `run_public_test.sh submission` 为准。

最新集成源 `integration/fp32-optimized@ac99f3c`（用户 2026-11-05 授权按快筛合入 main）：Load2/3 单步 Graph 内 out_proj与 fc_out 合为一次两段 K 的 HIP GEMV（`src/outfc_merged/`、`src/hip_gemv/` 新增 `gemv_tiled_bk2`）。执行提交 `81c9fe2` 快筛（仅 Load2/3）Load2 降 7.07%、Load3 降 4.06%，两镜像均为正，完整 Token 一致；证据包 `20261105T055130Z-exp-outfc-merged-lt5gf9ns.tar`，SHA-256 `f7855cf0fac2a87445763f214cca3080dd8080689759fa84fcca7f1a734c2445`。官方回归以 main 上 `run_public_test.sh submission` 为准。

最新集成源 `integration/fp32-optimized@66f392b`（用户 2026-11-05 授权按快筛合入 main）：Load4（B4/G64）一次前向完成 prefill 与候选验证（`src/load4_oneshot/`）。执行提交 `b61731f` 快筛 Load4 0.2164→0.1402 s（降 35.17%，两镜像35.21%/35.13%），其余负载未走该路由；四负载完整 Token 一致；证据包 `20261105T052311Z-exp-load4-oneshot-xrvogba2.tar`，SHA-256 `a0f71a7ec7bcedc4985e32b9774ce87fa8c8511df94f0c681a728f59f31b3cdb`。官方回归以 main 上 `run_public_test.sh submission` 为准。

最新集成源 `integration/fp32-optimized@d20e593`（用户 2026-11-05 授权按快筛单独合入）：B8 cap288（Load2）Joined Q
GEMV 收尾内完成 RoPE 与 KV 写入（`src/b8_qrope/`，算子级与原路径逐位一致）。执行提交 `cf4ca61` 快筛 Load2 降时
1.67%（两镜像为正），其余负载在 ±0.7% 内，四负载完整 Token 一致；证据包 `20261105T034331Z-exp-b8-qrope-v8boq927.tar`
（SHA-256 `16bf4121…240f`）本地离线复核通过。上一版 main `421ae31` 官方测试 0.3000/0.9464/1.5877/0.2157 s
（合计 3.050 s）、四负载 100%；本版须重新运行官方测试。

最新集成源 `integration/fp32-optimized@14d7c78`（用户 2026-11-05 授权按快筛合入）：B4（Load3）Joined Q 与融合
MLP+GELU 的块内 K 拆分改为 8（`src/b4_ks8/`）。执行提交 `712e04b` 快筛 Load3 降时 3.08%（两镜像为正），
Load2/4 回退 <0.5%，四负载完整 Token 一致；证据包 `20261105T033140Z-exp-b4-ks8-fuvumeaj.tar`
（SHA-256 `71d1c9db…c5ca`）本地离线复核通过。上一版 main `ddfeb2d` 官方测试 0.3084/0.9348/1.6748/0.2155 s
（合计 3.134 s）、四负载 100%；本版须重新运行官方测试。

最新集成源 `integration/fp32-optimized@035da0e`（用户 2026-11-05 授权按快筛合入）：Load2/3 单步 Graph 的解码 Attention
改用 split-KV 两段式 FP32 kernel（`src/attention_split/`）。执行提交 `2ff9f79` 快筛 Load3 降时 4.33%（严格分离），
Load1/2/4 在 ±0.4% 内，四负载完整 Token 一致；证据包 `20261105T024948Z-exp-attention-split-3yq55giy.tar`
（SHA-256 `2076e4c3…1080`）本地离线复核通过。上一版 main `7b83ec7` 官方测试 0.3001/0.9228/1.7271/0.2156 s
（合计 3.166 s）、四负载 100%；本版须重新运行官方测试。

最新集成源 `integration/fp32-optimized@e11fa73`（用户 2026-11-05 授权按快筛合入）：Load1 宽 17 验证 Graph 重新捕获，
Joined/fc_out/out_proj 改用 M=17 tiled HIP kernel 与 FP16 存储权重（`src/load1_w16/`）。执行提交 `3e60f3d` 快筛
Load1 降时 21.32%（严格分离），Load2/3/4 在 ±1% 内，四负载完整 Token 一致；证据包
`20261105T022545Z-exp-load1-w16-fszhsc25.tar`（SHA-256 `6085c8de…9728`）本地离线复核通过。上一版 main `9319e43`
官方测试合计约 3.25 s（用户回报）、四负载 100%；本版须重新运行官方测试。

最新集成源 `integration/fp32-optimized@3e0007d`（用户 2026-11-05 授权按快筛合入）：B4/B8 Joined MLP 半部的
fc_in 偏置 + gelu_new 融合进 tiled kernel 收尾（`src/gelu_fused/`）。执行提交 `c8110e5` 快筛（相对 tiled HIP）
Load3 降时 2.46%（严格分离）、Load2 1.71%，Load1/4 在 ±0.6% 内，四负载完整 Token 一致；证据包
`20261105T020755Z-exp-gelu-fc-out-kgrluu3e.tar`（SHA-256 `025e411d…09af0`）本地离线复核通过。上一版 main
`03c6b1a` 官方测试 0.3854/0.9533/1.7568/0.2149 s、四负载 100%；本版须重新运行官方测试。

最新集成源 `integration/fp32-optimized@caa762b`（用户 2026-11-05 授权合入，跳过正式 ABBA）：Load2（B8）与
Load3（B4）单步 Graph 的 Joined、fc_out、out_proj 改用 `src/hip_gemv/gemv.hip` 的 tiled kernel（权重在构造时
原地重排，不增显存；fc_out/out_proj 跨块 K 拆分，末块按固定顺序归约）。执行提交 `24c3950` 快筛（相对 Load3 HIP
GEMV）Load2 降时 13.19%、Load3 11.76%，Load1/4 在 ±0.3% 内，四负载完整 Token 一致；证据包
`20261105T014345Z-exp-tiled-bk-b0nkgzkl.tar`（SHA-256 `edf5106a…e89a`）本地离线复核通过。新增/更新 3 个 src 文件
与 integration 逐字节相同。上一版 main `e2a64df` 官方测试 0.3945/1.0795/1.9480/0.2153 s、四负载 100%；
本版须重新运行官方测试。

上一阶段：

最新集成源 `integration/fp32-optimized@de37d35aa4f6917ea0cf199db19d9d00126d2c38`：Load3（B4）单步 Graph 的
三个投影改用 `src/hip_gemv/gemv.hip`。构造时由 `hipcc`（`MLP_NATIVE_DTK_ROOT` / Torch `ROCM_HOME` /
`/opt/dtk`）编译为 `.so`，缓存在 `HIP_GEMV_CACHE`、`TORCH_EXTENSIONS_DIR` 或 `submission/.cache/hip_gemv`，
通过 ctypes 加载；编译失败直接报错，无回退。执行提交 `fb1c0ab` 的正式 ABBA（相对 `w16a32_outproj`）
Load3 降时 12.60%，101,376/101,376 Token 一致，证据包 `20261104T145001Z-exp-hip-fp16-gemv-ktxknoqo.tar`
（SHA-256 `91cac696…bc36`）本地离线复核通过。新增 3 个 src 文件与 integration 逐字节相同。
上一版 main `a02fb73` 官方测试 0.3951/1.1335/2.2203/0.2166 s、四负载 100%；本版须重新运行官方测试。

上一阶段：
最新集成源 `integration/fp32-optimized@7df3ce15a1702b2b257b8661a697223d2b473af6`：在下述组合上加入
Load2/3 W16A32 out_proj。执行提交 `01f2fa1` 的正式 ABBA（相对 `w16a32_load1_graph`）降时
Load2 5.63%、Load3 5.59%，Load1/4 未改动；101,376/101,376 Token 一致，证据包
`20261104T141650Z-exp-w16a32-outproj-kmzkzbom.tar`（SHA-256 `b20cfab5…0a97`）本地离线复核通过。
新增 `src/w16a32_outproj/solution.py` 与更新的 `src/w16a32/kernel.py` 与 integration 逐字节相同。
上一版 main `f13f09f` 的官方四负载测试为 0.3835/1.1847/2.3089/0.2157 s、四负载 100%；
本版尚需重新运行官方测试作为最终提交记录。

上一阶段：
集成源为 `integration/fp32-optimized@a93ab3e81aaf414903c1e15c8dd882c1cc998214`，用户 2026-11-04
授权合入。执行提交 `a4fa384` 的正式 ABBA（相对 `fc_out_integration`）降时 Load1 19.03%、
Load2 7.25%、Load3 5.84%、Load4 0.20%，101,376/101,376 Token 一致；证据包
`20261104T134630Z-exp-w16a32-load1-graph-5bkkwy0j.tar`（SHA-256 `042b806c…7d4c`）本地离线复核通过。

main 新增的 8 个 `submission/src/` 文件与 integration 原文件逐字节相同，无导入路径改动；
默认入口改为 `w16a32_load1_graph.solution.Solution`。本地通过语法与 src 内依赖可达检查。
本地没有 Torch/Triton，此独立目录尚未在 DCU 上运行；最终官方四负载测试须用此目录完成。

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
