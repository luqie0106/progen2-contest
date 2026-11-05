# 当前 integration：Load1 验证 Graph 内 RoPE + KV 写入融合

用户于 2026-11-05 授权按快筛结果合入 main（未跑正式 ABBA）。执行提交 `2e23933`（`exp/load1-rope`，复核修正
`36c0796` 只删去 Load2/3 专用的 `fc-out-kernels.json` 读取），在 joined_b4_rope integration 之上：Load1 宽 17 验证
Graph 内 `rotate()` ×2、q/k 转置与两次 `scatter_` 合为一次 Triton launch（`load1_rope/kernel.py`），同一乘积分别舍入
与加法，q 以 [B,W,H,96] 存储、[B,H,W,96] 视图返回（与原 stride 一致）。算子探针 20261105T095515Z：q/K/V 在起点
32/150/271/1014 全部逐位一致；27 层 3.18→0.19 ms。Load2/3/4 不变。

快筛（仅 Load1；1 预热、3 计时，对照 joined_b4_rope integration 0df65b1）：Load1 A1/B1/B2/A2 =
0.3086/0.2408/0.2430/0.3016 s，降 20.71%（镜像 21.98% / 19.42%），完整 Token 一致。结果目录
`20261105T095532Z-exp-load1-rope-b6hul6_8`：六阶段退出码 0；runner 复核阶段因读取 Load1 不存在的文件失败
（exit-code.txt 为 1），之后以 `36c0796` 对同一目录离线复核判定 SCREEN_CANDIDATE 并补写 report.json。
以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：仅 Load3 Joined + RoPE/KV 融合

用户于 2026-11-05 授权根据快筛只接入 Load3。通过真实 merge 合入
`exp/joined-b4-rope@0871d77f357d61fd543cdedf0b86bc00a35c4e2d`，基点为
`integration/fp32-optimized@5d09cd32be72b706e9429b7e93daa245451e2c26`。
默认入口 `submission/solution.py` 导出 `joined_b4_rope.solution.Solution`。
新路径仅在 `m == 4` 且请求 key 为 `(4, 544)` 时生效：一次 Joined launch
完成 Q/MLP+GELU、RoPE 与 KV 写入。其他请求委托原 `joined_one` 实现；
HIP 仅增加 B4 RoPE 模板分派，原 B8 分派及计算代码未修改。

本轮快筛（仅 Load2/3；A1/B1/B2/A2，每阶段 1 预热、3 计时）：

| 负载 | 对照均值 (s) | 候选均值 (s) | 降时 | 镜像 1 / 2 | 处理 |
| --- | ---: | ---: | ---: | --- | --- |
| Load2 | 0.774228 | 0.799807 | -3.30% | -3.04% / -3.56% | 保留原计算路径；实际耗时回退，原因未确定 |
| Load3 | 1.467260 | 1.377299 | 6.13% | 4.58% / 7.66% | 启用新路径 |

Load3 全部候选计时样本低于全部对照样本。Load2 虽未走新计算路径，
本轮仍实测回退，不能宣称合并后无回退；须由 main 四负载官方回归确认。
Load1/4 未在本轮快筛运行。本轮为探索快筛，未运行正式 ABBA；用户明确授权据此合入。
Load2/3 两臂 28 次非预热输出均与完整参考 Token 一致，Graph 与编译观测门槛经离线复核通过。
B4_rope 探针 q/MLP/k/v 均逐位一致（用户提供输出）；探针原 JSON 不在快筛包中。

原始证据包 `20261105T062941Z-exp-joined-b4-rope-2kgohwit.tar`，SHA-256
`0b9536f6c3aa8cc38d8ce2c9b6b40bad38c3ebe6c387af2d4d2bc10aae34ed34`；
本地从用户 Downloads 原包运行 `joined_b4_rope/run.py --review`，输出
`JOINED_B4_ROPE_OFFLINE_CHECK_PASS SCREEN_CANDIDATE`。
合并不改已测候选计算源码，仅更新入口与记录；正式成绩以 main 官方回归为准。

---

# 当前 integration：Load2/3 Joined 单次 launch

用户于 2026-11-05 授权按快筛结果合入（未跑正式 ABBA）。执行提交 `ffb700929e0e3a8f7665fbb65d95f7c603f8d260`
（`exp/joined-one`），在 outfc_merged integration 之上：Load2/3 每层 Joined 的 Q 块（B8 含 RoPE+KV 写入）与 MLP+GELU
块合为一次 HIP launch（`gemv_joined`，ksplit 8），各 block 代码与原两个 kernel 相同。算子探针 20261105T061107Z：
q/MLP/k/v 全部逐位一致；B4 1.002→0.868 ms、B8 1.440→1.161 ms（27 层）。

快筛（仅 Load2/3；1 预热、3 计时，对照 `outfc_merged` integration ac99f3c）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 |
| --- | ---: | ---: | ---: | --- |
| Load2 | 0.8537 | 0.7889 | 7.60% | 4.03% / 10.98% |
| Load3 | 1.5430 | 1.4309 | 7.26% | 8.80% / 5.72% |

Load2/3 完整 Token 一致（两臂 28 次非预热输出）；证据包 `20261105T061216Z-exp-joined-one-zz62jtxv.tar`，SHA-256
`425d577cd24bf860fd75daf1f7e5b9244d5d65b64edcbfa262701f4d74800e47`，本地离线复核通过。以 main 官方回归为准。

---

# 当前 integration：Load2/3 out_proj + fc_out 合并 tiled_bk

用户于 2026-11-05 授权按快筛结果合入（未跑正式 ABBA）。执行提交 `81c9fe2673b19e136b1a142f67a720bba3a87d36`
（`exp/outfc-merged`），在 load4_oneshot integration 之上：Load2/3 单步 Graph 内 out_proj（K1536）与 fc_out（K6144，含
bias）合为一次两段 K 的 cross-block split HIP GEMV（`gemv_tiled_bk2`，B4 16×6、B8 8×10），直接得到 attention+MLP 和；
MLP 尾部返回常驻零张量。算子探针 20261105T054720Z：B4 0.982→0.744 ms、B8 1.140→0.871 ms（27 层），确定性。
求和顺序变化，非逐位。

快筛（仅 Load2/3，用户授权范围；1 预热、3 计时，对照 `load4_oneshot` integration 66f392b）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 |
| --- | ---: | ---: | ---: | --- |
| Load2 | 0.9091 | 0.8448 | 7.07% | 8.54% / 5.59% |
| Load3 | 1.5661 | 1.5025 | 4.06% | 5.92% / 2.07% |

Load2/3 完整 Token 一致（两臂 28 次非预热输出）；证据包 `20261105T055130Z-exp-outfc-merged-lt5gf9ns.tar`，SHA-256
`f7855cf0fac2a87445763f214cca3080dd8080689759fa84fcca7f1a734c2445`，本地离线复核通过。Load1/4 未在快筛内运行，
以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：Load4 一次前向 prefill + 候选验证

用户于 2026-11-05 授权按快筛结果合入（未跑正式 ABBA）。执行提交 `b61731f1540c550d3c8aaf7746f5d6d4ec9d5696`
（`exp/load4-oneshot`），在 b8_qrope integration 之上：仅 B4/G64（Load4）用前缀自身的历史查找（与 K16 同一
`propose` 规则）提出至多 63 个候选，拼在前缀后一次 FP32 前向（B4×575），得到首 Token 与全部候选的贪心校验；
精确贪心前缀接受，未完成行从已提交 KV 继续原 K16 验证。B4×575 形状在构造时预热。Load1/2/3 路由不变。

快筛（1 预热、3 计时，对照 `b8_qrope` integration d20e593）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.3080 | 0.3038 | 1.34% | -0.19% / 2.87% | 否 |
| Load2 | 0.9052 | 0.8920 | 1.46% | 0.15% / 2.72% | 否 |
| Load3 | 1.5343 | 1.5717 | -2.44% | -3.61% / -1.24% | 否（未走该路由，视为漂移） |
| Load4 | 0.2164 | 0.1402 | 35.17% | 35.21% / 35.13% | 是 |

四负载完整 Token 一致（256/2048/2048/256 字符，两臂 56 次非预热输出）；Load4 每行提出 63、产出 64，K16 续接 0 轮。
证据包 `20261105T052311Z-exp-load4-oneshot-xrvogba2.tar`，SHA-256
`a0f71a7ec7bcedc4985e32b9774ce87fa8c8511df94f0c681a728f59f31b3cdb`，本地离线复核通过。
合并后以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：B8 Joined-Q + RoPE + KV 融合

用户于 2026-11-05 授权按快筛结果单独合入（未跑正式 ABBA）。执行提交 `cf4ca61f83bb9ca92ecf65e281a2104c9e758393`
（`exp/b8-qrope`），在 B4 ksplit 8 integration 之上：B8 cap288（Load2）Joined Q tiled GEMV 收尾内完成 RoPE 并把
k/v 直接写入静态 KV，后续 `_rope_cache` 直接返回已旋转 q。算子探针 20261105T032830Z mode 0 与 tiled GEMV +
`_rope_cache` 的 q/k/v 逐位一致。

快筛（1 预热、3 计时，对照 `b4_ks8` integration 14d7c78）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.3060 | 0.3060 | -0.00% | -0.41% / 0.40% | 否 |
| Load2 | 0.9315 | 0.9160 | 1.67% | 2.26% / 1.07% | 否 |
| Load3 | 1.6080 | 1.5981 | 0.61% | -1.04% / 2.27% | 否 |
| Load4 | 0.2158 | 0.2160 | -0.11% | 0.09% / -0.31% | 否 |

四负载完整 Token 一致（256/2048/2048/256 字符）；证据包 `20261105T034331Z-exp-b8-qrope-v8boq927.tar`，
SHA-256 `16bf41215063e2681ecc8c2cad24b40bff5609d0a583cee97582cd940750240f`，本地离线复核通过。
合并后以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：B4 Joined ksplit 8

用户于 2026-11-05 授权按快筛结果合入（未跑正式 ABBA）。执行提交 `712e04b3040d97bcf553e3d428659a462b2663c9`
（`exp/b4-ks8`），在 split-KV integration 之上把 B4（Load3）Joined Q 与融合 MLP+GELU 的块内 K 拆分由 4 改为 8；
权重与 kernel 不变，仅求和分组变化。

快筛（1 预热、3 计时，对照 `attention_split` integration 035da0e）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.3087 | 0.3001 | 2.79% | 3.09% / 2.49% | 是（未走该路由，视为漂移） |
| Load2 | 0.9340 | 0.9381 | -0.44% | -0.19% / -0.69% | 否 |
| Load3 | 1.6580 | 1.6069 | 3.08% | 1.02% / 5.07% | 否 |
| Load4 | 0.2161 | 0.2167 | -0.29% | -0.32% / -0.25% | 否 |

四负载完整 Token 一致（256/2048/2048/256 字符）；证据包 `20261105T033140Z-exp-b4-ks8-fuvumeaj.tar`，
SHA-256 `71d1c9db5a3917e109bebc1ca10dddf3b8399e1a204fca1fb0e3583f242bc5ca`，本地离线复核通过。
合并后以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：split-KV 解码 Attention

用户于 2026-11-05 授权按快筛结果合入（未跑正式 ABBA）。执行提交 `2ff9f793f45fc623352988dedd1e11fdab66f147`
（`exp/attention-split`），在 Load1 W16 integration 之上：B8 cap288 用 split-KV（tile 64 × 4 段）、B4 cap544/576
用 tile 64 × 8 段 FP32 解码 Attention，第二个 kernel 合并各段 max/分母/累加。同 exp/scale 公式，求和顺序不同。

快筛（1 预热、3 计时，对照 `load1_w16` integration e11fa73）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.2999 | 0.2993 | 0.19% | 0.38% / 0.01% | 否 |
| Load2 | 0.9324 | 0.9356 | -0.35% | 0.63% / -1.35% | 否 |
| Load3 | 1.7098 | 1.6357 | 4.33% | 7.15% / 1.51% | 是 |
| Load4 | 0.2161 | 0.2158 | 0.16% | 0.44% / -0.11% | 否 |

四负载完整 Token 一致（256/2048/2048/256 字符）；证据包 `20261105T024948Z-exp-attention-split-3yq55giy.tar`，
SHA-256 `2076e4c3b1ee1ec3f35a6541bf70057b065e7dded39c41fd8fb438461f7d1080`，本地离线复核通过。
合并后以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：Load1 FP16 权重宽 17 验证 Graph

用户于 2026-11-05 授权按快筛结果合入（未跑正式 ABBA）。执行提交 `3e60f3d3ff516d362d30322fb65cf493bd27151b`
（`exp/load1-w16`），在融合 GELU integration 之上：构造后重新捕获 Load1 宽 17 验证 Graph，捕获期间将 Joined、
fc_out、out_proj 换为 M=17 tiled HIP kernel（复用 Load2/3 的 tiled FP16 权重，不增显存），`finally` 恢复原模块。
FP32 激活与累加；Load1 权重由 FP32 改为 FP16 存储（用户授权扩展 FP16 范围）。

快筛（1 预热、3 计时，对照 `gelu_fused` integration 3e0007d）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.3923 | 0.3087 | 21.32% | 21.77% / 20.86% | 是 |
| Load2 | 0.9307 | 0.9220 | 0.93% | -0.04% / 1.89% | 否 |
| Load3 | 1.7171 | 1.7093 | 0.45% | 3.05% / -2.25% | 否 |
| Load4 | 0.2151 | 0.2156 | -0.26% | -0.31% / -0.21% | 否 |

四负载完整 Token 一致（256/2048/2048/256 字符）；证据包 `20261105T022545Z-exp-load1-w16-fszhsc25.tar`，
SHA-256 `6085c8de4b4833a6f5e9337213ef74cdd24e1e4d9ce64bff2cbcb5b406699728`，本地离线复核通过。
合并后以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：Load2/3 tiled HIP + 融合 fc_in/GELU

用户于 2026-11-05 授权按快筛结果合入（未跑正式 ABBA）。执行提交 `c8110e537322188a2aadc3ee75403db8d6cc8410`
（`exp/gelu-fc-out`），在 tiled HIP GEMV 之上把 B4/B8 Joined MLP 半部的 fc_in 偏置与 gelu_new 融合进 tiled
kernel 收尾，`_joined_tail` 跳过独立 GELU。FP32 计算；与 Triton GELU 非逐位一致（算子探针 ≤2.4e-7），以完整 Token 门槛判定。

快筛（1 预热、3 计时，对照 `hip_gemv_load2` integration caa762b）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.3895 | 0.3871 | 0.60% | 2.20% / -1.03% | 否 |
| Load2 | 0.9375 | 0.9215 | 1.71% | 4.07% / -0.63% | 否 |
| Load3 | 1.7485 | 1.7055 | 2.46% | 2.78% / 2.14% | 是 |
| Load4 | 0.2170 | 0.2170 | -0.01% | -0.27% / 0.26% | 否 |

四负载完整 Token 一致（256/2048/2048/256 字符）；证据包 `20261105T020755Z-exp-gelu-fc-out-kgrluu3e.tar`，
SHA-256 `025e411d36e078302788de5fb6340e250df9b51ba15afa36428442f8d8509af0`，本地离线复核通过。
合并后以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：Load2/3 tiled HIP FP16-weight GEMV

用户于 2026-11-05 授权合入（跳过正式 ABBA）。执行提交 `24c39507b0a7a1039528664cf2c340a03d92d7c7`（`exp/tiled-bk`），在 Load3 HIP GEMV 之上：
Load2（B8）与 Load3（B4）单步 Graph 的 Joined 用 tiled 块内 K 拆分，fc_out 与 out_proj 用 tiled 跨块 K 拆分
（末块按固定下标顺序归约 + 偏置，静态缓冲，Graph 安全）；FP16 权重 `__init__` 中原地重排，不增显存；
FP32 激活与 FP32 `__fmaf_rn` 累加。Load1/4 不变。

快筛（1 预热、3 计时，对照 `hip_gemv_load3`）：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 |
| --- | ---: | ---: | ---: | --- |
| Load1 | 0.3926 | 0.3916 | 0.24% | 0.95% / -0.47% |
| Load2 | 1.0833 | 0.9404 | 13.19% | 11.81% / 14.58% |
| Load3 | 1.9354 | 1.7077 | 11.76% | 11.78% / 11.74% |
| Load4 | 0.2161 | 0.2163 | -0.10% | -0.11% / -0.08% |

四负载完整 Token 一致（256/2048/2048/256 字符）；证据包 `20261105T014345Z-exp-tiled-bk-b0nkgzkl.tar`，
SHA-256 `edf5106af5527697f9fc5f21699add5a79ea028572322295e622a099f831e89a`，本地离线复核通过。
正式 ABBA：用户授权跳过；合并后以 main 官方 `run_public_test.sh submission` 回归为准。

---

# 当前 integration：Load3 HIP FP16-weight GEMV

用户于 2026-11-04 授权合入。执行提交 `fb1c0ab3e7263dbb4fb634063bf4d55259b896cf`，在
`w16a32_outproj` 之上把 Load3（B4）单步 Graph 的 Joined、fc_out、out_proj 换为手写 HIP GEMV：
FP16 存储权重，每 wavefront 4 列、16 字节向量读取，FP32 `__fmaf_rn` 累加，固定 butterfly 归约。
Load2（B8）仍走已验收 Triton；Load1/4 不变。`hipcc` 在构造时编译到缓存，计时前完成。
默认入口 `submission/solution.py` 导出 `hip_gemv_load3.solution.Solution`。

正式 ABBA（3 预热、5 计时）对照为 `w16a32_outproj`：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.3918 | 0.3900 | 0.462% | 1.249% / -0.321% | 否 |
| Load2 | 1.1294 | 1.0920 | 3.311% | 3.617% / 3.005% | 是（未改动，视为噪声） |
| Load3 | 2.2235 | 1.9433 | 12.603% | 11.772% / 13.432% | 是 |
| Load4 | 0.2159 | 0.2154 | 0.219% | 0.195% / 0.243% | 否 |

101,376/101,376 Token 一致；证据包 `20261104T145001Z-exp-hip-fp16-gemv-ktxknoqo.tar`，
SHA-256 `91cac6969f89dfe7570a6b64aae25e26a17d44a9691fca2102e2e776ae87bc36`，本地离线复核通过。
所用 HIP `.so` SHA-256 `fc8c07f9cf8f2437d28418945b8fee07325942a3c53828488bbae3b667547e58`。
开发测量，不是正式成绩；合并后未另跑 DCU 回归。

---

# 当前 integration：Load2/3 W16A32 out_proj

用户于 2026-11-04 授权合入。执行提交 `01f2fa1c691d023c975adbe901919b8f8ca31e0b`，在已合入的
`w16a32_load1_graph` 之上，把 Load2/3 单步 Graph 中的 Attention out_proj 换为 FP16 存储权重、
FP32 IEEE 点积与累加的 split-K4 kernel；仅在 Load2/3 Graph 捕获期间替换，捕获后恢复原模块。
默认入口 `submission/solution.py` 导出 `w16a32_outproj.solution.Solution`。

正式 ABBA（3 预热、5 计时）对照为 `w16a32_load1_graph`：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.3914 | 0.3883 | 0.802% | -0.694% / 2.281% | 否 |
| Load2 | 1.1930 | 1.1258 | 5.630% | 6.400% / 4.850% | 是 |
| Load3 | 2.3570 | 2.2252 | 5.592% | 4.694% / 6.494% | 是 |
| Load4 | 0.2158 | 0.2159 | -0.061% | 0.391% / -0.516% | 否 |

101,376/101,376 Token 一致；证据包 `20261104T141650Z-exp-w16a32-outproj-kmzkzbom.tar`，
SHA-256 `b20cfab545e8c968047aac106cffdc3e82af1a78fa8a5bfcb0f35b6b36a00a97`，本地离线复核通过。
开发测量，不是正式成绩；合并后未另跑 DCU 回归。

---

# 当前 integration：Load2/3 W16A32 + Load1 验证 Graph

用户于 2026-11-04 授权合入。执行提交 `a4fa384c14e4902b26a62c472200d22806186f05`，
基点 `48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`。默认入口 `submission/solution.py`
导出 `w16a32_load1_graph.solution.Solution`：

- Load2/3：Joined 与 fc_out 权重以 FP16 存储，载入后转 FP32，IEEE FP32 点积与累加；
  激活、偏置、KV 与输出均为 FP32。分块与已验收 F168 / split-K4 相同。
- Load1：K16 宽验证改为预捕获的宽度 17 FP32 Graph 回放；Load4 保持 integration K16。

正式 ABBA（3 预热、5 计时、A1/B1/B2/A2）对照为 `fc_out_integration`：

| 负载 | 对照 (s) | 候选 (s) | 降时 | 镜像 1 / 2 | 严格分离 |
| --- | ---: | ---: | ---: | --- | --- |
| Load1 | 0.4815 | 0.3898 | 19.034% | 19.658% / 18.408% | 是 |
| Load2 | 1.2660 | 1.1742 | 7.252% | 5.618% / 8.871% | 是 |
| Load3 | 2.4573 | 2.3137 | 5.842% | 4.050% / 7.566% | 是 |
| Load4 | 0.2163 | 0.2158 | 0.198% | -0.001% / 0.396% | 否 |

完整与计时 Token 101,376/101,376 一致；计时内无 Graph 捕获、无新编译。
证据包 `20261104T134630Z-exp-w16a32-load1-graph-5bkkwy0j.tar`，SHA-256
`042b806cb0c131c06e58a8082e97e97d2a34fc75974ff04b3640454f3b477d4c`，本地离线复核通过。
这是开发测量，不是正式竞赛成绩；Load2/3 权重存储已不再是全程 FP32。
合并后未另跑 DCU 回归。

---

# 当前 FP32 integration：Load2/3 fc_out split-K4

验收基点为 `2ba9c3a83f5585c1a90fee70ff471f9ba1c053f6`，DCU 执行提交为
`a2b5ecf7c2e9ebb6c1311f977ccdd8f55ae21ee8`。默认入口
`submission/solution.py` 导出 `fc_out_integration.solution.Solution`。
仅 B8/L32/G256 与 B4/L32/G512 启用 fc_out split-K4，Load1/4 沿用 K16。
合并树与验收提交的代码相同。

| 负载 | 基点均值 (s) | 候选均值 (s) | 降时 | 镜像 1 / 2 降时 |
| --- | ---: | ---: | ---: | ---: |
| Load1 | 0.485539 | 0.484433 | 0.228% | +0.765% / -0.309% |
| Load2 | 1.397935 | 1.258508 | 9.974% | +10.220% / +9.727% |
| Load3 | 2.718887 | 2.469527 | 9.171% | +9.215% / +9.129% |
| Load4 | 0.214983 | 0.215110 | -0.059% | -0.193% / +0.074% |

单轮 A1/B1/B2/A2 的 92,160/92,160 个计时 Token 一致。公开 Token、
生命周期、同容量切换、Graph/KV、编译与原始二进制身份通过离线复核。
Load2/3 样本严格分离。所有汇总与镜像回退均严格小于 1%。
进程峰值 reserved 显存均为 8,665,432,064 B，候选峰值 allocated 少 1,024 B。
计时结束后的 inactive 路径 host allocate 采样中位数由 3.99–4.01 μs
升至 5.04–5.07 μs。该测量包含观测器且在生成计时之外。

证据包 `20261103T235507Z-detached-2_6e3lnl.tar` 的 SHA-256 为
`a1f740f764182f7acf4ff9d29efd112ee817ac40e1e4a7b531f7eb8b82557426`。
两次身份校验停止的历史结果及旧基点的 `NO_GO_FULL_CANDIDATE` 继续保留。
这是相对当轮 integration 基点的测量，合并后未另跑 DCU 回归。

---

# 历史 FP32 integration：Load1/4 K16 + Load2/3 scoped Joined

用户于 2026-11-03 确认服务器运行
`20261103T141500Z-exp-load14-k16-load23-scoped-premerge-bzkpcwri`
显示 `MERGE_ACCEPT`，并授权合入 integration/main。执行提交为
`cb251585fca6212d663fb26eea2ac1daeac7df12`。本地未收到该轮原始结果包，
因此此处仅记录用户确认，不填报未核对的耗时、收益或离线检查结果。

默认入口 `submission/solution.py` 直接导出
`load14_load23_scoped/solution.py`：Load1/4 保留 K16，多 Token 不用于
Load2/3；Load2 为有效长度 Attention + scoped F168 Joined，Load3 为
长 KV Tile128 + scoped F168 Joined。通过真实 merge 保留组合历史；
计算源码未变，仅更新默认重导出入口，未另跑合并后 DCU 回归。
原始交替确认的 NO_GAIN 不改写。本轮详细数值以服务器原始结果包为准。

---

# 历史 FP32 integration：长 KV Attention

用户已接受长 KV 正式 ABBA，并授权合并。真实合并提交为
`1a9d78e795dca95f022c6d686dd8871da78f154b`，父提交为
`60357ffb03bb47741bb5932b8409eb7796d2fd81` 和
`78cc9b78b03700d7d49105b0ec408cbfed9e94e1`。默认入口
`submission/solution.py` 直接导出 `long_kv_attention/solution.py`：
capacity 288 保留已集成 fused attention，B4 capacity 544/576 使用已测
Tile 128 长 KV 内核。最终入口在执行提交
`5ba59cee240b5d281e40b5137e357c2bd681f596` 的真实 DCU 冒烟通过：
4,608/4,608 Token 一致，Graph/KV 推进、五请求生命周期和实际分派通过。
冒烟结果包 `20261103T055055Z-exp-long-kv-integration-smoke-oumefmu1.tar`
的 SHA-256 为 `32220a84583e3ccbd2bd40e52dc5316428b95ee1f99d160c97ca5389e8caba1b`。
后续仅增加本段证据记录，计算源码与实际执行提交相同。

正式 ABBA 的实际执行 SHA 为 `1bdb8e6eb638f18c5f3ca81c5279a6af3a03fe05`。
四负载平均降时分别为 -0.863%、1.466%、27.157%、17.237%；Load 1
在预注册 1% 回退容忍范围内，但镜像及样本分离证据不足，保留此风险。
完整 Token、Graph、KV 与生命周期证据及单轮结果边界见
`long_kv_attention/README.md`。这不是正式竞赛成绩。

---

# 历史 FP32 integration：Capacity-288 Attention + Joined Inductor Graph

默认公开测试入口 `submission/solution.py` 导出 `attention_cap288/solution.py` 的 `Solution`。冻结控制为 `78e441e0f565ba8c14b23541dd839392f6623f0c`，正式执行候选为 `86401c9c75597ac1437f3cce1694d449b78e38f8`。capacity 288 使用 fused attention，544/576 保留当前 integration Math SDPA；其他计算路径保持不变。

独立正式 ABBA 四负载平均降时分别为 12.410304%、19.076558%、1.670022%、-0.246238%；B1/B8 两组镜像正向、全样本严格分离，其他负载回退不超过 1%，四负载均值之和下降 7.957517%。完整 Token 4,608/4,608、Graph、生命周期及已观测编译门槛通过。原始证据见 [结果包](analysis/cap288-current-integration/20261103T035720Z-exp-cap288-attention-current-integration-oy9e5dti.tar)。这是单轮实验而非正式竞赛成绩；合并后默认入口改为重导出该候选，未另跑合并后 DCU 回归。以下保留历史记录。

---

# 当前 FP32 integration：Joined Inductor GEMM + Graph Dataflow + Compiled Tail

默认公开测试入口 `submission/solution.py` 导出 **`joined_inductor_dataflow_tail/solution.py`** 的 `Solution`。控制组为 `graph_dataflow_compiled_tail/solution.py@4e0200a979a5aa45633d5a60180628e131ace8eb`；候选保留直写 KV、compiled tail、完整 Graph 和其他计算路径，仅替换 joined projection 的 GEMM。

四负载正式 ABBA 执行 SHA `3bb28d1bc3497848e5d99510bb149799c4626122`；相对该控制组的中位耗时分别降低 7.226237%、7.915154%、6.729725%、7.162824%。完整 Token、生命周期、Graph 门槛及 92,160/92,160 计时 Token 一致通过；结果经本地离线复核。完整证据与编译观察边界见 [正式验证](analysis/joined-inductor-dataflow-tail/FORMAL.md)。选择入口只重导出已测类；未另跑合并后 DCU 回归。该数据不是正式竞赛成绩。以下为历史记录，其中“当前入口”仅指对应历史阶段。

---

# 当前 FP32 integration：Graph Dataflow + Compiled Tail

默认公开测试入口 `submission/solution.py` 直接导出 **`graph_dataflow_compiled_tail/solution.py`** 的 `Solution`；后者是正式 ABBA 的实际候选。控制入口 `cross_module_gemm/solution.py` 保留。组合保持 Full-step Graph、静态 KV、Joined Projection、Native MLP、Joint RoPE，并启用 RoPE 直写 KV 和局部 compiled residual/LayerNorm。

独立正式 ABBA 执行 SHA `3b855fce881d97edf899d0bdc7d4af2cff723ff8`，四负载降时 11.214298%、5.687599%、5.201007%、4.819935%，镜像及全样本分离均通过；92,160/92,160 计时 Token 一致。完整 Token/生命周期使用已通过且计算源码未变的证据。结果和边界见 [正式验证](analysis/graph-dataflow-compiled-tail/FORMAL.md)。默认入口仅直接重导出已验证类，不改变其计算；未另跑合并后 BW 回归。以下为历史记录，其中“当前入口”只指当时状态。

---

# Graph dataflow 预合并工作区（尚未集成）

本 `exp/graph-dataflow-premerge` 工作区的候选入口为
`graph_dataflow_fusion/solution.py`；最新 integration 对照仍为
`cross_module_gemm/solution.py@3321e466a48562fc950f95c0ad7b91ebb06f97cc`。
保留完整 Cross-module GEMM + Full-step Graph 组合。
用户授权带 Load 4 严格样本分离失败记录推进预合并；其确认轮平均降时为
4.166381%，不是平均回退。两轮正式结果仍保留 NO_GO_A，不改写成通过。
组合 Token/Graph/端到端快筛尚待 DCU 执行；integration/main 未合入。
证据、风险及复用说明见 `reports/graph-dataflow-fusion/PREMERGE.md`。

---

# 当前 FP32 integration 入口：跨模块 GEMM

当前分支：`integration/fp32-optimized`。执行入口：**`cross_module_gemm/solution.py`**。
2026-11-02 用户批准合入已验收的 `exp/cross-module-gemm-premerge@a6aee55`。
实际 DCU 验证提交：`fb7065b9db90fcd1b02b5f8185ab62c6b0187157`。

入口保留 Full-step Decode Graph、Grouped QKV、Joint RoPE、Expanded RoPE、Custom
GELU 和 native fc_out；Decode 的 QKV 与 fc_in 合为一次共享输入 GEMM。
Prefill 沿用原路径。原 `full_step_graph/solution.py` 保留作增量控制组，
`baseline`、`submission/solution.py`、公开输入和原 Benchmark 未替换。

完整四负载预合并 ABBA、Token、Graph、扩展身份与离线复核通过，增量降时分别为
6.275360%、4.098986%、8.803671%、8.133682%。这些是相对旧完整 Graph 组合的
开发测量，不是相对 baseline 的降时，也不是正式竞赛分数。
验收使用已验证 Gate1 `.so`，重建的 JIT 二进制不属于这份二进制身份验收。
完整证据见 `docs/analysis/cross-module-gemm/premerge-fb7065b.1Cixgw.tar.gz`。

后续新实验从最新远端 integration SHA 建立并使用本入口作为组合控制。
本次合并未改变已测推理源码；未额外执行合并后 DCU 回归，不能记为已通过。
main 不变。

近期分支检查：Grouped QKV / Joint RoPE / Expanded RoPE / Custom GELU /
Native MLP / Full-step Graph 均已包含；`feat/graph-kv-bucketing@c803bd1`
仍待 BW 完整数值/Token/性能验收，`feat/graph-prefill-kv-direct@0bd826c`
为 NO_GO，均未集成。双 Add / no_joint 按已有正式结果未晋级。

以下保留历史记录；其“当前”只指各自当时的分支状态。

---

# Cross-module GEMM premerge entry (validated)

This exp/cross-module-gemm-premerge checkout uses **cross_module_gemm/solution.py**
as the candidate entry. The matched latest integration control remains
**full_step_graph/solution.py**. The formal feature ABBA passed; this merge's
own DCU validation passed at fb7065b9db90fcd1b02b5f8185ab62c6b0187157.
Decision: PREMERGE_VALIDATION_PASS. integration/main are unchanged.

The candidate entry actually joins grouped QKV + MLP fc_in in direct Graph decode;
its capture observer must see 27 joined calls per step and no old QKV/fc_in path.
Original prefill, joint RoPE, math SDPA, custom GELU, native fc_out and residual
order are retained. See docs/analysis/cross-module-gemm/CANDIDATE_DESIGN.md.

---

# 当前 FP32 integration 入口

分支：`integration/fp32-optimized`。当前入口：**`full_step_graph/solution.py`**。

2026-11-02，用户签发 `MERGE_ACCEPT`，批准将冻结源
`exp/full-step-graph-premerge@8eeab99b9ab9ba919e8bb9ece155f9de9e4dc266`
通过真实 merge 合入 integration。合并提交：
`2c8355a63355c01a9c52b97b37728ac75c0b5cea`。

本入口包含 grouped QKV、joint QK RoPE、custom GELU、冻结 native MLP plans、
静态 KV 和完整一步 Decode Graph；Prefill 仍走已安装模型的真实前向。
昨天的 `feat/mlp-block-dispatch@b526f9b` 和 custom GELU 功能分支均已包含在真实历史中，
Graph 的 Decode 确实调用 native MLP。此完整组合将作为后续反向消融的冻结基点。
`qk_joint_rope` 保留为原 integration 对照，`baseline` 保留为原始 FP32 参考。
`submission/solution.py` 未替换为集成入口。

两轮同轮 v4 对照、完整公共 Token、生命周期和跨会话性能证据对应测量提交
`8eeab99`；原始解压数据和复核报告保留在
`exp/full-step-graph-premerge@d2d7748` 的
`reports/full-step-premerge/20261102/`。不把历史增量相加，不将 Benchmark
均值当作正式竞赛成绩，也不声称全模型浮点逐位一致。

用户随后明确取消合并后回归：**未执行合并后的 DCU 公共 Token 回归**，
不能记录为已通过。合并没有修改冻结候选的推理源码。main 未获合入批准。
完整决策记录见 [集成决策](../reports/full-step-integration/MERGE_DECISION.md)。

---

# 2026-10-31 的历史基点记录

以下保留原 QKV 阶段说明；其中“当前”“最新”均指该历史阶段，不代表现行入口。

# FP32 持续优化基点

集成分支：`integration/fp32-optimized`。

状态：**FP32 Combined Candidate — Token Validated / Performance Validated**。
该标记仅指已保存的公开四负载生成一致性及各阶段的增量性能证据，
不代表所有输入验证、官方比赛评分或最终方案已经确定。

## 已验证运行时

- 最新验收提交：`4c379c6b91f77a712f48b3098dd7883dbdcd6702`。
- 最新实验来源：`exp/qkv-fp32-optimized`；真实 merge 回本分支，保留原功能和组合历史。
- 当前作品入口：`qkv_fp32_optimized/solution.py`。
- 固定 FP32、Math SDPA、grouped QKV 投影布局和 view-only head 拆分；SDPA layout 保持 native，不额外 contiguous。包含 Expanded RoPE Cache、FP32 RoPE Fusion、custom GELU，以及完整 head 的 RoPE 输出。
- 原集成入口 `attention_rope_layout/solution.py` 保留，作为不含 grouped QKV 的对照 A；更早的 `rope_fp32_fused_mlp/solution.py` 也保留。
- 不启用 compile-gelu、compile-mlp 或 KV 优化；保留原生动态 KV 行为。
- 原始参考入口仍为 `baseline/solution.py`，不修改它来指向优化方案。

当前 QKV 入口及其运行时依赖与最新验收提交相同。合并仅更新分支历史和集成说明，
没有改变已测计算路径。最新真实 DCU 四负载 ABBA（warmup=3、repeat=5、无 Profiler）
80 次测量全部 Token 一致，92,160/92,160；相对 `attention_rope_layout` 累计耗时下降
8.4504%，四负载两个 AB 对全部正向，且各负载 max(B)<min(A)。
B8/8 Token 冒烟通过，logits 不位相同。这是一轮公开负载增量验证，不能视为跨机器、
跨日稳定性或官方比赛成绩。完整原包、配置身份、日志、逐次 JSON 与离线复核见
[QKV 组合审核报告](analysis/qkv-fp32-optimized/REPORT.md)。

此前完整 head RoPE 的验收提交为 `de13eeff9e78dc73823df8ec9e37165deb79b961`，
相对 `rope_fp32_fused_mlp` 的同期增量耗时下降 4.7733%；见
[Attention RoPE 接入报告](analysis/attention-rope-layout-qmV3Vn/REPORT.md)。
此前 MLP 接入证据见 [历史审查](analysis/rope-fp32-fused-mlp-NWt1UW/REPORT.md)。

## 后续实验

从此基点创建独立功能分支，分别验证精度和相对当前基点的增量性能；
通过验证的功能再通过真实 Git merge 接回集成分支，不用复制文件或 cherry-pick 替代合并。
保留无收益或失败实验的原始记录，不将其默认启用。

加入本次 Attention RoPE 优化之前，相对原始 FP32 Baseline 的统一四负载 ABBA 已在提交 `0aeb598` 完成，
80 次测量生成一致率全部 100%，总体耗时下降 26.9089%，加速比 1.36816×；
四负载的两次配对均正向。该数字直接由同轮计时得到，没有相加历史增量。
Baseline 存在进程间漂移，不能视为任意环境的固定收益或比赛评分，
完整数据与边界见 [总收益对照报告](analysis/baseline-vs-fp32-XEZzyH/REPORT.md)。

上述 26.9089%、历史 4.7733% 和本轮 8.4504% 属于不同对照实验，不能相加或当作当前入口
相对原始 Baseline 的直接测量。当前 main 保持不变；后续实验以
`qkv_fp32_optimized` 为新对照入口，单独验证精度和增量性能。
