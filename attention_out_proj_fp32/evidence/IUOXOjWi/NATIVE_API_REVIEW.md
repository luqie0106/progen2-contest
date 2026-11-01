# Native API 能力审核

原包 `native-api-20261101T094546Z.tar.gz`，SHA256 `6bfa58fbfb989f08272ed0fe710df97ad333696fad2c3f18239388c299857e85`；原包随本目录保留。

采集提交 `66ece7c797ee3be106f194b64a74509fc3de96c4`，Torch 2.4.1 / HIP 6.1.25065。未初始化 GPU、未运行 GEMM/调优。

确认 `/opt/dtk-25.04/lib/librocblas.so.4.1` 导出：

- `rocblas_gemm_ex_get_solutions`
- `rocblas_gemm_ex_get_solutions_by_type`
- `rocblas_gemm_ex` / `rocblas_sgemm`
- handle、stream、atomics、pointer mode、version 相关入口

`/opt/dtk/bin/hipcc`、`/usr/bin/c++`、nm 可用，rocblas-bench 不在 PATH。hipBLAS 2.1 / hipBLASLt 0.6 库路径也已记录。这只是导出符号能力，未证明指定真实 shape 有任何非 Default solution，也未证明这些入口 ABI 与上游相同。

发现采集器只使用顶层 `glob('*.h')`，因此原包仅保存 rocblas.h。该文件直接包含 `internal/rocblas-{auxiliary,export,functions,types,version}.h`，并在 ROCBLAS_BETA_FEATURES_API 下包含 `internal/rocblas-beta.h`。关键函数声明和枚举定义缺失。现已修正为递归收集；不能依据符号名或历史 MLP solution 猜测 ABI 并发起调用。

下一步仅补齐本机安装的 `/opt/dtk/include/rocblas` 头文件树，不占 GPU。拿到声明后才准备受限的实际 shape solution inventory，仍不自动进行性能搜索，严格 FP32 数值门不变。

结论保持 **NEED MORE EVIDENCE**。

后续头文件包 `out-proj-rocblas-headers-20261101T095117Z.tar.gz` 已回传，SHA256 `8ea57ceb5a57811f5bd5074f621dfb103f67cd967bd43c0f04cd11a1689f05b3`。该包完整保留在本目录，确认 beta.h 的 25 参数 `rocblas_gemm_ex_get_solutions` 声明、枚举定义及其数量/列表两阶段查询语义。

已准备 `solution_inventory.cpp` + `enumerate_solutions.py`，以实际头文件编译独立小型 C ABI wrapper。只查询原 capture 的 24 组真实 input/weight，bias=None；column-major T,N,1536,M,1536、全 FP32、alpha=1/beta=0、ld=1536、C/D alias、flags_none、atomics_allowed、host scalars、当前 PyTorch stream。没有调用 rocblas_gemm_ex/sgemm，没有候选运行。索引列表最大 8192，单 case 两次查询，无候选遍历；编译上限90秒、query阶段软上限120秒，外部timeout总上限240秒+10秒强制终止宽限。枚举API可能做库初始化，query host 时间仅作成本观察，不是 GEMM 性能。

本地 Python 编译/help/diff 检查通过；本机 CPU-only，**尚未验证目标编译或 ABI 实际调用**。编译失败、接口失败或空解集均应原样回传，不猜 ABI、不进入性能搜索。

服务器在原 HIP 环境运行：

```bash
set -euo pipefail
cd /root/attention-out-proj-fp32
test "$(git branch --show-current)" = feat/attention-out-proj-fp32
test -z "$(git status --porcelain)"
git pull --ff-only origin feat/attention-out-proj-fp32
bash attention_out_proj_fp32/run_solution_inventory.sh
```

原 capture 目录若已移动，可将实际含 manifest.json/timing 的 run 路径作为 shell 脚本第一个参数。成功或失败均生成 `progen2-contest/shape-inventory-*.tar.gz`。该包只含索引、日志和 wrapper，不重复拷贝大型 tensor。枚举成功也仅代表 P0 能力通过，整体仍 NEED MORE EVIDENCE。
