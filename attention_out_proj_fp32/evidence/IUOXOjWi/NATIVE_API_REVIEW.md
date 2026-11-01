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
