# 实验环境与运行说明

本文为报告中“实验环境与运行说明”部分的正文素材。最终将内容放入
`submission/report.pdf` 或 `submission/report.docx`；本 Markdown 不作为作品 README 打包。

## 实验环境

测试使用 HCU 镜像 `jupyterlab-pytorch:2.4.1-ubuntu22.04-dtk25.04-py3.10-devel`，
采用单张 DCU，通过 HIP PyTorch 的 `cuda:0` 接口运行。

| 配置项目 | 实际配置 |
|---|---|
| 镜像系统 | Ubuntu 22.04 |
| DCU 设备 | BW，架构 `gfx936:sramecc+:xnack-` |
| Python | 3.10.16，测试所用解释器为 `/opt/conda/bin/python` |
| PyTorch | `2.4.1+das.opt2.dtk2504` |
| Triton | `3.0.0+das.opt4.dtk2504` |
| HIP | `6.1.25065` |
| DTK | 25.04，测试安装目录 `/opt/dtk-25.04` |
| HIP 编译器 | dcc `24.10.0-0`，Clang 15.0.0 |
| C++ 编译器 | GCC 11.4.0，Ubuntu 包版本 `11.4.0-1ubuntu1~22.04` |
| rocBLAS | `2.46.0.c2adc525-dirty`；实际加载 `librocblas.so.4.1` |
| Transformers | 4.46.3 |
| Tokenizers | 0.20.3 |
| Accelerate | 1.5.2 |
| NumPy | 1.24.3 |
| setuptools | 77.0.3 |
| Ninja | Python 分发包版本 1.11.1.3；测试时 `ninja --version` 输出 `1.11.1.git.kitware.jobserver-1` |

保留镜像中的厂商版 PyTorch、Triton、HIP/DTK 和 rocBLAS。
`submission/requirements.txt` 列出其余 Python 依赖及版本，不通过该文件替换厂商版框架。
上述镜像、软件包版本及实际构建产物路径已由 HCU 查询输出和构建日志确认。

## 环境准备与依赖安装

将作品的整个 `submission/` 目录放入官方题目包根目录。官方题目包提供
`run_public_test.sh`、`public_test.py`、固定测试数据，以及 `progen2/` 下的公共模型权重、
模型源码和 Tokenizer；这些公共资产无需重复打包。

以下命令使用本次测试服务器的题目包位置。复现时若题目包解压位置不同，
只需把第一行改成实际题目包根目录。

```bash
cd /root/progen2-contest
export PATH="/opt/conda/bin:$PATH"
export DEVICE=cuda:0
export MLP_NATIVE_DTK_ROOT=/opt/dtk-25.04
```

当前已验收环境具备上表中的依赖，无需重复安装。若复现环境缺少
`requirements.txt` 中的软件包，应在测试开始前执行：

```bash
python -m pip install -r submission/requirements.txt
```

依赖安装属于环境准备步骤，不在 `build.sh`、模型初始化或计时的 `generate()` 内执行。
离线复现时应提前提供相同版本软件包的本地安装源。

## 源码组织与编译构建

统一入口为 `submission/solution.py`，导出
`Solution(model_dir, tokenizer_path, device='cuda:0')`，提供
`generate(prefixes, max_new_tokens)` 方法。模型和 Tokenizer 的路径由测试器传入，
运行时不依赖个人服务器上的模型绝对路径。

内部推理源码位于 `submission/src/`。自定义 HIP GEMV 源码与加载逻辑位于
`src/hip_gemv/gemv.hip`、`src/hip_gemv/runtime.py`；原生 rocBLAS 扩展位于
`src/mlp_native/native.cpp`、`src/mlp_native/runtime.py`。自编写的 Triton 算子
随对应模块的 Python 源码一并提供。未修改的第三方框架由上述运行环境提供。

官方启动脚本在调用测试器前自动执行 `submission/build.sh`。该脚本检查依赖、
DCU 架构、HIP 编译器和 Ninja，并构建或加载原生扩展，记录实际加载的
HIP GEMV、原生扩展及 rocBLAS 的路径和 SHA-256。缓存不存在时从提交的源码编译；
缓存存在时加载对应产物。编译失败直接报错，不切换到其他计算实现。

HIP GEMV 的编译参数为：

```text
-O3 -std=c++17 -shared -fPIC -fno-fast-math --offload-arch=gfx936
```

Triton、Inductor 编译及 Graph 准备在初始化或规定预热阶段完成。
输入无关的准备不计入生成耗时；计时的 `generate()` 不安装依赖、下载文件或临时编译。
请求内候选匹配、生成、模型验证和状态回退均在实际生成过程中执行，不预存测试答案，
不跨请求复用输入相关结果或 KV。

## 程序运行

完成上述环境准备后，在官方题目包根目录执行：

```bash
bash run_public_test.sh submission
```

该命令自动先执行作品的 `build.sh`，随后加载 `Solution`，对四种规定负载分别执行
测试器规定的预热和计时，检查生成结果并保存原始 JSON。该命令只运行本队作品，
不执行 baseline 推理。无需单独调用项目中的实验脚本。

`BUILD_OK` 表示原生扩展构建/加载检查和入口导入检查通过；
`PUBLIC_INTERFACE_TEST_PASSED` 表示本轮四负载公开接口和参考结果检查通过。
初始化和编译准备耗时与四负载生成耗时分别记录。

本次 submission 分支可运行检查四负载全部 100%，耗时分别为
0.2288185421、0.7848731400、1.4009715491、0.1394791498 秒，合计 2.5541423811 秒。
该轮为交付可运行检查，不替换已指定的最终 `submission/evidence/` 四份原始记录。
最终作品原始记录合计 2.5324469970 秒；报告中的实验结果表应与最终 evidence 对应。
复核结果文件及日志来自各自完整轮次，不按负载拼接不同轮次的最好结果。

评审性能以各负载三轮完整测试耗时的算术平均值为准。
与 baseline 的耗时比仅用于说明优化效果，不作为竞赛性能评分。
