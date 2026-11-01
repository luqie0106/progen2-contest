# M=8 原始微基准审核

结论：**NEED MORE EVIDENCE**。当前有单会话、小幅的调用路径耗时下降，但没有发现不同于Default、稳定更快的native GEMM kernel，也没有真实模型净收益证据。不能称为优化成功。

## 原包与完整性

原包 `m8-micro-20261101T101958Z.tar.gz` SHA256 `153b86e59acffcca7d1e736528ea4b49972d08a5760e039858bedb6aff4eba6a`，完整包随本目录归档。运行提交 `bbdd2fd2ae6bfe9e5034685502f807e3892089aa`，两进程均completed_micro_only/退出0、记录干净工作区、Torch2.4.1/HIP6.1.25065、CPU threads1、TF32=false/highest，native二进制SHA256与通过严格数值门的原件一致。

648条原始计时构成324对：三层×12重复×（8候选+Default/Default控制）。本地独立验证每个key/repeat/index/arm唯一且完整、时间有限且非负。两进程共54条fresh finite/bitwise标记全部通过；这些新增检查未保存成功输出，只能复核标记，不能声称又独立重算了54次输出；此前168次完整数值输出的独立复算仍保留。

## 成对调用时间

正gain表示Default wall减native wrapper wall（μs），候选已包含torch.empty_like输出分配和ctypes调用；event跨度有host气泡，不能解释为纯GPU时间。

|index|平均wall gain μs|诊断性95%区间 μs|Default wall中位数 μs|native wall中位数 μs|正向pair/36|
|---:|---:|---|---:|---:|---:|
|Default/Default|-0.708|[-3.054, 2.054]|67.046|69.731|17|
|8880|2.476|[0.511, 4.042]|70.045|67.021|30|
|8958|3.176|[2.576, 3.802]|70.546|67.225|35|
|9187|1.676|[0.353, 2.749]|70.040|67.405|29|
|9325|4.087|[3.171, 5.055]|70.581|67.091|36|
|9452|2.588|[1.520, 3.505]|70.306|67.330|32|
|9599|3.107|[2.594, 3.750]|70.475|67.240|35|
|9751|3.660|[2.278, 4.984]|70.691|67.265|32|
|13246|2.509|[2.013, 2.944]|70.400|67.350|34|

区间使用固定seed=20261101的10000次bootstrap，按repeat序号跨三层构成12个block；三个实际tensor固定，不把36对当成36次独立服务器复现。这是单会话诊断区间，未对8候选多重比较修正，也不代表模型/跨日CI。完整逐对差值及各层结果在m8_micro_audit.json，原始样本在包内。区间不跨0不等于已证实端到端收益。

9325在本会话36/36正向，均值约4.087μs；它是这8项中的事后观察，存在选择偏差，不能宣称普遍最快。Default/Default单对差值有约-10.3至+11.81μs的波动，个别候选也有反向pair；候选微小增益必须在实际调用边界和独立后续测量中复核。

## Kernel 证据

三个Trace各9个kernel（Default+8索引），总27个。全部使用**相同完整kernel符号、相同grid/block**，名称包含 `MT32x16x32 ... GSU1 ... WG16_8_1_WGM1`。Default三次27.36/27.68/27.52μs，候选26.56–27.68μs；均为单次Profiler观察，Default总在Trace第一个，不能把约1μs级时长变化当成新solution加速。

Trace日志有 `ROCTracer produced duplicate flow start` 警告。本次不依赖ac2g flow start或仅按External id找父级：每个GPU kernel通过correlation对应唯一HIP runtime launch，核对kernel/launch External id一致，再用同pid/tid、严格包含的唯一CPU M8 scope确认调用来源。27个kernel全部唯一关联，无需按GPU时间邻近猜测。native ctypes调用的External id域有与其他user scope数字碰撞的情况，直接按数字查user scope会错配；审核器明确避免该路径。

相同名字/launch参数不证明这些index的内部语义等价或被库忽略；当前只能说**没有观察到不同、更快的native kernel**。不能把小幅Python/ATen调用路径差异包装成solution kernel收益。

## 有预算上限的下一步

只做P2调用边界代理检查，**仍不接入真实模型**：

- A使用真实形状/权重的原生nn.Linear模块调用。
- B使用同样的nn.Module调用，含eval/nograd/bias/shape/dtype/contiguous/device检查，再分配输出并ctypes调用固定9325。
- 增加同样路由下的native GEMM_EX Default（index0）控制，先三次严格bitwise验证，再允许计时。index0按安装头文件语义为Default，不是新增搜索候选。
- 不改变M=1/4结论，不扩大152项搜索；三层12对重复，Default/Default控制和独立Trace。计时调用缩至216次，两个进程各限180秒。

目标是判定微基准的约3–4μs调用收益能否覆盖模块与保护分支，以及是否只是native Default路由效应。每次输出allocation照实计入；不把F.linear direct和nn.Module调用混成同一baseline。若小于噪声、区间跨0或无净收益，不继续复杂模型接入。即使通过，也仍需严格数值/短窗口Token门和独立真实模型A/B。

本地仅验证Python编译/help及Bash语法；P2代理未在目标运行。没有修改既有模型、baseline、public_test、benchmark或其他优化方向。

```bash
set -euo pipefail
cd /root/attention-out-proj-fp32
test "$(git branch --show-current)" = feat/attention-out-proj-fp32
test -z "$(git status --porcelain)"
git pull --ff-only origin feat/attention-out-proj-fp32
bash attention_out_proj_fp32/run_m8_routing.sh
```

成功/失败都生成 `progen2-contest/m8-routing-*.tar.gz`。原capture/数值目录仍使用确切原路径；如移动，用脚本参数1/2指定。整体保持NEED MORE EVIDENCE，无GO结论。
