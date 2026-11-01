# FP32 双 Add：独立最小实验

**当前版本已停止扩大实验：NO-GO。** real-input.VH7Vr1真实数值/Kernel消除通过，但同步host调用约慢2.34倍。下面命令作为历史复现资料保留，不建议继续运行或集成；详见reports/fp32-residual-layernorm/real_input_VH7Vr1_review.md。

用户已确认进入实现与验证脚本准备阶段。本目录不被任何集成入口导入，不替换 Block.forward，不改 Attention、QKV、MLP GEMM 或 LayerNorm。已获得目标 DCU 编译产物和单个真实输入的逐位通过证据；合成NaN输入仍有严格位差异，尚无加速成绩。当前候选 **NO-GO for timing**，详见 reports/fp32-residual-layernorm/diagnostic_9THfbp_review.md。

## 实验内容

`kernel.py` 先执行 FP32 `t=a+m`，再执行 FP32 `y=t+x`，只输出新分配的 y。固定 BLOCK=256、num_warps=4，不做 autotune。使用已有 RoPE 实验在目标环境采用的编译选项：禁止 FP fusion、flush denorm 和指令重排。这些选项不能代替目标编译检查。输入限定 HIP、FP32、连续、相同设备/形状、非空 `[B,S,1536]`，禁止梯度；非零 storage_offset 可接受，Tensor 指针已指向该 view 起点。非连续输入明确报错，不静默复制或回退。

`run.py capture` 加载实际 qkv_fp32_optimized 集成路径，使用公开 B1/P32 输入正常贪心生成2步。只在 Block0 第二次调用保存 x、Attention返回a、MLP返回m和原Block输出y。Hook内没有CPU拷贝、同步或候选调用；采集仍会扰动运行，不能作为计时成绩。随后移除Hook，核对2个参考Token和live y的逐位重建，再保存原始Tensor storage（包含stride、offset及共享关系）。两步Token通过不是完整256步验收。

采集结果记录源码/模型/Tokenizer哈希、实际加载Block源码、27层安装身份、Torch/HIP/Triton版本与构建配置、GPU属性及相关环境变量。模型文件哈希在计时外完成。采集文件可能序列化底层较大storage，不能只按1536个元素预估文件大小。

`run.py replay` 验证来源/环境和capture.pt哈希，再用torch.load映射原storage到DCU；严格检查shape/stride/offset/storage_bytes。新分配地址可能不同，指针对齐余数单独记录，不声称复现原分配地址。

回放先检查原参考可重复、live anchor、候选输出，以及相消、denormal、signed zero、溢出、Inf/NaN边界输入。bitwise按int32位模式比较，allclose、有限值ULP、绝对/相对误差及非有限计数分别报告；NaN payload不同也会阻止计时。ULP只用于有限值，+0/-0位模式不同且距离1。

保存实际编译metadata、LLVM IR、AMDGPU ISA和二进制。保守静态门要求恰好两个有依赖的scalar或单元素向量FP32 fadd、至少两个机器FP32 Add，且无relaxed-add/FP64 Add并确认编译选项。若编译器合法向量化导致门拒绝，保留产物人工审查，不自动放宽。仍须人工核对寄存器依赖、输入角色和denorm模式；计数与正则不是形式化等价证明。任何数值/静态门失败均停止，不进入计时。

## 服务器步骤（由用户执行）

不要与其他 DCU 实验并行。以下 git switch/pull 遇到工作区冲突就停止，先处理真实状态，不用reset/stash覆盖。

```bash
set -euo pipefail
cd /root/progen2-contest
git status --short --branch
git branch --show-current
git diff --exit-code
git diff --cached --exit-code
git fetch origin feat/fp32-residual-layernorm
git switch feat/fp32-residual-layernorm
git pull --ff-only origin feat/fp32-residual-layernorm
git rev-parse HEAD
ls -lh residual_add_experiment/{kernel.py,run.py,review.py,check_offline.py}
python residual_add_experiment/check_offline.py

export PROGEN_ATTENTION_BACKEND=sdpa-math
export PROGEN_QKV_LAYOUT=native
export PROGEN_QKV_GROUPED=1
export PROGEN_MLP_VARIANT=custom-gelu
export PROGEN_MLP_DTYPE=float32

# mktemp创建唯一父目录；子目录由脚本创建，禁止复用旧结果。
mkdir -p data/residual-add
run_dir=$(mktemp -d data/residual-add/session.XXXXXX)
printf '%s\n' "$run_dir" > "$run_dir/run-path.txt"
python residual_add_experiment/run.py capture --out "$run_dir/capture" \
  > "$run_dir/capture.log" 2>&1
python residual_add_experiment/run.py replay --capture "$run_dir/capture" \
  --out "$run_dir/replay" --warmup 20 --blocks 5 --iterations 100 \
  > "$run_dir/replay.log" 2>&1
python residual_add_experiment/review.py --capture "$run_dir/capture" \
  --replay "$run_dir/replay" --out "$run_dir/offline-review.json"
tar -czf "$run_dir.tar.gz" "$run_dir"
printf 'RESULT_ARCHIVE=%s.tar.gz\n' "$run_dir"
```

若capture/replay失败，先阅读对应日志和result.json，保留失败目录；不要复用该目录重跑。可单独执行 `tar -czf <原run_dir>.tar.gz <原run_dir>` 打包失败证据。回传本轮完整原包，尤其 compiled、两份Trace和原始samples；不要只回传摘要。正常流程不会强制参考Token历史。

## 计时口径与判断

所有编译/预热/检查均在计时外。默认5个同进程ABBA区块，各阶段100次：A为两次原生Add、B为候选调用，均包含各自Tensor分配。分别记录排队调用的stream-event跨度和每次调用后同步的host墙钟时间；event跨度可能包含host供给气泡，不是纯Kernel累计。同步host指标包含同步成本，也不是模型端到端速度。A1/B1/B2/A2全部样本保留，不挑最快值。同进程区块不能当作独立进程重复。

计时后单独采集每种调用一次的CPU+DCU Trace，启用内存事件；要求实际Kernel数A=2、B=1。仅Kernel数通过不能证明HBM节省，分配字节仍需检查raw memory事件。再核对输出及输入未被修改。

`review.py` 仅依赖标准库，可在本地对回传目录复核完成状态、哈希、位一致、Kernel数及ABBA完整性，输出每区块B/A及中位比值；不自动宣布GO，也不更新原result.json。若差异在噪声内、候选更慢、目标编译或位一致失败，应先停下分析。通过这个最小shape之后才考虑B8、prefill、偏移/对齐覆盖和四负载完整生成，不在本轮自动扩展或集成。

本地 `check_offline.py` 是CPU工具测试，覆盖真实Kernel函数体的计算顺序/尾部mask、采集调用选择与Hook清理、位模式/ULP、序列化stride/offset/alias以及静态门拒绝重结合。它不导入Triton、不编译Kernel，不能冒充DCU验收。


## 非有限值诊断（session.URElbB之后）

实际原包LLVM为<1 x float> Add，旧scalar匹配误拒绝，已修正识别。但edge_0的118个非有限位差异仍阻止计时。下一步只运行diagnose，无需模型或新capture：

```bash
set -euo pipefail
cd /root/progen2-contest
git status --short --branch
git branch --show-current
git pull --ff-only origin feat/fp32-residual-layernorm
git log -1 --oneline
ls -lh residual_add_experiment/{run.py,common.py}
python residual_add_experiment/check_offline.py
mkdir -p data/residual-add
diag_parent=$(mktemp -d data/residual-add/diagnostic.XXXXXX)
python residual_add_experiment/run.py diagnose --out "$diag_parent/result" > "$diag_parent/diagnose.log" 2>&1
tar -czf "$diag_parent.tar.gz" "$diag_parent"
printf 'DIAGNOSTIC_ARCHIVE=%s.tar.gz\n' "$diag_parent"
```

回传该新诊断原包。diagnose不做计时，不宣告GO；严格逐位验收规则未变。旧session目录及失败状态保留。


## 最新诊断结论

diagnostic.9THfbp的编译门全部通过；edge_0仍有118个NaN对位差异，保存的16条实例只差NaN符号位。此项未被豁免。不要再运行相同capture/replay/diagnose来重复已知失败，也不进入计时。下一项应先建立原生Add的NaN传播规则；本轮仅归档和解释回传证据。


## 原生Add NaN传播矩阵

新入口 `nan-propagation`，不更改Kernel、不加载模型、不计时。16种位模式含正负零、正负1、正负最小subnormal、正负Inf，以及正负/两种payload的quiet和signaling NaN。全部16^3=4096个(a,m,x)组合按1536切成三个固定shape=[1,1,1536]批次，末批补零不计入统计。通过int32构造后bitcast，避免Python float转换提前quiet signaling NaN。

每case记录输入、native_t=a+m、native_y=t+x、交换第一Add操作数后的t和y、交换最后Add操作数后的y，以及原候选y。所有中间值按十六进制位模式保存到matrix.json，每批后写盘；默认重复3次，要求每条路径自身位模式可重复且输入未变。额外Identity Trace只记录两次原生Add和一次候选调用，不做性能解读。源码、环境、编译产物及矩阵哈希均保存。内存Tensor的保存和CPU拷贝发生在采集工具中，不是原模型正常路径。

row中的first_add_nan_source/final_add_nan_source只表示输出位模式是否匹配quiet后某个输入NaN，left+right表示无法区分，neither包括无NaN输入等情形；这些分类不是对完整IEEE输入空间传播机制的证明。交换操作数仅作为诊断对照，绝不替换原参考或候选。

以下用子shell运行，出错时不会退出当前交互SSH shell。先确认服务器工作区无其他活跃实验；若分支不符会停止，不自动合并到当前其他实验分支。

```bash
bash <<'BASH'
set -euo pipefail
cd /root/progen2-contest
git status --short --branch
git branch --show-current
if [ "$(git branch --show-current)" != feat/fp32-residual-layernorm ]; then
  echo '请先确认工作区空闲，再切换至 feat/fp32-residual-layernorm。'
  exit 1
fi
git pull --ff-only origin feat/fp32-residual-layernorm
git log -1 --oneline
ls -lh residual_add_experiment/{run.py,nan_probe.py}
python residual_add_experiment/check_offline.py
mkdir -p data/residual-add
probe_parent=$(mktemp -d data/residual-add/nan-propagation.XXXXXX)
status=0
python residual_add_experiment/run.py nan-propagation --out "$probe_parent/result" --repeats 3 > "$probe_parent/probe.log" 2>&1 || status=$?
tar -czf "$probe_parent.tar.gz" "$probe_parent"
printf 'PROBE_ARCHIVE=%s.tar.gz\n' "$probe_parent"
if [ "$status" -ne 0 ]; then tail -n 60 "$probe_parent/probe.log"; fi
exit "$status"
BASH
```

回传此次原包。diagnostic completed仅表示矩阵观察完成；候选即使某些对照相符也不自动进入计时，需先审查原生传播规则。此矩阵不代替真实输入、不同对齐/shape与完整Token验收。


最新回传矩阵nan-propagation.hQ4K4b已离线复核，原包和报告在reports/fp32-residual-layernorm。1552组NaN位差异，当前Kernel仍NO-GO for timing，不需重复运行同一矩阵。离线重算工具analyze_nan_probe.py不导入Torch。下一候选修正方案已记录，尚未实施。


## nan-right：隔离NaN传播修正版

`--variant nan-right`仅开放于diagnose和nan-propagation。默认original保持原失败对照，replay/集成仍不启用修正版，避免跳过矩阵直接计时。

每次先执行FP32 Add；若右输入位模式满足(abs_bits > 0x7f800000)，则选择该右输入的位模式并设置quiet位0x00400000。m和x分别处理，payload与sign不硬编码。不为有限输入添加浮点运算或改动中间舍入；仍引入整数检测/选择和寄存器开销，目标性能未知。左输入单独NaN及Inf相消新生NaN沿用原Add结果，须由目标测试验证。

新编译门保留严格两次FP32 Add和通用检查，并要求两者经只含select/bitcast的SSA依赖连接，最终选择结果进入store；额外要求NaN无符号比较、quiet位OR和选择指令证据。不删除失败样例，不将NaN相等替代位相等。该静态门仍不是形式化证明，实际编译器若产生未识别形式将保留产物并拒绝通过，需人工审查。

CPU运行实际新Kernel AST（含uint32 bitcast/where模拟）与已归档4096组目标原生输出逐位一致；这不验证DCU编译器。13项本地检查通过，包括依赖断开反例被拒绝。下一步只跑矩阵+原三组edge，记录variant和编译产物，不计时、不加载模型：

```bash
bash <<'BASH'
set -euo pipefail
cd /root/progen2-contest
git status --short --branch
git branch --show-current
if [ "$(git branch --show-current)" != feat/fp32-residual-layernorm ]; then
  echo '请先确认工作区空闲并切换至 feat/fp32-residual-layernorm。'
  exit 1
fi
git pull --ff-only origin feat/fp32-residual-layernorm
git log -1 --oneline
ls -lh residual_add_experiment/{kernel.py,run.py,nan_probe.py}
python residual_add_experiment/check_offline.py
mkdir -p data/residual-add
fixed_parent=$(mktemp -d data/residual-add/nan-right.XXXXXX)
status=0
python residual_add_experiment/run.py nan-propagation --variant nan-right   --out "$fixed_parent/result" --repeats 3 > "$fixed_parent/probe.log" 2>&1 || status=$?
tar -czf "$fixed_parent.tar.gz" "$fixed_parent"
printf 'FIXED_PROBE_ARCHIVE=%s.tar.gz\n' "$fixed_parent"
if [ "$status" -ne 0 ]; then tail -n 60 "$fixed_parent/probe.log"; fi
exit "$status"
BASH
```

回传nan-right原包。即使矩阵与edge全部通过，仍需其他payload/随机位模式、真实输入与不同shape等后续验收；本轮不自动进入计时或宣布GO。


最新nan-right.ANvHcx已回传：矩阵4096组和3组edge零位差异。原依赖门误拒绝<1 x float>的lane0 extractelement/insertelement，已用真实产物离线重评通过，14项CPU检查通过；原包判定不回写。此项不需要服务器重跑。仍未做扩展数值、真实输入或性能验收，状态NEED MORE EVIDENCE。详见reports/fp32-residual-layernorm/nan_right_ANvHcx_review.md。


## 扩展数值验证（不计时）

`extended`固定使用nan-right，不启用模型或replay计时。共60组：3个shape `[1,1,1536]`、`[8,1,1536]`、`[1,32,1536]` ×4个输入族 ×5组(a,m,x)的元素offset：`(0,0,0)`、`(1,1,1)`、`(1,2,3)`、`(3,5,7)`、`(4,8,12)`。

输入族为随机32位模式、排除Inf/NaN的有限位模式、随机正负payload/quiet-signaling NaN，以及零/subnormal/normal边界/最大有限值/Inf/NaN/相消的极值组合。整数构造后bitcast；CPU generator种子默认20261101，每shape/输入族派生不同种子，同数据复用于不同offset。有限随机样例不证明整个FP32空间等价。

每个offset是实际storage_offset，记录设备指针模256与stride。各输入使用独立连续storage，前后加整数canary；保存前后完整storage比较检查，而非只比较逻辑view。只覆盖连续带偏移输入，不覆盖非连续/负stride或共享storage别名；不支持的非连续输入仍明确拒绝。

每组保存inputs.pt（原storage与offset）、outputs.pt（原生t、y和候选y的int32位模式）、case.json及独立编译产物。初次加两次重复共3次观察；每个候选输出必须与原生y逐位相同，重复路径自身也必须稳定。所有case通过后才记录整体完成；失败会保留该case与之前case的文件并停止，不跳过失败case。没有自动重试或成绩择优。

输出文件约数十MB，具体以实际序列化storage为准。保留全部原包，避免只上传日志截图。每组编译门独立检查不同shape/对齐特化；若门失败，必须审查实际IR，不能因为旧shape通过而豁免。

```bash
bash <<'BASH'
set -euo pipefail
cd /root/progen2-contest
git status --short --branch
git branch --show-current
if [ "$(git branch --show-current)" != feat/fp32-residual-layernorm ]; then
  echo '请先确认工作区空闲并切换至 feat/fp32-residual-layernorm。'
  exit 1
fi
git pull --ff-only origin feat/fp32-residual-layernorm
git log -1 --oneline
ls -lh residual_add_experiment/{run.py,extended_check.py,review_extended.py}
python residual_add_experiment/check_offline.py
mkdir -p data/residual-add
extended_parent=$(mktemp -d data/residual-add/extended.XXXXXX)
status=0
python residual_add_experiment/run.py extended --out "$extended_parent/result" --repeats 3 --seed 20261101   > "$extended_parent/extended.log" 2>&1 || status=$?
tar -czf "$extended_parent.tar.gz" "$extended_parent"
printf 'EXTENDED_ARCHIVE=%s.tar.gz\n' "$extended_parent"
if [ "$status" -ne 0 ]; then tail -n 60 "$extended_parent/extended.log"; fi
exit "$status"
BASH
```

下载此次extended原包后回传。`review_extended.py --archive <原包> --out <新的复核.json>`在CPU上检查源码/文件哈希、60组覆盖、重复性、原包记录的编译门、offset/stride/canary和完整Tensor位模式；还检查原输入族性质、跨offset数据相同，以及seed在相同Torch版本上的重建一致性；跨版本重建差异单独记录，不替代原始Tensor位模式证据。它需要CPU PyTorch来读取可信本工具生成的torch文件，不访问GPU。未完成或失败原包不能被当作通过；失败原包应先读取result.json及extended.log定位。

本地16项CPU工具检查通过，含输入族/信号NaN位保留/真实offset/canary检查，以及失败原包拒收。尚未运行新的目标扩展实验。即便60组通过，仍是局部合成数值证据，真实输入复核、微计时、四负载完整Token和端到端收益均待后续阶段。


最新扩展原包extended.vI9djg全部60组通过且CPU完整位模式复核通过；跨Torch版本seed差异已在报告中单列。无需重跑扩展验证。下一步有限GO仅为nan-right真实Block0输入与微计时工具准备，旧replay仍默认original，不能当作修正版成绩。报告见reports/fp32-residual-layernorm/extended_vI9djg_review.md。


## nan-right真实Block0输入与微计时

replay现在显式支持`--variant nan-right`，默认仍为original。nan-right强制提供`--extended-evidence`：启动回放前，CPU完整复核60组原包，再核对原包测试的Kernel源码哈希与当前Kernel完全相同，并要求Torch/HIP/Triton/device名称/build一致。曾通过扩展验证不允许覆盖之后的Kernel修改。MLP等模型相关PROGEN设置由同次capture/replay完整身份校验，不作为纯合成原包的环境等价依据。

需在本次新提交下重新capture；旧capture与新的runner等源码哈希不同，不能修改旧manifest来绕过检查。仍只使用公开B1/P32输入正常生成2步，抓Block0首decode的a/m/x/live y；不会把nan-right安装进模型。回放与正常模型的Attention/QKV/MLP GEMM/LN保持独立。

回放先验证真实位一致、参考重复、原3组edge和当前目标编译产物；全部通过才开始默认5个同进程ABBA区块（每阶段100次），预热每路径20次。保存每个区块A1/B1/B2/A2的全部同步host样本、stream-event跨度及阶段UTC时间。候选调用包含包装/输入检查/分配成本，参考包含两个Add与临时Tensor分配，不剔除对候选不利的实际成本。

stream-event跨度可能包含host供给气泡，同步host时间包含同步；两者不可相加，不是全模型端到端速度。计时后单独Profiler采集一次A/B，要求实际Kernel数2→1，并记录单次诊断Kernel累计时长，它不能与未采集计时混称同一口径。再检查原生参考、候选及输入未变。

保存output_bits.pt（真实原生与候选的int32位模式）和哈希。review.py对nan-right需要CPU Torch来独立核验扩展原包、真实输出位模式与原capture live y，不再只依赖numeric布尔摘要；支持旧original结果的标准库审查路径。review还拒绝variant混用、缺少证据、计时区块/样本数不完整；输出各区块B/A和host均值/中位/离散程度，不自动宣告性能GO。

下列命令用子shell运行；与其他DCU任务错开。不要重新跑扩展验证，直接引用已归档原包：

```bash
bash <<'BASH'
set -euo pipefail
cd /root/progen2-contest
git status --short --branch
git branch --show-current
if [ "$(git branch --show-current)" != feat/fp32-residual-layernorm ]; then
  echo '请先确认工作区空闲并切换至 feat/fp32-residual-layernorm。'
  exit 1
fi
git pull --ff-only origin feat/fp32-residual-layernorm
git log -1 --oneline
ls -lh residual_add_experiment/{run.py,replay_evidence.py,review.py}
evidence=reports/fp32-residual-layernorm/artifacts/extended.vI9djg.tar.gz
ls -lh "$evidence"
python residual_add_experiment/check_offline.py
export PROGEN_ATTENTION_BACKEND=sdpa-math
export PROGEN_QKV_LAYOUT=native
export PROGEN_QKV_GROUPED=1
export PROGEN_MLP_VARIANT=custom-gelu
export PROGEN_MLP_DTYPE=float32
mkdir -p data/residual-add
real_parent=$(mktemp -d data/residual-add/real-input.XXXXXX)
status=0
python residual_add_experiment/run.py capture --out "$real_parent/capture" > "$real_parent/capture.log" 2>&1 || status=$?
if [ "$status" -eq 0 ]; then
  python residual_add_experiment/run.py replay --variant nan-right --extended-evidence "$evidence"     --capture "$real_parent/capture" --out "$real_parent/replay" --warmup 20 --blocks 5 --iterations 100     > "$real_parent/replay.log" 2>&1 || status=$?
fi
if [ "$status" -eq 0 ]; then
  python residual_add_experiment/review.py --capture "$real_parent/capture" --replay "$real_parent/replay"     --extended-evidence "$evidence" --out "$real_parent/offline-review.json" > "$real_parent/review.log" 2>&1 || status=$?
fi
tar -czf "$real_parent.tar.gz" "$real_parent"
printf 'REAL_INPUT_ARCHIVE=%s.tar.gz\n' "$real_parent"
if [ "$status" -ne 0 ]; then
  tail -n 60 "$real_parent/capture.log" "$real_parent/replay.log" "$real_parent/review.log" 2>/dev/null || true
fi
exit "$status"
BASH
```

无论通过或失败，都回传此次real-input原包。微计时只回答这个真实shape的局部成本：若不快或波动太大就停止，不外推全模型；通过后另议B8/prefill及完整Token/端到端验证，不自动修改集成入口或merge。本地19项CPU工具检查通过，完整扩展原包与当前Kernel的证据关联也已CPU实测通过；尚未运行新的真实候选回放/微计时。
