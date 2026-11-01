# 正式数值门前静态审核（v2）

范围：只补工具和证据协议；未修改 Prefill、MLP、残差、集成入口、公开测试或精度设置。原生 Kernel 保持0f34bb9版本，SHA256 `7a3172d61d6da95e4e5f5e87c4ff59cc41d6adf596457cf1b23c01dcc9f384b8`。本轮尚未执行DCU。

## 1. 独立单位与样本冻结

独立单位明确为 `(M, variant)`，共有六组。`frozen_protocol.json`保存实际12个文件及哈希和映射；本地从完整原始capture重新读取12个文件，哈希逐项相符。M1=load1，M8=load2，M4=load3+load4，每个负载固定层0/13/26。三次完整逐位通过是该组候选的必要条件，不把其他M的结果套入，也不因另一组失败而修改其样本集合。

## 2. Kernel静态核对

两个variant分别是64 lanes×4 rows和256 lanes×1 row，block均为256线程，grid分别384和1536。n=blockIdx.x*Rows+row，恰好覆盖[0,1535]一次，因此仅在冻结launch形状下无需额外边界分支。y[m*1536+n]恰好覆盖M×1536。
K循环k=lane; k<1536; k+=Lanes，64/256均整除1536，每行恰好覆盖所有K一次。输入x[m*1536+k]符合连续[M,1,1536]，weight[n*1536+k]符合连续[1536,1536]。每个k的weight在源码中加载一次，复用于该线程全部M个FP32累加器；没有转置/pack/cast。编译器最终加载指令和缓存命中未作反汇编/Profiler验证，不把源码复用当硬件收益。
shared partial[M][256]每个元素先写再同步；归约step只访问同一row内threadIdx.x+step，最大255，无跨row累加；所有线程执行所有barrier。M固定实例化1/4/8，最多8192 bytes shared。无atomics，acc从0开始，fmaf与树加法顺序冻结，未承诺与rocBLAS归约顺序相同。
编译选项冻结为 `-O2 -std=c++17 -shared -fPIC`，无fast-math/低精度选项；记录完整命令、编译器版本。实际架构选择依赖当前hipcc默认，记录实际设备和环境，不自行增加架构或数学选项。

## 3. 诊断字段

每个保存的output记录finite、int32位差元素数、max_abs、max_rel、max_ulp。ULP在float32位模式转int64后作单调整数映射：负数0x80000000-magnitude，非负0x80000000+bits，取最大整数距离。+0/-0的ULP为0但仍记位差并失败；跨符号按该映射计距离。出现NaN/Inf时finite=false，误差最大值为null，不能以ULP诊断豁免逐位失败。参考与观察完整保存，可CPU重算。

## 4. 参考与候选独立判定

variant=-1参考重复控制和两个候选分别与同一份固定reference比较，任一路首次数值失败仅停止该路该样本的剩余重复，不跳过候选、不换reference。groups分别报告reference_control和candidate_numerical的passed/failed/incomplete。
candidate_numerical失败不会改写reference状态；reference失败也不把候选自动判失败。正式survivor要求完整结束、该候选全部三次通过且同M的reference重复控制全部通过。参考不稳定时仍可观察候选独立结果，但阻止晋级。无容差，不修改现有FP32精度设置。

## 5. 身份绑定

执行前核对manifest、sample_inventory和全部12个tensor文件SHA256与冻结值，绑定capture提交；运行要求干净HEAD，记录运行HEAD、protocol/runner/support/kernel源码哈希、二进制哈希、完整编译命令/选项、hipcc版本、Torch/HIP/设备及有关环境变量。输入文件哈希是序列化capture文件身份，不冒充单独tensor内容哈希。源码和环境写入报告，部分产物也保存。

## 6. 超时、终止与失败归档

worker原子替换report.json，编译前和每次观察后保存。编译90秒、数值120秒软预算；supervisor新建worker POSIX session/process group，包含hipcc后代，300秒硬超时后TERM组、10秒宽限后KILL组；worker正常退出后也清理残余编译后代。超时/中断清空有效晋级条件，process.json的reviewable_complete优先于部分report。
worker状态区分preflight_failed、compile_failed、execution_failed、timeout、numerical_failed、reference_unstable、numerical_passed_pending_review；supervisor另外记录hard_timeout/interrupted/missing_report等。数值失败可退出0（表示协议执行完），必须结合status/groups理解。
supervisor在可处理异常/TERM/INT下归档部分证据；SIGKILL、宿主停机、磁盘故障无法保证归档。缺包/不完整永远不算通过。没有自动重试。POSIX真实进程树清理尚未在本机Windows实测，已作静态检查及模拟信号序列测试；服务器执行仍需看process.json。

## 7. 计时解释与三种对照（仅保留设计，执行已锁定）

本轮删除可执行性能路径，`--timing`直接拒绝。以后须另行批准并审核实现，不能仅用survivor自动开启。

|对照|分配条件|同步条件与解释|
|---|---|---|
|F.linear|输出在调用内由ATen分配；输入/权重预先加载|每样本前设备同步，输出保留至测量后再释放|
|native|y预分配在区间外；调用内ctypes+HIP launch，无输出分配|同一当前PyTorch stream；相同前置同步、结束event同步|
|torch.mm(out=)|输出及输入/权重视图预先创建；API内部workspace未知|同样的同步；必须单独通过数值控制，不能假设与F.linear位同|

Host call只包API调用，含Python/ATen或ctypes提交；同步wall包含end-event提交/等待，排除前置同步；HIP Event是同一stream上start到end的时间跨度，start已执行但Host尚未提交Kernel时可能包含设备空闲气泡，不能称纯Kernel净时长，也不能视为Host调用时间。三者不相加。若未来测kernel净时间，须另用可靠关联Profiler验证。预分配对照不代表模型完整调用收益；未进行任何本轮性能采集。

## 本地检查与结论

Python语法、CLI、冻结源码/编译选项、K/输出索引覆盖、ULP邻值/符号零/非有限诊断、参考与候选判定隔离、重复/缺失/未完成组及模拟进程组TERM→KILL检查通过。原历史42次输出包仍可用审核器复算。没有模拟HIP编译、设备结果或POSIX真实杀进程验收。
静态审核通过，可按用户授权在服务器执行一次正式数值门；性能未获批准。原历史两个候选失败结论保留，本次补协议不改变该结论或自动扩大搜索。
