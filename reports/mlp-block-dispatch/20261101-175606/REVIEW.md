# Block-local MLP dispatch 完整Token数值验收

**TOKEN_PASS。允许建议进入正式24场景Gate2；本轮没有执行Gate2、Benchmark、Profiler或分支合并。** A=`qk_joint_rope`，C=`mlp_block_dispatch`。四负载逐样本逐Token全部相同，A/C各自与公开参考也完全一致，没有数值差异位置。

## 运行身份与证据

- 分支 `feat/mlp-block-dispatch`，运行HEAD `8d883c734208b5ee6d1bace71e6a5d7f3f0d2f0b`。
- 冻结计算候选仍为 `3c7075a5b47bc36589a976184143451ef9bb2f6c`；本轮记录的60项相关文件与冻结提交Git blob逐字节哈希一致。没有改变native solution、分派、GELU、RoPE、Attention、Residual、baseline、公开输入或Benchmark计时逻辑。
- 原始包 `data/20261101-175606.raw-results.tar.gz`，SHA256 **`ebf5f398fa503baaac1278b45ff3e6a88a98b55e1838cd07412f0ee21462b6ed`**。本目录 `artifacts/20261101-175606.raw-results.tar.gz` 为逐字节副本，包含原始输出、日志、配置、身份、环境与路由；未改写原包。
- 原运行目录 `results/mlp-dispatch-tokens/20261101-175606`。200项源码哈希与运行HEAD对应Git blob一致；27个证据文件哈希通过；运行前后identity相同，两个已知根目录未跟踪归档保持原条目。
- 原只读复核工具在本机重算TOKEN_PASS；与包内report.json及服务端offline-review.json全部一致，无错误项。
- 两侧均为Python3.10.16、Torch2.4.1、HIP6.1.25065、BW/gfx936，FP32、TF32=false、matmul=highest；TunableOp enabled/tuning=false。A/C实际config、参数schema、Attention/generate/reset代码、tokenizer、权重资产及加载BLAS/HIP库路径/哈希相同。
- 权重SHA256 `545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2`；config SHA256 `47b1053ce3bcf31e58566330b07c6cae8c75a9e532cae68a695d7126cc61d9c8`；tokenizer SHA256 `e56176ef2390f7a0ec29930aaa41983406085e026cb6f99f8a6e180b3b3a56bc`。这些来自服务器对实际加载路径的记录，本地未重新加载权重。
- A/C模型均为27层、hidden1536、16 heads，764803616个FP32参数。最终metadata仅有team_name及候选MLP dispatch字段差异，C安装数为27。初始化期间父类打印dispatch=0发生在安装之前，不代替最终runtime和实际入口证据。

## 四负载完整生成

两侧独立进程、相同正式prefix与encoded Token ID、相同最大生成长度。初始化及每次生成前均设种子20261101；原生成仍为20种canonical氨基酸上的greedy argmax。先无路由观察器生成，原输出字符串与对应canonical Token ID均保存；无BPE重新分词或数值容差放宽。

|负载|A/C same/total|A/公开参考|C/公开参考|一致率|
|---|---:|---:|---:|---:|
|B1/P32/G256|256/256|256/256|256/256|100%|
|B8/P32/G256|2048/2048|2048/2048|2048/2048|100%|
|B4/P32/G512|2048/2048|2048/2048|2048/2048|100%|
|B4/P512/G64|256/256|256/256|256/256|100%|
|全局|**4608/4608**|**4608/4608**|**4608/4608**|**100%**|

差异列表为空，first_difference=null。计数表示A/C配对比较的位置数，不因两侧输出或后续路由重放而重复扩大分母。此验收证明本轮四个正式输入的完整输出Token相同，不证明logits逐bit相同、全部未知输入等价或正式性能提升。

## 全序列实际路由核查

每侧另外进行了四负载完整路由观察生成：真实block layer_past识别阶段，原Linear入口记录ATen，C的实际bound LinearPlan.forward方法入口记录native。观察时原decode代码对象、其余闭包和算术保留，调用原native方法，结束后恢复；主Token输出无观察器。

每负载、每层prefill的fc_in/fc_out各一次原ATen。A decode全部走ATen，C decode全部走native；27层完整覆盖，C无意外ATen fallback。下表合计两个Linear角色，decode对应G−1个步骤：

|负载|每侧prefill ATen调用|A decode ATen调用|C decode native调用|C decode ATen调用|
|---|---:|---:|---:|---:|
|B1/P32/G256|54|13770|13770|0|
|B8/P32/G256|54|13770|13770|0|
|B4/P32/G512|54|27594|27594|0|
|B4/P512/G64|54|3402|3402|0|
|合计|216|58536|58536|0|

两侧各432条分层路由记录均通过预期覆盖/次数/M核对。A与C各自四次观察生成输出均逐Token等于各自无观察器输出，没有因观察造成的Token变化。该证据是实际Python/native入口核查，未采集设备kernel trace，不宣称证明rocBLAS内部kernel选择或执行时长。

## 结论与范围

本轮满足完整Token数值及路由门槛：**TOKEN_PASS，allow_gate2=true**。建议下一轮另行开展正式24场景Gate2；未自动启动。此前局部block性能结果仍指向同一候选，但本轮没有计时成绩，不把Token通过解释为完整模型加速或可合并。

原始日志A.log/C.log各有四条FULL_TOKENS和四条ROUTE_OBSERVATION，A/C状态均COMPLETED。现有Transformers未来接口与Memory Efficient Attention缺失警告未导致本轮失败；没有为消除警告更改环境或模型。实际路径保持Math SDPA。

派生结果为 `recomputed-report.json`、`loads.csv`、`audit.json`；原始包完整存档于artifacts。此次只归档证据与判定，没有修改候选实现、历史证据、计时/容差、integration/main或执行后续实验。
