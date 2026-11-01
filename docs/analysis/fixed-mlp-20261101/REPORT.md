# 固定实际第0层MLP输入：离线复核

原始包SHA256：`1603dcf69674c1663fd31c647e1688f6f093c6483b8b7cbbc8c9896c75193301`。运行目录：`20261101T022653Z-detached-lx0bwdm4`；源码提交 `840567801bc25152129d51dc35d20afabc3c7351`。
设备BW，Torch 2.4.1，HIP 6.1.25065；原实验scope=attn、dtype=fp16。MLP真实参数类型见下表，不能用Attention配置误称MLP为FP16。

原始snapshot/replays重算检查通过；保存的输入和参数hash与metadata一致，参数前后hash相同。局部回放不使用KV Cache，不做性能计时。

## 原始输入与参数

实际MLP入口：`{'shape': [8, 1, 1536], 'stride': [1536, 1536, 1], 'storage_offset': 0, 'dtype': 'torch.float32', 'device': 'cuda:0', 'pointer_mod256': 0}`；内容SHA256 `6c973c55afd36b128db508862d76561939e39bf54b3aa3222c7b47334fc4479b`。
回放入口布局：`{'shape': [8, 1, 1536], 'stride': [1536, 1536, 1], 'storage_offset': 0, 'dtype': 'torch.float32', 'device': 'cuda:0', 'pointer_mod256': 0}`。布局/offset保留不代表原始内存地址或缓存状态相同。

|参数|shape|dtype|stride|storage offset|内容SHA256|
|---|---|---|---|---:|---|
|fc_in.weight|[6144, 1536]|torch.float32|[1536, 1]|0|3adfa1ddc25260b1540f34a087ee2e1be38659633fb723d80350483d7baba2b0|
|fc_in.bias|[6144]|torch.float32|[1]|0|c473d923c3dea1fcd1c6cf14c75975204f28bc99acc01ba88920ee537c90c0f4|
|fc_out.weight|[1536, 6144]|torch.float32|[6144, 1]|0|86282fa13c14f8697c74ce5e896263cd8ed0691d69e38ad2a10fba99e69b6029|
|fc_out.bias|[1536]|torch.float32|[1]|0|69bd48f6213b0b8b0e46869a75b384f045ca758febaa0138cb9ac767c7f1090b|

模块源码SHA256：`34fc2e84dae2d8558c0acc3bcbb0bcc7a7420cce885de6ddb780e3e57ecb5e10`；实际激活 `NewGELUActivation()`；float32_matmul_precision=highest。

## 各阶段重复输出

与首次不同的次数不包括首次自身；与live不同是另一指标。unique为整张量内容hash去重，不是变化概率。

|路径|阶段|次数|与首次不同|最大差|与live不同|唯一输出数|
|---|---|---:|---:|---:|---:|---:|
|pipeline|fc_in|20|0|0|0|1|
|pipeline|gelu|20|0|0|0|1|
|pipeline|fc_out|20|19|5.96046447754e-08|20|20|
|pipeline|output|20|19|5.96046447754e-08|20|20|
|fixed|fc_in|20|0|0|0|1|
|fixed|gelu|20|0|0|0|1|
|fixed|fc_out|20|19|5.96046447754e-08|20|20|

整段回放最早跨次变化边界：`fc_out`；独立固定输入后仍变化的调用：`['fc_out']`。上述结论从本轮数据生成。

独立算子输入布局：`{'fc_in': {'shape': [8, 1, 1536], 'stride': [1536, 1536, 1], 'storage_offset': 0, 'dtype': 'torch.float32', 'device': 'cuda:0', 'pointer_mod256': 0}, 'gelu': {'shape': [8, 1, 6144], 'stride': [6144, 6144, 1], 'storage_offset': 0, 'dtype': 'torch.float32', 'device': 'cuda:0', 'pointer_mod256': 0}, 'fc_out': {'shape': [8, 1, 6144], 'stride': [6144, 6144, 1], 'storage_offset': 0, 'dtype': 'torch.float32', 'device': 'cuda:0', 'pointer_mod256': 0}}`。独立fc_out固定的是采集时GELU输出，完整B8张量保存在snapshot.live.gelu；回放源码在结束时核对输入值未改变。

## fc_out逐次变化

|轮次|整段fc_out变化元素数|独立fc_out变化元素数|
|---|---:|---:|
|1|0|0|
|2|6742|5647|
|3|6552|6272|
|4|6991|5735|
|5|6578|5831|
|6|6119|5925|
|7|6490|5766|
|8|6559|5853|
|9|6584|5956|
|10|6437|5566|
|11|6213|5512|
|12|6806|6029|
|13|6619|5191|
|14|6216|6327|
|15|6667|6078|
|16|5988|5897|
|17|6535|6229|
|18|6704|6104|
|19|6192|5676|
|20|6542|5488|

## 验收与边界

- 固定实际MLP入口、原参数与完整B8的局部稳定性实验已实施；各边界是否稳定以表格为准。独立fc_out变化若存在，说明在固定其输入的局部调用中仍能观察到变化，不依赖本轮回放继续读取历史KV。
- fc_out是含bias的nn.Linear调用。这里仍未区分GEMM、bias融合、输出分配及库内执行细节；未采集实际算法编号、Kernel或归约证据，不命名Split-K。
- 未进行固定MLP输出回注，未证明该变化足以造成最终E/D翻转；也未在完全相同受控扰动下比较FP32/FP16 Attention响应。起源与传播机制仍须分开讨论。
- 第100步之前的历史状态仍未作整体因果排除。未来回注必须同时控制前序KV数值和Token历史。
- 同一模型、单一设备进程内的有限次观察不能估计独立翻转概率。Hook和CPU拷贝影响时序；本轮不作性能或低精度可集成性结论。

## 下一步

对表中已复现变化的固定输入算子采集实际设备执行路径证据。保留同样输入/权重/bias、B8、dtype、布局及hash，区分算法/Kernel是否变化，或同一算法本身的执行结果变化。记录库与设备版本；不调整Cast、不尝试替代Kernel，先不做回注。

## 重现

```bash
python tools/analyze_fixed_mlp.py <本轮解包目录> --archive <fixed-mlp-results.tar.gz> --output <报告目录>
```
