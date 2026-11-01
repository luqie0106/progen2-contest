# nan-right.ANvHcx：修正版目标验证与依赖门复核

结论：**NEED MORE EVIDENCE**。修正版在本轮4096组传播矩阵及原3组edge上全部逐位通过；原编译门误拒绝单元素向量lane0转换，已离线核验真实产物并修正识别。不是完整数值域、完整模型或性能验收通过。

## 身份与原包

原包：artifacts/nan-right.ANvHcx.tar.gz；SHA256 `200235e2680d2da256dc67a7b891e5f95cf0cf182888eac943f67fe6b905fec3`。
运行提交 `ef1233dee779c81aaa1675bab3ac5a45521d0ca2`，variant=nan-right。42项源码哈希与记录提交Git blob相符；6项编译产物哈希、完整矩阵和Identity Trace哈希通过。原包status=completed，原artifact_gate.passed=false和原NO-GO决定原样保留，没有回写。

## 数值与执行身份

- 矩阵4096行完整覆盖，三批有效样本1536/1536/1024。
- 修正版相对原生y零位差异；原6条观察路径的3次重复检查均通过。
- 原edge_0/edge_1/edge_2均逐位通过。前两组含NaN，equal_nan=False的allclose为false不构成位一致失败。
- Identity Trace原始Kernel为两条CUDAFunctor_add<float>和一条_double_add_right_nan；这是诊断身份，不是性能成绩。
- 原3组edge本次各检查一次，不能把矩阵的三次重复性错误外推到edge。

## LLVM与机器码人工复核

真实LLVM关键链为：

```text
%25 = fadd <1 x float> %16, %19
%26 = extractelement <1 x float> %25, i64 0
%33 = select i1 %30, float %32, float %26
%34 = fadd float %24, %33
%41 = select i1 %38, float %40, float %34
%44 = insertelement <1 x float> poison, float %41, i64 0
masked.store %44
```

m/x的NaN检测来自位模式abs与0x7f800000无符号比较；quiet操作OR 0x00400000。机器码有两条v_add_f32_e32和两条v_cndmask_b32_e64，并将最终选择结果存储。第二Add在机器码中交换操作数，但显式NaN选择路径保留，实测矩阵/edge均正确；不能仅因加数顺序在指令中交换而认定结果错误。

原依赖跟踪只允许bitcast/select，未识别extractelement/insertelement。修复严格限定 `<1 x float>`、lane=0，insert的原向量必须是poison，不接受任意向量/任意lane作为恒等转换；其余检查保留。新CPU回归对实际原包通过，对<2 x float>提取与lane1插入反例拒绝。14项CPU测试通过。

离线重评通过不修改原记录。摘要nan_right_ANvHcx_analysis.json同时保留原artifact_gate_passed=false和offline_artifact_reassessment.passed=true，明确区分运行时原判与后续源码审查。复评metadata为结构化重新序列化，哈希不必与原metadata.json相同；原6项哈希另已直接验证。

## 下一步

无需重跑同一矩阵或修改Kernel。下一项数值验证应补充未测NaN payload、随机FP32位模式（分有限与非有限）、相消/overflow/underflow以及非零offset和对齐条件。保持严格bitwise，不依据单次成功豁免NaN。通过后再在相同源码身份下重采真实Block0输入，验证修正版并做同步微计时；本轮没有启用replay修正版或计时。

目前无法量化NaN整数处理/select的成本，没有B1/B8或四负载完整Token成绩。原original候选的NO-GO证据保留，不能把本次nan-right通过归到旧版本。

## 重评命令

```text
python residual_add_experiment/analyze_nan_probe.py --archive reports/fp32-residual-layernorm/artifacts/nan-right.ANvHcx.tar.gz --artifact-out <新的产物审查目录> --out <新的摘要.json>
```

离线工具只用标准库，不导入Torch，不运行GPU。若再次运行，应使用新输出路径，避免覆盖既有证据。
