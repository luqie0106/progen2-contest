# session.URElbB 原包审查

原包：artifacts/URElbB-gate-evidence.tar.gz；SHA256 `66c828293340188b6a0c4061c4d311be541d5cae95e4ecf251712f844bdff1f7`。
运行提交 `6b66e6e1ec8b44c0a6f91d916c0bd1ecc2e9982a`，Torch 2.4.1 / HIP 6.1.25065，metadata target=gfx936、warp_size=64。回传replay的39项源码SHA256均与记录提交对应Git blob一致；gate.json记录的6个产物哈希均与原包一致。没有独立校验服务器模型权重内容。

## 编译产物

LLVM原文为 `%23 = fadd <1 x float> %16, %19`、`%24 = fadd <1 x float> %23, %22`，masked.store保存%24。%16/%19/%22分别来自a/m/x指针。没有relaxed fadd标志。机器码加载a到v2、m到v1、x到v3，随后 `v_add_f32_e32 v1, v2, v1` 和 `v_add_f32_e32 v1, v1, v3`，再存储v1。说明该目标产物保留(a+m)+x依赖，没有重结合。

原检查器只匹配scalar fadd float，因此两个LLVM检查项误拒绝了<1 x float>。现只增加对这一已核验类型的识别，仍要求恰好两个有依赖的Add、无relaxed标志并保留其他检查；实际原包CPU回归通过，添加reassoc标志后的反例仍被拒绝。原gate.json/status不回写。离线复核脚本audit_gate_archive.py不运行设备。

## 数值

真实Block0首decode输出、live anchor、重复参考均为1536元素bitwise equal；相消edge_2通过。edge_1位模式相同但含NaN，allclose(equal_nan=False)为false不是独立失败。

edge_0有118个bitwise差异；有限交集1182元素，最大误差/ULP均0；两侧各354个非有限值，说明非有限位置集合相同且所有差异位于其中。旧结果不包含具体位模式，不能判定NaN符号/payload或Inf差异。出现次数与测试模式中的重复元素数相符只属线索，不能证明具体原因。

结论：**NO-GO for timing**，仍被严格edge_0门阻止；不是候选数学顺序失败的证据，也不是数值验收通过。没有任何微计时、Kernel数量或完整生成Token成绩。

## 下一步

只运行新diagnose入口：不加载模型、不复用/修改capture、不计时、不绕过NaN位一致要求。它复用原三组edge输入，记录前16个差异元素的a/m/x和actual/reference十六进制位模式，以及NaN对和有限值差异计数，并保存实际编译产物。diagnose的completed只代表诊断完成，不能视为验收通过。根据这些位模式再决定是否修Kernel或终止当前候选。
