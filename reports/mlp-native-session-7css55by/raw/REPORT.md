## 1. Executive conclusion

OPERATOR_GAIN_ONLY — 算子有通过候选；MLP或完整模型验证尚未完成晋级。

## 2. Runtime identity

{
  "identity": {
    "base_commit": "8a0d526b5f7ce49a30736d05c841aee093e30c01",
    "branch": "exp/mlp-fp32-gemm-native",
    "commit": "d50eb49f7388d1c8a8d1173a7368a3eb58f41e0b",
    "git_status": "?? checkpoints\n?? fixed-attention-results.tar.gz\n?? fixed-mlp-results.tar.gz\n?? low-precision-evidence.tar.gz\n?? precision-boundary-results.tar.gz\n?? precision-point-results.tar.gz\n?? precision-review-results.tar.gz\n?? reports/._fp32_integration_current_state.md\n?? tunableop_results0.csv",
    "sources": {
      ".gitignore": "4bb971acfca9f4638d9f7a2a78ff9e6f3639a847d1a6303a22d051220ee1d1d2",
      "LICENSE.txt": "79e3de4165725ff4e9a429ed4d634dd44cace47fdc19048774c9d0aa24468adc",
      "MODEL_SHA256.txt": "3e6e16ecec9df349482e0e0e7fba9c94bd0c9c1fde86c32f97a2ab32d42542c1",
      "README.md": "745d01749ed0c142a929a79e9248f3e4cef5f77862762553375053831d187938",
      "attention_core/README.md": "d7c8afdc51ce56fa6c99da161df60b1dd2c7111b38d7b86e6a5adafb32afc0e2",
      "attention_core/ROADMAP.md": "9857fef4720081fc7708ace1c94bd841ecd90311e4f4fb0a1f3e18d2c7c22db5",
      "attention_core/core.py": "e5196fdc3b6ae009de72c899ab09f568236ac67a970432cf42eb6ad79bdb093d",
      "attention_core/solution.py": "12fc805ec9cf06eaf1aa8d5cfbbacd48bbaad8b7f986376dad7b3b7ac4bdd129",
      "attention_rope_layout/INTEGRATION_ABBA.md": "861991ade886207f366332350b5c7d132f3fb4d726f9e7b279325330b932b2b9",
      "attention_rope_layout/NEXT_VALIDATION.md": "b4c6add0bcc02b92693215476bcf1f6b1bede641f52209a382e4f7d77e954baf",
      "attention_rope_layout/README.md": "21df3f957e6965ddae017c3f7fde66338fa5d079fc0986c636d6ec7cf5fae399",
      "attention_rope_layout/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "attention_rope_layout/core.py": "0b77513066c50a81dd703500fe0d8fb0c3dc982e60fcb61d9761ada9f890058e",
      "attention_rope_layout/kernel.py": "d4aef489734f454804fa8ce9febef9c65e6253dcd775aef2544c71158ccf0c2b",
      "attention_rope_layout/solution.py": "dc6620395bcaf4ad9343aa858366ede0caea8f7a9d922053a881e81d794ccbea",
      "baseline/README.md": "4c17ae55278adad37ead317a02ded406ddb1890e25092652bc383fb447a7f950",
      "baseline/solution.py": "1f91b716ce60a1bc9fd0868f024b758fa479c14adcb40a96286d0911a92c10b6",
      "check_environment.py": "e56d8d119fb6e29ca743489d1673e6b0b95d79b89f5ff11f972e83c47239bd9c",
      "mlp_fusion/README.md": "e1ebd2f89bcc1eb1d8fb9a64c01034291250058454c1ced787bd0f1463ac6e72",
      "mlp_fusion/gelu.py": "cc4f8645a8f909bf2f31bfeaae8026722ce919acf993b5a3cfa95671c97d18b6",
      "mlp_fusion/solution.py": "a9f8d5dda7fbc796c42c02d694e751997c794b62cdac0b4582b8584538f10765",
      "mlp_fusion/triton_gelu.py": "a21cf6992fb99e99e8f3b3cb9dbd3346cbf12456fef33bf28a1ff7fb137be3b8",
      "mlp_native/native.cpp": "4ed1e70eb0aa143300311e04e387c2cd4374e02aad5a455dbdf5fd75d56d5efa",
      "mlp_native/runtime.py": "06c9142b09dd916bd780bcaee69a81893b398210d86e98157cb0d373965d724c",
      "mlp_native/solution.py": "8a9ab6fb9ed771a23ccdda3c7d5070a98257b52157b80410644670f02f063c20",
      "progen2/checkpoints/progen2-medium/config.json": "47b1053ce3bcf31e58566330b07c6cae8c75a9e532cae68a695d7126cc61d9c8",
      "progen2/models/__init__.py": "44e0f0cdf9768012091902fdb75bc6fef67230717b6dd43138698b1932bcd41a",
      "progen2/models/progen/__init__.py": "3efaa70635f89e4e700cb929feecdef1b6afbeb6fe24e437a24ba10abdf6027e",
      "progen2/models/progen/configuration_progen.py": "a366655a755ebbb11861bcba58a7b3f719c0ec43d7c9a729a44869d17942bd7e",
      "progen2/models/progen/modeling_progen.py": "34fc2e84dae2d8558c0acc3bcbb0bcc7a7420cce885de6ddb780e3e57ecb5e10",
      "progen2/tokenizer.json": "e56176ef2390f7a0ec29930aaa41983406085e026cb6f99f8a6e180b3b3a56bc",
      "public_test.py": "12f90ce289daa9617f1bb8ccdb0ac0fbd63f28d1fbb35a57115fb126d74f111f",
      "public_test_data/public_cases.json": "6c3f2f7a41a17ecd1231a37e056fc5f2471ce89fbbdd90750fc41d91bfb4e8c2",
      "qkv_fp32_optimized/__init__.py": "dfc71f470bb96728852e533aa6d767f90fe41a9de9ebf2e8e152cdc52c20f4cd",
      "qkv_fp32_optimized/core.py": "67e506af24400ce210d132a5cb76da3d3545abc77240b21799b7ca36ca61c6b2",
      "qkv_fp32_optimized/solution.py": "fb667240911d984b4af37691651459ba118bceaa3303f35b632eac5f22f4596e",
      "qkv_grouped/README.md": "bd6e6734d7dc9853f859d5005090349ce4ffabe15d841bb6fadef33e469f93ac",
      "qkv_grouped/__init__.py": "2ac9bb10f75374fd871ff923c092ea4791b6e17da88c2d735f06cc9a8a5aab0a",
      "qkv_grouped/core.py": "8f0678e645a23f41b703337548dd90161a91a57eeecc1478afa9a235825285fe",
      "qkv_grouped/evidence/README.md": "74bcd98291d4e534cad92f8472a5b8c02bf06be3477823bc092c36fe5401fa40",
      "qkv_grouped/evidence/result-ctl4.json": "be70b9a89b60651103f825a61d7588e277f23d9d158f3e54be1c593a6f339b0c",
      "qkv_grouped/evidence/result-grp4.json": "4ce5e61a1265fb98ac00c9890742e55d8836aa0d456a5668cbefcd022db9b856",
      "qkv_grouped/evidence/run-config-transcript.txt": "0cc416bb38a32e43410abb86bab35afb6b9bca0831ee0dab7d21a2ff398d9c03",
      "qkv_grouped/solution.py": "42b5ccb75754764a9b8e72ef9f6610af7ca18c97deb7c7ebbda3ba26ff5b26e6",
      "quant_components/core.py": "23241eaebc559d693651732cd2a81f25632113ed7099d460daf439c12f6051ce",
      "quant_components/solution.py": "05934c1c7ab6e15c30e13d4012e804a6c45c49ab48501beb2d065c289f8b6e01",
      "rope_cache/README.md": "c77e4ee26b62556c683101b8d7b90ac96512352d42e2781128438db58bbfbbdf",
      "rope_cache/core.py": "ee23cf291161e1cb6ac3dd2b443edca95a5f82e7e9742c9b8d12c24b85a41f83",
      "rope_cache/solution.py": "f088709625b27e86f72e6a66881a5e94c523e540d0a1590b4241732f8af8d3b8",
      "rope_expanded/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "rope_expanded/core.py": "02a6d5df1f38cbc72ac27fe2c2cd5d18b8c8793248f6cc8fbbb8fa6b1b6f6297",
      "rope_expanded/solution.py": "90db32c95097b9c293b8ff76d3e2f999ba6dbb6f802bfd07a4378b173a4238a9",
      "rope_fp32_fused/README.md": "904efb0e07cc8b52c152ab45f0ca170d47cfa476a58cb71d09c47f969bbfc700",
      "rope_fp32_fused/RESULTS.md": "8a6a037c5fafb592198a609ecd598d08dd5682799bf63d0fb86b18e8b7e0fb44",
      "rope_fp32_fused/SERVER_VALIDATION.md": "5f4c4a238d51730653e3d0631d67156946baaa810a3d65511be362cfb10579bf",
      "rope_fp32_fused/__init__.py": "3c8f93326b7a1b5207b7300bde267a872b84b8e997e5f12357af61b35f24b1fb",
      "rope_fp32_fused/core.py": "f43e34ccff2116bb39c1924945671da6420c0f3db3b356f61ee886a2f20581ec",
      "rope_fp32_fused/environment-evidence.json": "c5710f7ab11bd54ae9785d474e2d0c853ef2a853502aa8df0e326f15ebd0b453",
      "rope_fp32_fused/kernel.py": "e80456f219401f6b3986776b6b6790f63d6b17744643ca9880228c5a5711faee",
      "rope_fp32_fused/local-checks.json": "06bb64ff4764ddea2b70b7ce9155c778e9e9ea2ec3d2468d645e14b1d5c9266f",
      "rope_fp32_fused/results.json": "7667caf5a683bca6d3a6af29be6de71bf2594fb518ba860fe4fd952c46c43d77",
      "rope_fp32_fused/solution.py": "7d251d4ae37eb062d7baa31e95b84cb6bbdad55c8b60a90c7b8bb52acbe23872",
      "rope_fp32_fused_mlp/MERGE_REVIEW.md": "8bbccb2f0b35e29d19ae1eecaadb28811f2d2f0bff0a7761fcfc6d97e266600a",
      "rope_fp32_fused_mlp/README.md": "2d794198382c7afeb50c2fafe92bfcbc93bd89ed45a44eb9b41c1e7d89f4d222",
      "rope_fp32_fused_mlp/__init__.py": "bbb169ab5d85206c5b8be250526e4427437992de95b73e4f132b1c50b62215b3",
      "rope_fp32_fused_mlp/solution.py": "9db05f2f7f246baa37d5a4d88919f069aaf01d733cb9339d4e62c6424292a7ca",
      "rope_sdpa/README.md": "e860241ab4f3f49aa39a6eb8711093f9b15c2250785838d947d938005c73e95f",
      "rope_sdpa/solution.py": "54dbde0f3948560a462a1f259ed19639715de73436aaad6d5f6b9d46548ea8fb",
      "run_baseline.sh": "e28489a85fc01ab052caa2210f8ef878376c6cfadfdb8c01496e3aa4a66fdbe7",
      "run_public_test.sh": "70f35c5fc890be9ec27a697337b4911248b3894d769331007f2c4980dcd5280e",
      "run_recorded_test.sh": "8741167002cd2904cfd71d81fc742272d3c9e0c70eaf1fa6849b60657cbb3453",
      "submission/solution.py": "c103f74c51bb4ff54a885ec0a84577aaeb3523937a22c617e4c3e3f2ff633a45",
      "tools/analyze_launch_overhead.py": "a5e5ec643790cd6cbf1c37e120615e2f0fca8d696501f043b2cc2bdc8b9f7ce8",
      "tools/attribute_copies.py": "e6dfd3feeb7e5c154c299d1d485ba7b29117a12c48f784117fec98a62ef7171b",
      "tools/audit_compile_mlp_scaling.py": "8cbc3d7a85534e5ad36454b60638e6da4a40b22d1a10bea85242c245a7a12be2",
      "tools/audit_fp32_current_state.py": "267c9c4d8db74cf7031bc03a39993fd775978168cc88b0bfd069e8f91a7d905a",
      "tools/bench_qkv_layout.py": "9e7353476cdfa31dc90fd3c5dbd4cfa8ccfc037823985216e45af6c8fdd8787b",
      "tools/benchmark_inference.py": "9fc903fdb726bb9e6c594bac2723721537c3f900ac3c82df158a35cfd5d8fed5",
      "tools/check_attention_core.py": "8f8fb137f449c2645203fb9313aaad3b7bb0efdef92e35741f6d47fae817cd5d",
      "tools/check_attention_rope_abba.py": "0379485a4b9db4bd98b02be073dbb01cf72b809ad316a41af4808758b9e545fd",
      "tools/check_attention_rope_layout.py": "40dca5d704a797dc4dd505865c8876011b68952d17b469c958430067fd97d8a3",
      "tools/check_compile_benchmark.py": "ee03d84e5122166a0f6e606d86b2206d0ba6ad55ebf8203dd93abdaeb0d78c87",
      "tools/check_compile_manifest.py": "cbf33aeb5037a611e77ee212108d23a97e1016e88c39221108c6e5e2ab616ca6",
      "tools/check_compile_recording.py": "bd7c141c820dd3cb7ce1e61f2196124f920cd19b6db10f962e7fa067da40d94b",
      "tools/check_compile_stage.py": "9732809388f4c4ebc779fb157b99952b923cfc121950edb20ea0ab15015bb202",
      "tools/check_compile_summary.py": "645bbe8d54d54ce318af66aabe179a990d2d677969d2b9b7c3b65d9b4ac9280a",
      "tools/check_cpu_hcu_capture.py": "be880a137c785d1d594bc746d683b47fa02e83c1cca4bc337c5e27e92e5b5e1e",
      "tools/check_cpu_hcu_timeline.py": "3650a728c495ec185b7c7f23e2fc9d41c09911b574464b85df959b56293f464a",
      "tools/check_cpu_token_budget.py": "1ce97bba865577c8207414ef2fc0ba5404ee41a27bea23c6be1e275aa21702c0",
      "tools/check_gemm_precision.py": "b95cfb241c9ef60141c3d1041188a2ff6fc0535c505ca34dd261c4de49908562",
      "tools/check_hierarchy_report.py": "04f6574d46b707d2d7ab5b51f715cb269f2dd05f9d08fdb10ae782e8af2d6364",
      "tools/check_launch_overhead.py": "39cdb1a71a1358531094f9141896af99acf76fa1a33a1ce4e39e31307244aed1",
      "tools/check_link_diagnostic.py": "f562fb0f38171c4c6151ff4acbf645f8bac01a181addaf6e01e8a9fc8371d3c3",
      "tools/check_mlp_fp32_results.py": "e5c0eee3c1457ea43b093ca52824b9d734611d940e983efb61582d660837e9d1",
      "tools/check_mlp_fusion.py": "349e5d443190af0eb6127cd061552a9fe68de488ea2f7074b9ccbe5c97dd5244",
      "tools/check_mlp_native.py": "56351ac09fa39f74df07ec361f46c4da05fa6f8e2750a5f34bced0fea3658ccb",
      "tools/check_module_report.py": "62c19fdd806b0ba13e36aa2d844ff137219dd664f27961323886c69977e62645",
      "tools/check_precision_diagnostics.py": "1ed5fa661cc0caaaaf5c8da8e77f06a07042b413c3d44d1144c85c6b9d836a64",
      "tools/check_profile_accounting.py": "eac11a337b44449a2113b5f88566aadbfa5b2a0bced20b1418d68223414fd174",
      "tools/check_profile_inference.py": "edd210028c9b1d0b3de6178b13ea49e428c991a257121ba997ee3dcff7248ec4",
      "tools/check_pyspy_sampling.py": "21a091da3f01c3cd7fa46ce8bf0aceb4751aefade77b55afcc63cfff1ca8dfbc",
      "tools/check_qkv_combination_identity.py": "dfb6549f4621eb893f8c82f49693230b3c5ed2c668ab1155d85d33419fa34653",
      "tools/check_qkv_combination_status.py": "8191011d5ccb5efe6c6503b63140f64668792f2890cc7f0383321989b01003d1",
      "tools/check_qkv_fp32_optimized.py": "e07477faf488f5600cd52ae9d30bbc2dc3b83f8c9422160e3fb4fe4ff438b612",
      "tools/check_qkv_grouped.py": "59858ab238789bb63cfef2008d39f46e21baa9294180e63040be4b0e9a1d0552",
      "tools/check_rope_cache.py": "a76c129a9d2c32bc8a6477adba3b8e3d888023f05f6318d10bc82c72457bf505",
      "tools/check_rope_expanded.py": "160bce353b6c2d009eac6c4a50b4ed0410480510921bc5e88e032150d07ef3c1",
      "tools/check_rope_fp32_fused.py": "030e0cc6a26a94fca0b42dde30114b0f52e9debb610c548964d89d2d75202c9e",
      "tools/check_rope_fp32_fused_mlp.py": "12100a26419f6659baf7b2951d6899721abf64b562dedd39585807d7fd9f251e",
      "tools/check_rope_sdpa.py": "4c1e597d083cfb95c4bfc0d6377ee6a23c8dd2232ee1f69325df416da1f42c9c",
      "tools/check_rope_sdpa_run.py": "74f8b2f48385d409ec6282eac07c6d5335ea1ecbdd0f7a31c9e9fa14049dbd84",
      "tools/check_torch_compile.py": "7d4911329e3ba7a8acd61ddfcde50f33a9f9f4f2978b125e7eb9db46f8cb6a5d",
      "tools/compile_recording.py": "179587fc49622f2fd3f9a72f4ad43ccedb2db946b4996d55bd8c77bf5bc4125a",
      "tools/cpu_token_budget.py": "532be903fea333eadc072c4611e4885664aab39927685311a5b9d56eea923822",
      "tools/diagnose_precision.py": "f7afd5db41a5aac1898194d5b9ce786f1e241ff422f9ab4bc1026d508b8396eb",
      "tools/diagnose_profiler_links.py": "42947cce28361ad334303795cd3f4fd58c2f7630834b120957b613c6a4ff46da",
      "tools/diagnose_torch_compile.py": "f2655b5bcb50002b5fce9241c7f72e02108b1e207c2f7efbcaaddd40a29e62a8",
      "tools/fp32_current_worker.py": "2eb06b60572c7011700a8b981698974d1fb9b4f797ee28007916ba3a4998d391",
      "tools/hierarchy_report.py": "ba01871eb341698b90efc18c2238d58089411439c2ba67d0b730b1504244f35e",
      "tools/mlp_native_capture.py": "7defd25c37cd6b6f6f4e7e2aaa1be61d8f36fc9de560a068deb15e8c5569dea7",
      "tools/mlp_native_common.py": "b07195b612dea35afce43c61b0f3fb4f95deb20381d6960be0757582028e76d7",
      "tools/mlp_native_environment.py": "f185156ad4c3dcaf4b31dfde831aeb6949905916dac67c6031b02ac57c977be8",
      "tools/mlp_native_model.py": "27bbfbe368f081f3c85ad08b46b0afb66390101c63669ce4aeb7136f604830c0",
      "tools/mlp_native_screen.py": "40b1c86db316c5507897420e6977679b3893aa69bc0702dea12c3fd13b51eb53",
      "tools/mlp_native_worker.py": "81a51b3742d36e301510f61fbca2c63d152dca0866fd005d0c33fddcaf9ce249",
      "tools/module_report.py": "130c92b8d3833ba0af358a290768208974e943d7341c466e2673e10d7997f42a",
      "tools/probe_profiler_links.py": "b15838e4614c25e5867523d97bf9810c56c41df056b128ac0dd139af2427b9f3",
      "tools/probe_rope_fusion_environment.py": "94b908cb3ed89b14c6f224927f8287b405d81e64377fb93a20719f1d1c279f8f",
      "tools/probe_torch_compile.py": "d0e03e4681cdfa9906a462337ea2d4760c3b56bd9ee73ee9ae0954cc630db460",
      "tools/profile_inference.py": "7566f95c40dad6f902601415fe75a198b5ddcc7c94736ff8b671586ae4830153",
      "tools/profile_rope_expanded.py": "1a1f15d81553e07ef58e2fddc9193a80fdc2ed55a8ca32c0c05a59c6d485fc5c",
      "tools/qkv_combination_status.py": "ecc9a02124b79f5ae25d0045be88b3510802a88bb29ac5a22f0d231b13e18358",
      "tools/qkv_combination_worker.py": "156569a456f2a9d1bf1ad825bea184990904900181ba4c276122aa622b13f241",
      "tools/report_pyspy.py": "4076a01997a17da627a7723586f3c38c23c281a8964738216f4b933bc92203dd",
      "tools/rerun_attention_rope_layout.sh": "0dd6be85fbb681463a16d9e75724e1c33655729850bda0f95f85abb4974ecab7",
      "tools/review_mlp_native.py": "ae2e76d0ebe64b531cd647644190c57b0128e9942f9632252099a97dc07006ea",
      "tools/review_mlp_native_build.py": "0726a964beba3bd314c21ea9241babd9da393a0a556d97601aa6f26b300b58b0",
      "tools/review_qkv_combination.py": "104c27702e52a732264b264e63b6275da691faf88e61f62010fdf9d83a6e21d1",
      "tools/rope_fusion_artifacts.py": "8d259df9fae76cd0c2c893be46c65f5ca507c9fb5a4addcf6cf0dfe2a9f099b2",
      "tools/run_attention_rope_layout.sh": "7200cc3b104dd35fe5c4caef3d7825136abb5ae4b4ecefe517145396c7e8313d",
      "tools/run_compile_stage.py": "9ea12ed20b5488d39eee064a763177b33a6d7d8df631312d479cbd0ded54968b",
      "tools/run_fp32_current_state.py": "71d604bfb82c00126a679135cdfdc1c27e1fc3af0b71107d08601a580c3a2f5c",
      "tools/run_gelu_overhead_pair.sh": "5a28e61bf334044f5fe8f04ac30c249bfe6e5d98d4ffcc3bb6b2c458940fe62c",
      "tools/run_mlp_fp32.sh": "b6c40ea9d19849f4a52b2ae20e8b3ceccb191e7635d90a34983a853dad1f61d6",
      "tools/run_mlp_native.py": "0fd6e8a4597e65ffc9ced13b5ad1a96cd8b8ffb3aad7dc33f90d860ea6ea30e7",
      "tools/run_qkv_combination.py": "f6b816a8fb649d5dad2039eb1aa723036b8e115a2beeb4083cef68f644457964",
      "tools/run_qkv_combination.sh": "4f2c4efcf160058d175ffcd5e633c35b82119c2e9121a07f1aea958b50ec6f6c",
      "tools/run_quant_suite.sh": "cce5f6c53497e2710049465bf339243cea5db512219392ece6f4696dba0140d2",
      "tools/run_rope_sdpa.py": "cca2f59ceac6d9b6bce95a26d29d09d2d21755033fc9cb0d8634294553125827",
      "tools/run_storage.py": "ae0fb91cb5a66acf8f0ff07a7590a2daf0e3206a750f47e31ef695f16ce2d9e9",
      "tools/run_torch_compile_server.sh": "8c0d41b9ed179848ca35f06329219586842e83f390583660268dfd3a85996fcf",
      "tools/sample_cpu_hcu.py": "877fe6c54bd8588df32765043d596f74607ff6494dd4b6e1ed4ed6fcd5220ea3",
      "tools/sample_pyspy.py": "40126adde603ef5eed846da50bd4e52fc8ed84b87ae382284070470ca0552008",
      "tools/summarize_fp32_current_state.py": "fceb76558d598a5a9ef5d856c6b3a68070fc13cefb5924d1d55258918ede4ef8",
      "tools/summarize_mlp_fp32.py": "d36d9c60514c6fb751d9befd48182fc22708bdd02a18c386ef947347a6ca4b47",
      "tools/summarize_torch_compile.py": "fae375d23083f798a24975418da0eb01c7fb94be79225824ac2d63600857d187",
      "tools/timeline_report.py": "d4d96be7a9ec49553e85764ab4870e0295ce3f3364917333d74365b8d327d440",
      "tools/verify_qkv_layout.py": "da52a91861e6e8b39973167b664710bcf5b72ffcc486e3abafc2556128c3a469",
      "tools/write_compile_manifest.py": "10c2ed929b41db910df8fabf81742474734c11f7caeef2c3927075f7957cc4f7",
      "torch_compile/INVESTIGATION_MLP_SCALING.md": "32fc3799ed5a1671dcf1f6bc5ec0b27b9e5d490e7ec51761ca636e7b727d6746",
      "torch_compile/README.md": "377730020c1e4daf052180d9b35f944d433652d56b9add18ac26550546e99d9d",
      "torch_compile/core.py": "10e4ab6a4f20e5512f2d978c4e6b22d3cb5a8fe6b5b544a685c5e1986b766f77",
      "torch_compile/evidence/8900jE-audit.json": "afee8a1cbfad7c3e55c7bf1842460ef17af4f9cbb3cddfa4a903f0d3b0c9ec10",
      "torch_compile/evidence/8900jE-timing-review.md": "721d3442cc7bf086c6d972fe42a1977d9075a41ac5dd0f83eab5bf7562da9a2c",
      "torch_compile/fixtures.py": "4048fab0e885b165842ba5a51410b89f5b1d4a221b6385f8d772dc1b6c145132",
      "torch_compile/solution.py": "1c41117a2d7093c572e07b51fdf0a8d3251963472ea336b1bb30b964b3223fd4"
    }
  },
  "environment": {
    "python": "3.10.16 (main, Dec 11 2024, 16:24:50) [GCC 11.2.0]",
    "platform": "Linux-5.10.134-17.1.3.sga8.x86_64-x86_64-with-glibc2.35",
    "torch": "2.4.1",
    "torch_git": "112f6241bf43e8c3aa1175ddc7b2a596b6f28c39",
    "hip": "6.1.25065",
    "torch_config": "PyTorch built with:\n  - GCC 10.3\n  - C++ Version: 201703\n  - Intel(R) Math Kernel Library Version 2020.0.4 Product Build 20200917 for Intel(R) 64 architecture applications\n  - OpenMP 201511 (a.k.a. OpenMP 4.5)\n  - LAPACK is enabled (usually provided by MKL)\n  - NNPACK is enabled\n  - CPU capability usage: AVX512\n  - HIP Runtime 6.1.25085\n  - MIOpen 2.16.0\n  - Magma 2.8.0\n  - Build settings: BLAS_INFO=mkl, BUILD_TYPE=Release, CXX_COMPILER=/opt/rh/gcc-toolset-10/root/usr/bin/c++, CXX_FLAGS= -D_GLIBCXX_USE_CXX11_ABI=1 -fvisibility-inlines-hidden -DUSE_PTHREADPOOL -DNDEBUG -DUSE_KINETO -DLIBKINETO_NOCUPTI -DUSE_FBGEMM -DUSE_PYTORCH_QNNPACK -DUSE_XNNPACK -DSYMBOLICATE_MOBILE_DEBUG_HANDLE -O2 -fPIC -Wall -Wextra -Werror=return-type -Werror=non-virtual-dtor -Werror=bool-operation -Wnarrowing -Wno-missing-field-initializers -Wno-type-limits -Wno-array-bounds -Wno-unknown-pragmas -Wno-unused-parameter -Wno-unused-function -Wno-unused-result -Wno-strict-overflow -Wno-strict-aliasing -Wno-stringop-overflow -Wsuggest-override -Wno-psabi -Wno-error=pedantic -Wno-error=old-style-cast -Wno-missing-braces -fdiagnostics-color=always -faligned-new -Wno-unused-but-set-variable -Wno-maybe-uninitialized -fno-math-errno -fno-trapping-math -Werror=format -Wno-stringop-overflow, FORCE_FALLBACK_CUDA_MPI=1, LAPACK_INFO=mkl, PERF_WITH_AVX=1, PERF_WITH_AVX2=1, PERF_WITH_AVX512=1, TORCH_VERSION=2.4.1, USE_CUDA=0, USE_CUDNN=OFF, USE_CUSPARSELT=OFF, USE_EXCEPTION_PTR=1, USE_GFLAGS=1, USE_GLOG=1, USE_GLOO=1, USE_MKL=ON, USE_MKLDNN=0, USE_MPI=1, USE_NCCL=1, USE_NNPACK=ON, USE_OPENMP=1, USE_ROCM=ON, USE_ROCM_KERNEL_ASSERT=OFF, \n",
    "device": "_CudaDeviceProperties(name='BW', major=9, minor=3, gcnArchName='gfx936:sramecc+:xnack-', total_memory=65520MB, multi_processor_count=80)",
    "arch": "gfx936:sramecc+:xnack-",
    "precision": {
      "allow_tf32": false,
      "matmul_precision": "highest"
    },
    "env": {
      "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libffi.so.8",
      "HIP_PATH": "/opt/dtk/hip",
      "HIP_VISIBLE_DEVICES": "0",
      "HIP_VISIBLE_DEVICES_IDX": "3",
      "ROCM_PATH": "/opt/dtk",
      "LD_LIBRARY_PATH": "/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/dtk/lib:/opt/dtk/lib64:/opt/hyhal/lib:/opt/hyhal/lib64:/opt/mpi/lib:/opt/hwloc/lib:",
      "TORCH_HOME": "/public/home/xdzs2026_b0651/progen2-contest/.cache/torch",
      "MLP_NATIVE_SESSION": "/public/home/xdzs2026_b0651/progen2-contest/data/mlp-native/session-7css55by",
      "PYTORCH_TUNABLEOP_ENABLED": "0",
      "PYTORCH_TUNABLEOP_TUNING": "0",
      "TORCH_EXTENSIONS_DIR": "/public/home/xdzs2026_b0651/progen2-contest/.cache/torch_extensions",
      "OMP_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1"
    },
    "tunable": {
      "binding": true,
      "enabled": false,
      "tuning": false
    },
    "blas_preference": "_BlasBackend.Cublas",
    "loaded_libraries": [
      {
        "path": "/opt/conda/lib/python3.10/site-packages/torch/lib/libtorch_hip.so",
        "sha256": "a898686e84830333e76d431ae3ca68bff321cf59c7f491544a64450cb6e9c589"
      },
      {
        "path": "/opt/dtk-25.04/lib/libhipblas.so.2.1",
        "sha256": "e2292693b5db9342fe4538a075a6f25bddded1ee732507bc4ff48bcc6372c44b"
      },
      {
        "path": "/opt/dtk-25.04/lib/libhipblaslt.so.0.6",
        "sha256": "d676df528d8e35d05a9edd3b4afbcbca8ad060a750ef133b3c2b66fe492c18d7"
      },
      {
        "path": "/opt/dtk-25.04/lib/librocblas.so.4.1",
        "sha256": "780e85e3f096b8da569d37df54b82adfe16e93404ecd6874441fd41499f7863f"
      }
    ],
    "dtk_root": "/opt/dtk-25.04",
    "dtk_version_files": {
      "/opt/dtk-25.04/.info/version-dev": "25.04",
      "/opt/dtk-25.04/.info/version-utils": "25.04",
      "/opt/dtk-25.04/.info/rocm_version": "25.04",
      "/opt/dtk-25.04/.info/version-libs": "25.04"
    },
    "backend_inventory": {
      "rocblas": {
        "paths": [
          "/opt/dtk-25.04/lib/librocblas.so",
          "/opt/dtk-25.04/lib/librocblas.so.0",
          "/opt/dtk-25.04/lib/librocblas.so.4",
          "/opt/dtk-25.04/lib/librocblas.so.4.1"
        ],
        "screened": true,
        "symbols": {
          "rocblas_sgemm": true,
          "rocblas_gemm_ex": true,
          "rocblas_gemm_ex_get_solutions": true
        }
      },
      "hipblas": {
        "paths": [
          "/opt/dtk-25.04/lib/libhipblas.so",
          "/opt/dtk-25.04/lib/libhipblas.so.0",
          "/opt/dtk-25.04/lib/libhipblas.so.2",
          "/opt/dtk-25.04/lib/libhipblas.so.2.1"
        ],
        "screened": false,
        "symbols": {
          "hipblasSgemm": true
        },
        "screening_scope": "Inventory only; no candidate implementation in this experiment"
      },
      "hipblaslt": {
        "paths": [
          "/opt/dtk-25.04/lib/libhipblaslt.so",
          "/opt/dtk-25.04/lib/libhipblaslt.so.0",
          "/opt/dtk-25.04/lib/libhipblaslt.so.0.6"
        ],
        "screened": false,
        "symbols": {
          "hipblasLtCreate": true,
          "hipblasLtMatmulAlgoGetHeuristic": true,
          "hipblasLtMatmul": true
        },
        "screening_scope": "Inventory only; no candidate implementation in this experiment"
      }
    }
  }
}

## 3. Real MLP GEMM semantics

见 semantics.json（全部27层）与 real-calls.pt（0/13/26层）。Y=X_flat @ W.T+bias；实际M/stride/布局以该文件为准。不存在时为 NOT_RUN。

## 4. Candidate inventory

见 candidate-inventory.json 与 environment.json。只筛 rocBLAS SGEMM/枚举gemm_ex；hipBLASLt/TunableOp为能力盘点，未声称其候选不可用或已穷尽。8880明确排除。

## 5. Operator benchmark

见 operator-results.json：全部候选correctness、4-block pilot、最多2个独立8-block confirmation及所有原始wall/enqueue时间。计入分配、bias和setup；不报告裸Kernel加速。

## 6. Numerical comparison

算子 rtol=1e-4/atol=1e-5 仅为筛选标准；记录逐bit、abs/relative（分母下限1e-12）、NaN/Inf及重复性。失败候选拒绝，不以allclose代替Token。

## 7. MLP-level benchmark

见 mlp-results.json；未生成则 NOT_RUN。custom GELU保持不变；分量和setup是独立诊断，不与MLP墙钟相加。

## 8. Model-level benchmark

{
  "complete": false,
  "loads": {},
  "counts": {}
}

## 9. Interpretation

所有收益限定实际测试M、层和上下文。Gate1/2采用未过滤与预声明8-MAD过滤均获益；原始异常值保留。完整模型仅两个进程配对，不能推广成跨环境承诺。来源/setup解释以原始结果为准；没有设备证据不作归因。
{}

## 10. Next action

放弃该候选。 不自动merge。
