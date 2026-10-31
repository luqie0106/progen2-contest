# 当前 FP32 integration 实测汇总

本轮目录：`/Users/hualaiwu/Documents/progen2_contest/data/fp32-current/batch.8ByxOJ/session-4ttwak0u`
运行身份：`integration/fp32-optimized@11e27f85bf3e64202c0e3772bf19571eae762a28`；Torch/HIP/device：`('2.4.1', '6.1.25065', 'BW')`。
完整命令、工作区、模型文件 SHA256、源码 SHA256 和进程日志见 manifest.json / */command.json / */runtime.json。

## 四负载 Benchmark

|负载|A mean|B mean|耗时变化|same/total|
|---|---:|---:|---:|---:|
|load1_b1_l32_g256|9.509790|5.891117|-38.052%|5120/5120|
|load2_b8_l32_g256|9.451154|5.929160|-37.265%|40960/40960|
|load3_b4_l32_g512|19.062950|11.910632|-37.519%|40960/40960|
|load4_b4_l512_g64|2.481830|1.512332|-39.064%|5120/5120|

变化为 B/A−1，负值代表耗时下降。四负载均值和及全部40次总耗时：

```json
{
  "A_all_40_runs_s": 405.0572408493608,
  "B_all_40_runs_s": 252.4324143412523,
  "A_sum_four_workload_means_s": 40.505724084936084,
  "B_sum_four_workload_means_s": 25.24324143412523,
  "relative_time_change_pct": -37.67981685454404,
  "process_pair_B_minus_A_s": [
    -15.43810803834349,
    -15.086857263278212
  ],
  "descriptive_cluster_bootstrap_decrease_pct": {
    "percentiles": [
      37.332489759229226,
      38.025542691180334
    ],
    "resampling_unit": "paired process block",
    "blocks": 2,
    "draws": 10000,
    "seed": 20261031,
    "interpretation": "Descriptive sensitivity only; two blocks give a degenerate/very weak CI; not hardware-controlled inference"
  }
}
```

## 逐次结果与离散程度

### load1_b1_l32_g256

```json
{
  "A_times": [
    9.625173742184415,
    9.625909724039957,
    9.558524070074782,
    9.520310409832746,
    9.52728228084743,
    9.430161606054753,
    9.424190709134564,
    9.428701760945842,
    9.422313473187387,
    9.535333228996024
  ],
  "B_times": [
    5.877268278971314,
    5.882433454040438,
    5.871608763001859,
    5.8805014388635755,
    5.87133694300428,
    5.908217910910025,
    5.901405290933326,
    5.912078513065353,
    5.903819558909163,
    5.902503835037351
  ],
  "A": {
    "n": 10,
    "mean": 9.50979010052979,
    "median": 9.523796345340088,
    "stdev": 0.08037183606522098,
    "cv": 0.00845148370422429
  },
  "B": {
    "n": 10,
    "mean": 5.891117398673669,
    "median": 5.891919372486882,
    "stdev": 0.015917821165886942,
    "cv": 0.00270200372674133
  },
  "relative_time_change_pct": -38.05207752855161,
  "stage_means": {
    "A1": 9.571440045395866,
    "B1": 5.876629775576293,
    "B2": 5.905605021771043,
    "A2": 9.448140155663713
  },
  "A_process_drift_pct": -1.2882062589052445,
  "B_process_drift_pct": 0.4930589011268527,
  "process_pair_B_minus_A_s": [
    -3.6948102698195724,
    -3.5425351338926703
  ],
  "ordinal_pair_B_minus_A_s": [
    -3.747905463213101,
    -3.743476269999519,
    -3.6869153070729226,
    -3.6398089709691703,
    -3.65594533784315,
    -3.521943695144728,
    -3.522785418201238,
    -3.5166232478804886,
    -3.518493914278224,
    -3.632829393958673
  ],
  "ordinal_pair_note": "Same repeat index only; not ten independent process pairs",
  "same": 5120,
  "total": 5120,
  "descriptive_cluster_bootstrap_decrease_pct": {
    "percentiles": [
      37.494523530846315,
      38.602449080761694
    ],
    "resampling_unit": "paired process block",
    "blocks": 2,
    "draws": 10000,
    "seed": 20261031,
    "interpretation": "Descriptive sensitivity only; two blocks give a degenerate/very weak CI; not hardware-controlled inference"
  }
}
```

### load2_b8_l32_g256

```json
{
  "A_times": [
    9.462584753986448,
    9.483295724028721,
    9.494975727982819,
    9.469438415020704,
    9.466038794023916,
    9.455102517968044,
    9.464968255953863,
    9.39609443792142,
    9.368391797877848,
    9.450650424929336
  ],
  "B_times": [
    5.887946419883519,
    5.891344370087609,
    5.873982748948038,
    5.888314000796527,
    5.8851088411174715,
    5.9786813938990235,
    5.971884265076369,
    5.9679231129121035,
    5.967362361960113,
    5.979047815082595
  ],
  "A": {
    "n": 10,
    "mean": 9.451154084969312,
    "median": 9.463776504970156,
    "stdev": 0.03905521569279476,
    "cv": 0.004132322395939604
  },
  "B": {
    "n": 10,
    "mean": 5.929159532976337,
    "median": 5.929353366023861,
    "stdev": 0.046560039004236047,
    "cv": 0.007852721578038515
  },
  "relative_time_change_pct": -37.26523258777672,
  "stage_means": {
    "A1": 9.475266683008522,
    "B1": 5.885339276166633,
    "B2": 5.972979789786041,
    "A2": 9.427041486930102
  },
  "A_process_drift_pct": -0.5089587205487245,
  "B_process_drift_pct": 1.489132733168308,
  "process_pair_B_minus_A_s": [
    -3.5899274068418894,
    -3.454061697144062
  ],
  "ordinal_pair_B_minus_A_s": [
    -3.5746383341029286,
    -3.5919513539411128,
    -3.6209929790347815,
    -3.5811244142241776,
    -3.5809299529064447,
    -3.47642112406902,
    -3.493083990877494,
    -3.428171325009316,
    -3.401029435917735,
    -3.471602609846741
  ],
  "ordinal_pair_note": "Same repeat index only; not ten independent process pairs",
  "same": 40960,
  "total": 40960,
  "descriptive_cluster_bootstrap_decrease_pct": {
    "percentiles": [
      36.63993313207398,
      37.88734952737014
    ],
    "resampling_unit": "paired process block",
    "blocks": 2,
    "draws": 10000,
    "seed": 20261031,
    "interpretation": "Descriptive sensitivity only; two blocks give a degenerate/very weak CI; not hardware-controlled inference"
  }
}
```

### load3_b4_l32_g512

```json
{
  "A_times": [
    19.087814965983853,
    19.082798422081396,
    19.072992573026568,
    19.075953841907904,
    19.081277576973662,
    19.05049689905718,
    19.054486140841618,
    19.062909194035456,
    19.00787961902097,
    19.05288738803938
  ],
  "B_times": [
    11.8824555168394,
    11.89668165706098,
    11.894920643186197,
    11.887218469986692,
    11.88558218604885,
    11.916473689954728,
    11.943038356956095,
    11.93195366486907,
    11.941129881888628,
    11.926869780058041
  ],
  "A": {
    "n": 10,
    "mean": 19.0629496620968,
    "median": 19.06795088353101,
    "stdev": 0.02352020636521383,
    "cv": 0.001233817786970265
  },
  "B": {
    "n": 10,
    "mean": 11.910632384684869,
    "median": 11.906577673507854,
    "stdev": 0.023906662427787932,
    "cv": 0.0020071698676997203
  },
  "relative_time_change_pct": -37.51946789028673,
  "stage_means": {
    "A1": 19.080167475994678,
    "B1": 11.889371694624424,
    "B2": 11.931893074745313,
    "A2": 19.04573184819892
  },
  "A_process_drift_pct": -0.1804786453739604,
  "B_process_drift_pct": 0.3576419445286083,
  "process_pair_B_minus_A_s": [
    -7.190795781370253,
    -7.113838773453606
  ],
  "ordinal_pair_B_minus_A_s": [
    -7.205359449144453,
    -7.186116765020415,
    -7.178071929840371,
    -7.1887353719212115,
    -7.195695390924811,
    -7.134023209102452,
    -7.111447783885524,
    -7.1309555291663855,
    -7.066749737132341,
    -7.126017607981339
  ],
  "ordinal_pair_note": "Same repeat index only; not ten independent process pairs",
  "same": 40960,
  "total": 40960,
  "descriptive_cluster_bootstrap_decrease_pct": {
    "percentiles": [
      37.35135425697141,
      37.68727811439394
    ],
    "resampling_unit": "paired process block",
    "blocks": 2,
    "draws": 10000,
    "seed": 20261031,
    "interpretation": "Descriptive sensitivity only; two blocks give a degenerate/very weak CI; not hardware-controlled inference"
  }
}
```

### load4_b4_l512_g64

```json
{
  "A_times": [
    2.473641686141491,
    2.4701226868201047,
    2.470905778929591,
    2.471718770917505,
    2.4757911330088973,
    2.510576363885775,
    2.5039398439694196,
    2.477737057954073,
    2.479618253884837,
    2.4842507978901267
  ],
  "B_times": [
    1.5049516311846673,
    1.5122410310432315,
    1.5134739649947733,
    1.5094763541128486,
    1.5091641729231924,
    1.5154444409999996,
    1.5149096788372844,
    1.5151530399452895,
    1.514749018009752,
    1.513757845852524
  ],
  "A": {
    "n": 10,
    "mean": 2.481830237340182,
    "median": 2.476764095481485,
    "stdev": 0.01416119907887575,
    "cv": 0.005705949933969915
  },
  "B": {
    "n": 10,
    "mean": 1.5123321177903564,
    "median": 1.5136159054236487,
    "stdev": 0.003434094429031385,
    "cv": 0.0022707276983900096
  },
  "relative_time_change_pct": -39.06383704104003,
  "stage_means": {
    "A1": 2.4724360111635177,
    "B1": 1.5098614308517426,
    "B2": 1.5148028047289699,
    "A2": 2.491224463516846
  },
  "A_process_drift_pct": 0.7599166275080504,
  "B_process_drift_pct": 0.3272733362319036,
  "process_pair_B_minus_A_s": [
    -0.9625745803117751,
    -0.9764216587878762
  ],
  "ordinal_pair_B_minus_A_s": [
    -0.9686900549568236,
    -0.9578816557768732,
    -0.9574318139348179,
    -0.9622424168046564,
    -0.9666269600857049,
    -0.9951319228857756,
    -0.9890301651321352,
    -0.9625840180087835,
    -0.964869235875085,
    -0.9704929520376027
  ],
  "ordinal_pair_note": "Same repeat index only; not ten independent process pairs",
  "same": 5120,
  "total": 5120,
  "descriptive_cluster_bootstrap_decrease_pct": {
    "percentiles": [
      38.932234280910336,
      39.19444727230511
    ],
    "resampling_unit": "paired process block",
    "blocks": 2,
    "draws": 10000,
    "seed": 20261031,
    "interpretation": "Descriptive sensitivity only; two blocks give a degenerate/very weak CI; not hardware-controlled inference"
  }
}
```

Bootstrap 以完整进程配对为抽样单位，只有两个 AB 配对。保留描述性95%区间，但样本不足以支持稳定的统计推断；不能把进程内五次重复当作五个独立环境实验。

## B1 / B8 短窗口画像

包含 prefill；设备 Self 为累计活动时长，busy 为区间并集。模块 Total 嵌套，类别、角色、Direct 三视图不可相加。partial 的已知时长标 *；缺失不补零。

### profile-B1

无 Profiler timing：0.189792s；带采集：0.386065s。
每 token 按8个生成步骤归一，包含 prefill；B8 也不除以64。

```json
{
  "timeline": {
    "window_start_us": 2595925746685.409,
    "window_end_us": 2595926152341.416,
    "window_us": 405656.0068359375,
    "any_device_busy_us": 53282.2744140625,
    "device_idle_us": 352373.732421875,
    "device_busy_fraction": 0.13134841717162554,
    "kernel_busy_us": 52309.93310546875,
    "activity_counts": {
      "gpu_memcpy": 387,
      "kernel": 4332
    },
    "exact_duplicates_removed": 0,
    "host_runtime_api_count": 6880,
    "host_runtime_api_counts": {
      "hipMemcpyWithStream": 2,
      "hipLaunchKernel": 1967,
      "hipExtModuleLaunchKernel": 1717,
      "hipPointerGetAttribute": 2160,
      "hipModuleLaunchKernel": 648,
      "hipMemcpyAsync": 385,
      "hipDeviceSynchronize": 1
    },
    "host_runtime_union_us": 37071.9404296875,
    "idle_gap_count": 4424,
    "idle_gap_median_us": 49.43994140625,
    "idle_gap_p90_us": 183.1843261718753,
    "idle_gap_p99_us": 218.16618652343735,
    "largest_idle_gaps": [
      {
        "start_us": 2595926131910.338,
        "end_us": 2595926152341.416,
        "duration_us": 20431.078125
      },
      {
        "start_us": 2595925746685.409,
        "end_us": 2595925751379.303,
        "duration_us": 4693.89404296875
      },
      {
        "start_us": 2595925751797.703,
        "end_us": 2595925752181.223,
        "duration_us": 383.52001953125
      },
      {
        "start_us": 2595925752436.263,
        "end_us": 2595925752710.183,
        "duration_us": 273.919921875
      },
      {
        "start_us": 2595925755418.182,
        "end_us": 2595925755690.342,
        "duration_us": 272.15966796875
      },
      {
        "start_us": 2595925751381.3833,
        "end_us": 2595925751649.223,
        "duration_us": 267.83984375
      },
      {
        "start_us": 2595926050943.719,
        "end_us": 2595926051194.919,
        "duration_us": 251.19970703125
      },
      {
        "start_us": 2595925811899.5977,
        "end_us": 2595925812126.798,
        "duration_us": 227.2001953125
      },
      {
        "start_us": 2595926011897.4956,
        "end_us": 2595926012123.094,
        "duration_us": 225.5986328125
      },
      {
        "start_us": 2595925823894.417,
        "end_us": 2595925824119.057,
        "duration_us": 224.64013671875
      },
      {
        "start_us": 2595925806778.64,
        "end_us": 2595925807003.12,
        "duration_us": 224.47998046875
      },
      {
        "start_us": 2595925763898.178,
        "end_us": 2595925764122.498,
        "duration_us": 224.31982421875
      },
      {
        "start_us": 2595925971875.496,
        "end_us": 2595925972099.816,
        "duration_us": 224.31982421875
      },
      {
        "start_us": 2595925872797.758,
        "end_us": 2595925873021.758,
        "duration_us": 224.0
      },
      {
        "start_us": 2595925877926.5557,
        "end_us": 2595925878150.395,
        "duration_us": 223.83935546875
      },
      {
        "start_us": 2595926023791.25,
        "end_us": 2595926024014.77,
        "duration_us": 223.52001953125
      },
      {
        "start_us": 2595925907936.868,
        "end_us": 2595925908160.228,
        "duration_us": 223.35986328125
      },
      {
        "start_us": 2595925835902.573,
        "end_us": 2595925836125.932,
        "duration_us": 223.35888671875
      },
      {
        "start_us": 2595925830755.855,
        "end_us": 2595925830979.055,
        "duration_us": 223.2001953125
      },
      {
        "start_us": 2595925988877.409,
        "end_us": 2595925989100.449,
        "duration_us": 223.0400390625
      }
    ],
    "decode_bubble_status": "Unknown: no explicit prefill/decode boundaries in this profiler; gaps cannot be called decode bubbles",
    "scope": "contest_generate including logging/sync; captured timeline occupancy, not physical device utilization"
  },
  "module_report": {
    "cpu_definition": "sum of per-call synchronous module scope durations; self subtracts union of direct child module ranges",
    "module_ops_definition": "nearest-module synchronous CPU events with scope=FUNCTION; total may nest, self subtracts direct CPU children",
    "dcu_definition": "unique raw device activity duration via linked_correlation_id -> unique CPU event id -> native cpu_parent module",
    "dcu_duration_is_wall_time": false,
    "cpu_pct_denominator_us": 378669.7,
    "cpu_pct_denominator": "union of root module intervals per thread/node, summed across threads/nodes",
    "dcu_pct_denominator_us": null,
    "dcu_pct_denominator": "sum of unique captured non-annotation device activity durations, including outside-module activities; blank for partial/unavailable",
    "dcu_status": "partial",
    "cpu_tree_available": true,
    "cpu_link_policy": "kineto_frontend_linked_id_zero",
    "raw_kineto_available": true,
    "module_invocations": 2424,
    "module_paths": 303,
    "event_counts": {
      "unique_device_events": 4719,
      "unique_cpu_links": 3462,
      "outside_module_events": 27,
      "excluded_device_annotations": 1761,
      "owned_device_events": 3435,
      "operator_linked_device_events": 3435,
      "missing_cpu_links": 1049,
      "cpu_id_collision_events": 538,
      "ambiguous_cpu_links": 208,
      "namespace_resolved_device_events": 330
    },
    "effective_sort": "dcu_self_us",
    "hierarchy": {
      "coverage": {
        "cpu_link_event_rate": 0.733630006357279,
        "module_event_rate": 0.7279084551811824,
        "cpu_link_duration_rate": 0.8896592771664235,
        "module_duration_rate": 0.8857225044833469,
        "durations_us": {
          "captured_us": 53282.2229999999,
          "outside_module_us": 209.76,
          "cpu_linked_us": 47403.0240000001,
          "owned_us": 47193.264000000105,
          "function_linked_us": 47193.264000000105,
          "missing_cpu_links_us": 3037.278999999985,
          "ambiguous_cpu_links_us": 2841.92
        }
      },
      "accounting": {
        "status": "pass",
        "checks": {
          "device_count_balanced": true,
          "kernel_count_balanced": true,
          "kernel_duration_balanced": true,
          "module_self_balanced": true,
          "hierarchy_module_self_balanced": true,
          "category_self_balanced": true,
          "operator_self_balanced": true,
          "hierarchy_operator_self_balanced": true,
          "operator_self_not_exceeding_module": true
        },
        "module_self_us": 47193.26400000002,
        "operator_self_us": 47193.263999999996,
        "kernel_duration_us": 53282.22299999998,
        "kernel_events": 4719,
        "module_duration_without_function_link_us": 1.0913936421275139e-10
      },
      "categories": 10,
      "grouped_nodes": 284,
      "expand": null,
      "cpu_group_definition": "per-thread/node interval union; Self excludes direct child modules or CPU events",
      "device_definition": "unique correlated device activities; categories deduplicate each activity by module type"
    }
  },
  "kernel_launch_api_count": 4332
}
```

|实际模块类型|CPU Self us/step|DCU Self us/step|
|---|---:|---:|
|Linear|12223.444|4590.298*|
|ProGenAttention|19545.978|909.440*|
|ProGenBlock|3757.675|199.760*|
|LayerNorm|2564.597|188.560*|
|Embedding|105.933|6.580*|
|FusedNewGELU|3148.555|2.300*|
|ProGenModel|932.679|2.220*|
|ProGenForCausalLM|121.602|0.000*|
|ProGenMLP|2899.280|0.000*|
|Dropout|2033.971|n/a|

实际路径角色排序及 Direct 算子排序（保留原生名称）：

```json
{
  "roles": [
    {
      "group": "Linear / fc_in",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 25624.395999999633,
      "dcu_self_us": 12806.716000000002,
      "cpu_total_us": 25624.395999999633,
      "dcu_total_us": 12806.716000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 3203.049499999954,
      "dcu_self_us_per_generation_step": 1600.8395000000003
    },
    {
      "group": "Linear / fc_out",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 26970.26400000011,
      "dcu_self_us": 10951.675000000003,
      "cpu_total_us": 26970.26400000011,
      "dcu_total_us": 10951.675000000003,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 3371.2830000000135,
      "dcu_self_us_per_generation_step": 1368.9593750000004
    },
    {
      "group": "Linear / qkv_proj",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 20913.71099999964,
      "dcu_self_us": 8266.557999999999,
      "cpu_total_us": 20913.71099999964,
      "dcu_total_us": 8266.557999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2614.213874999955,
      "dcu_self_us_per_generation_step": 1033.3197499999999
    },
    {
      "group": "ProGenAttention / attn",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 156367.82000000056,
      "dcu_self_us": 7275.518000000002,
      "cpu_total_us": 208592.77399999998,
      "dcu_total_us": 20116.793,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 19545.97750000007,
      "dcu_self_us_per_generation_step": 909.4397500000002
    },
    {
      "group": "Linear / out_proj",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 23233.8389999998,
      "dcu_self_us": 4574.717000000001,
      "cpu_total_us": 23233.8389999998,
      "dcu_total_us": 4574.717000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2904.229874999975,
      "dcu_self_us_per_generation_step": 571.8396250000001
    },
    {
      "group": "LayerNorm / ln_1",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 19785.571999999847,
      "dcu_self_us": 1453.28,
      "cpu_total_us": 19785.571999999847,
      "dcu_total_us": 1453.28,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2473.196499999981,
      "dcu_self_us_per_generation_step": 181.66
    },
    {
      "group": "Linear / lm_head",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1045.3439999999973,
      "dcu_self_us": 122.72,
      "cpu_total_us": 1045.3439999999973,
      "dcu_total_us": 122.72,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 130.66799999999967,
      "dcu_self_us_per_generation_step": 15.34
    },
    {
      "group": "ProGenBlock / 0",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1086.9450000000543,
      "dcu_self_us": 64.16,
      "cpu_total_us": 14046.45100000002,
      "dcu_total_us": 1759.3600000000006,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 135.86812500000678,
      "dcu_self_us_per_generation_step": 8.02
    },
    {
      "group": "ProGenBlock / 4",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1118.7059999998419,
      "dcu_self_us": 64.0,
      "cpu_total_us": 13494.009999999955,
      "dcu_total_us": 1659.1999999999996,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.83824999998023,
      "dcu_self_us_per_generation_step": 8.0
    },
    {
      "group": "ProGenBlock / 7",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1125.0420000000413,
      "dcu_self_us": 63.84000000000001,
      "cpu_total_us": 13638.248000000058,
      "dcu_total_us": 1769.12,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 140.63025000000516,
      "dcu_self_us_per_generation_step": 7.980000000000001
    },
    {
      "group": "ProGenBlock / 19",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1102.913999999888,
      "dcu_self_us": 63.84,
      "cpu_total_us": 13613.299999999894,
      "dcu_total_us": 1820.159,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.864249999986,
      "dcu_self_us_per_generation_step": 7.98
    },
    {
      "group": "ProGenBlock / 13",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1114.9239999998608,
      "dcu_self_us": 63.680000000000014,
      "cpu_total_us": 13573.448999999906,
      "dcu_total_us": 1683.9979999999998,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.3654999999826,
      "dcu_self_us_per_generation_step": 7.960000000000002
    },
    {
      "group": "ProGenBlock / 8",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1119.8429999999644,
      "dcu_self_us": 63.68000000000001,
      "cpu_total_us": 13597.880000000012,
      "dcu_total_us": 1765.6000000000006,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.98037499999555,
      "dcu_self_us_per_generation_step": 7.960000000000001
    },
    {
      "group": "ProGenBlock / 11",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1118.412999999935,
      "dcu_self_us": 63.52000000000001,
      "cpu_total_us": 13561.978999999948,
      "dcu_total_us": 1741.9189999999992,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.80162499999187,
      "dcu_self_us_per_generation_step": 7.940000000000001
    },
    {
      "group": "ProGenBlock / 25",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1115.35300000009,
      "dcu_self_us": 63.52,
      "cpu_total_us": 13593.768000000011,
      "dcu_total_us": 1800.32,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.41912500001126,
      "dcu_self_us_per_generation_step": 7.94
    },
    {
      "group": "ProGenBlock / 1",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1117.5830000002316,
      "dcu_self_us": 63.36000000000001,
      "cpu_total_us": 13717.550999999992,
      "dcu_total_us": 1627.5189999999993,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.69787500002894,
      "dcu_self_us_per_generation_step": 7.920000000000001
    },
    {
      "group": "ProGenBlock / 15",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1120.5940000001501,
      "dcu_self_us": 63.20000000000002,
      "cpu_total_us": 13574.168000000056,
      "dcu_total_us": 1671.8400000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 140.07425000001876,
      "dcu_self_us_per_generation_step": 7.900000000000002
    },
    {
      "group": "ProGenBlock / 2",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1119.2400000001253,
      "dcu_self_us": 63.04000000000001,
      "cpu_total_us": 13645.66800000006,
      "dcu_total_us": 1817.118,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.90500000001566,
      "dcu_self_us_per_generation_step": 7.880000000000002
    },
    {
      "group": "ProGenBlock / 12",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1109.8339999999807,
      "dcu_self_us": 63.040000000000006,
      "cpu_total_us": 13577.627999999968,
      "dcu_total_us": 1737.7599999999995,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 138.7292499999976,
      "dcu_self_us_per_generation_step": 7.880000000000001
    },
    {
      "group": "ProGenBlock / 22",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1100.9420000000682,
      "dcu_self_us": 62.88000000000002,
      "cpu_total_us": 13567.589000000022,
      "dcu_total_us": 1787.999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.61775000000853,
      "dcu_self_us_per_generation_step": 7.860000000000002
    },
    {
      "group": "ProGenBlock / 21",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1124.8420000000115,
      "dcu_self_us": 62.88,
      "cpu_total_us": 13520.11,
      "dcu_total_us": 1780.799999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 140.60525000000143,
      "dcu_self_us_per_generation_step": 7.86
    },
    {
      "group": "ProGenBlock / 5",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1119.5110000000313,
      "dcu_self_us": 62.24,
      "cpu_total_us": 13658.907999999989,
      "dcu_total_us": 1807.039999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.93887500000392,
      "dcu_self_us_per_generation_step": 7.78
    },
    {
      "group": "ProGenBlock / 20",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1114.0009999999893,
      "dcu_self_us": 62.080000000000005,
      "cpu_total_us": 13512.970000000016,
      "dcu_total_us": 1734.0799999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.25012499999866,
      "dcu_self_us_per_generation_step": 7.760000000000001
    },
    {
      "group": "ProGenBlock / 26",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1124.043000000107,
      "dcu_self_us": 62.08,
      "cpu_total_us": 13591.768000000011,
      "dcu_total_us": 1689.599,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 140.50537500001337,
      "dcu_self_us_per_generation_step": 7.76
    },
    {
      "group": "ProGenBlock / 17",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1103.400999999969,
      "dcu_self_us": 58.88000000000001,
      "cpu_total_us": 13554.358000000037,
      "dcu_total_us": 1821.1199999999994,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.92512499999611,
      "dcu_self_us_per_generation_step": 7.360000000000001
    },
    {
      "group": "ProGenBlock / 10",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1106.5359999999055,
      "dcu_self_us": 58.559999999999995,
      "cpu_total_us": 13581.320999999989,
      "dcu_total_us": 1803.3580000000006,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 138.31699999998818,
      "dcu_self_us_per_generation_step": 7.319999999999999
    },
    {
      "group": "ProGenBlock / 24",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1101.2630000000936,
      "dcu_self_us": 56.00000000000001,
      "cpu_total_us": 13516.479000000065,
      "dcu_total_us": 1630.718,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.6578750000117,
      "dcu_self_us_per_generation_step": 7.000000000000001
    },
    {
      "group": "ProGenBlock / 18",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1131.0029999998878,
      "dcu_self_us": 55.519999999999996,
      "cpu_total_us": 13565.988999999958,
      "dcu_total_us": 1665.1200000000008,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 141.37537499998598,
      "dcu_self_us_per_generation_step": 6.9399999999999995
    },
    {
      "group": "LayerNorm / ln_f",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 731.2030000000523,
      "dcu_self_us": 55.2,
      "cpu_total_us": 731.2030000000523,
      "dcu_total_us": 55.2,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 91.40037500000653,
      "dcu_self_us_per_generation_step": 6.9
    },
    {
      "group": "ProGenBlock / 16",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1100.7739999998157,
      "dcu_self_us": 54.24000000000001,
      "cpu_total_us": 13598.008999999955,
      "dcu_total_us": 1799.0389999999998,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.59674999997696,
      "dcu_self_us_per_generation_step": 6.780000000000001
    },
    {
      "group": "Embedding / wte",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 847.4620000000577,
      "dcu_self_us": 52.63999999999999,
      "cpu_total_us": 847.4620000000577,
      "dcu_total_us": 52.63999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 105.93275000000722,
      "dcu_self_us_per_generation_step": 6.579999999999999
    },
    {
      "group": "ProGenBlock / 14",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1112.0529999998835,
      "dcu_self_us": 51.040000000000006,
      "cpu_total_us": 13557.248999999996,
      "dcu_total_us": 1762.079,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.00662499998543,
      "dcu_self_us_per_generation_step": 6.380000000000001
    },
    {
      "group": "ProGenBlock / 3",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1122.7329999998983,
      "dcu_self_us": 49.60000000000001,
      "cpu_total_us": 13603.568999999963,
      "dcu_total_us": 1821.9199999999998,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 140.3416249999873,
      "dcu_self_us_per_generation_step": 6.200000000000001
    },
    {
      "group": "ProGenBlock / 23",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1098.0939999999973,
      "dcu_self_us": 46.720000000000006,
      "cpu_total_us": 13589.139999999948,
      "dcu_total_us": 1635.8390000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.26174999999967,
      "dcu_self_us_per_generation_step": 5.840000000000001
    },
    {
      "group": "ProGenBlock / 6",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1116.4499999998297,
      "dcu_self_us": 46.400000000000006,
      "cpu_total_us": 13654.996999999912,
      "dcu_total_us": 1695.3590000000004,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.55624999997872,
      "dcu_self_us_per_generation_step": 5.800000000000001
    },
    {
      "group": "ProGenBlock / 9",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1116.36199999995,
      "dcu_self_us": 46.08,
      "cpu_total_us": 13608.38999999997,
      "dcu_total_us": 1656.9599999999994,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 139.54524999999376,
      "dcu_self_us_per_generation_step": 5.76
    },
    {
      "group": "FusedNewGELU / act",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 25188.44200000045,
      "dcu_self_us": 18.4,
      "cpu_total_us": 25188.44200000045,
      "dcu_total_us": 18.4,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 22,
      "cpu_self_us_per_generation_step": 3148.5552500000563,
      "dcu_self_us_per_generation_step": 2.3
    },
    {
      "group": "ProGenModel / transformer",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 7461.43200000019,
      "dcu_self_us": 17.76,
      "cpu_total_us": 376651.54399999994,
      "dcu_total_us": 47070.54400000009,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 932.6790000000237,
      "dcu_self_us_per_generation_step": 2.22
    },
    {
      "group": "ProGenForCausalLM / <root>",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 972.8120000000345,
      "dcu_self_us": 0.0,
      "cpu_total_us": 378669.7,
      "dcu_total_us": 47193.264000000105,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 121.60150000000431,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenMLP / mlp",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 23194.239000000147,
      "dcu_self_us": 0.0,
      "cpu_total_us": 108875.2010000003,
      "dcu_total_us": 23776.790999999994,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2899.2798750000184,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Dropout / drop",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 296.50099999994563,
      "dcu_self_us": null,
      "cpu_total_us": 296.50099999994563,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 37.062624999993204,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Dropout / resid_dropout",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 8077.403999999991,
      "dcu_self_us": null,
      "cpu_total_us": 8077.403999999991,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 1009.6754999999989,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Dropout / dropout",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 7897.859999999961,
      "dcu_self_us": null,
      "cpu_total_us": 7897.859999999961,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 987.2324999999951,
      "dcu_self_us_per_generation_step": null
    }
  ],
  "direct": [
    {
      "group": "Linear / aten::addmm",
      "rows": 55,
      "calls": 440,
      "cpu_self_us": 19286.25200000134,
      "dcu_self_us": 23881.110999999997,
      "cpu_total_us": 28122.246000000283,
      "dcu_total_us": 23881.110999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2410.7815000001674,
      "dcu_self_us_per_generation_step": 2985.1388749999996
    },
    {
      "group": "Linear / aten::mm",
      "rows": 54,
      "calls": 432,
      "cpu_self_us": 12818.508000000184,
      "dcu_self_us": 12841.275,
      "cpu_total_us": 17266.617999999944,
      "dcu_total_us": 12841.275,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 1602.313500000023,
      "dcu_self_us_per_generation_step": 1605.159375
    },
    {
      "group": "ProGenAttention / aten::cat",
      "rows": 27,
      "calls": 378,
      "cpu_self_us": 6021.64300000004,
      "dcu_self_us": 3562.080000000001,
      "cpu_total_us": 8265.410000000062,
      "dcu_total_us": 3562.080000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 752.705375000005,
      "dcu_self_us_per_generation_step": 445.2600000000001
    },
    {
      "group": "ProGenAttention / aten::bmm",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 10007.567999999505,
      "dcu_self_us": 2019.0390000000004,
      "cpu_total_us": 12578.30499999967,
      "dcu_total_us": 2019.0390000000004,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 1250.945999999938,
      "dcu_self_us_per_generation_step": 252.37987500000006
    },
    {
      "group": "ProGenBlock / aten::add",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 6331.9989999999525,
      "dcu_self_us": 1598.0800000000002,
      "cpu_total_us": 8775.812999999704,
      "dcu_total_us": 1598.0800000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 791.4998749999941,
      "dcu_self_us_per_generation_step": 199.76000000000002
    },
    {
      "group": "LayerNorm / aten::native_layer_norm",
      "rows": 28,
      "calls": 224,
      "cpu_self_us": 4017.3469999994777,
      "dcu_self_us": 1508.4800000000002,
      "cpu_total_us": 9965.412999999571,
      "dcu_total_us": 1508.4800000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 502.1683749999347,
      "dcu_self_us_per_generation_step": 188.56000000000003
    },
    {
      "group": "ProGenAttention / aten::_softmax",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 2419.2730000002884,
      "dcu_self_us": 928.64,
      "cpu_total_us": 3482.309000000365,
      "dcu_total_us": 928.64,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 302.40912500003606,
      "dcu_self_us_per_generation_step": 116.08
    },
    {
      "group": "ProGenAttention / aten::tril",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 314.89099999997416,
      "dcu_self_us": 237.43900000000002,
      "cpu_total_us": 419.3309999999765,
      "dcu_total_us": 237.43900000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 3,
      "cpu_self_us_per_generation_step": 39.36137499999677,
      "dcu_self_us_per_generation_step": 29.679875000000003
    },
    {
      "group": "ProGenAttention / aten::add_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 281.81899999999587,
      "dcu_self_us": 112.96000000000001,
      "cpu_total_us": 391.73000000001775,
      "dcu_total_us": 112.96000000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 35.22737499999948,
      "dcu_self_us_per_generation_step": 14.120000000000001
    },
    {
      "group": "ProGenAttention / aten::fill_",
      "rows": 27,
      "calls": 54,
      "cpu_self_us": 350.26900000002206,
      "dcu_self_us": 106.24000000000002,
      "cpu_total_us": 579.5900000000038,
      "dcu_total_us": 106.24000000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 43.78362500000276,
      "dcu_self_us_per_generation_step": 13.280000000000003
    },
    {
      "group": "ProGenAttention / aten::copy_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 322.2609999999877,
      "dcu_self_us": 103.83999999999997,
      "cpu_total_us": 464.70099999998274,
      "dcu_total_us": 103.83999999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 40.28262499999846,
      "dcu_self_us_per_generation_step": 12.979999999999997
    },
    {
      "group": "ProGenAttention / aten::masked_fill_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 227.36100000001898,
      "dcu_self_us": 60.63999999999999,
      "cpu_total_us": 325.7509999999893,
      "dcu_total_us": 60.63999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 28.420125000002372,
      "dcu_self_us_per_generation_step": 7.579999999999999
    },
    {
      "group": "ProGenAttention / aten::logical_not",
      "rows": 27,
      "calls": 54,
      "cpu_self_us": 295.1200000000099,
      "dcu_self_us": 60.480000000000004,
      "cpu_total_us": 1049.732000000029,
      "dcu_total_us": 60.480000000000004,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 36.89000000000124,
      "dcu_self_us_per_generation_step": 7.5600000000000005
    },
    {
      "group": "ProGenAttention / hipPointerGetAttribute",
      "rows": 27,
      "calls": 1728,
      "cpu_self_us": 1189.0420000000013,
      "dcu_self_us": 57.120000000000005,
      "cpu_total_us": 1189.0420000000013,
      "dcu_total_us": 57.120000000000005,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 18,
      "cpu_self_us_per_generation_step": 148.63025000000016,
      "dcu_self_us_per_generation_step": 7.140000000000001
    },
    {
      "group": "Embedding / aten::index_select",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 137.3099999999904,
      "dcu_self_us": 52.63999999999999,
      "cpu_total_us": 269.82000000001426,
      "dcu_total_us": 52.63999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 17.1637499999988,
      "dcu_self_us_per_generation_step": 6.579999999999999
    },
    {
      "group": "ProGenAttention / hipModuleLaunchKernel",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 3386.9189999994815,
      "dcu_self_us": 27.04,
      "cpu_total_us": 3386.9189999994815,
      "dcu_total_us": 27.04,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 23,
      "cpu_self_us_per_generation_step": 423.3648749999352,
      "dcu_self_us_per_generation_step": 3.38
    },
    {
      "group": "ProGenModel / aten::arange",
      "rows": 1,
      "calls": 16,
      "cpu_self_us": 128.89999999983047,
      "dcu_self_us": 17.76,
      "cpu_total_us": 537.9109999999419,
      "dcu_total_us": 17.76,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 16.11249999997881,
      "dcu_self_us_per_generation_step": 2.22
    },
    {
      "group": "FusedNewGELU / hipPointerGetAttribute",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 414.5019999999313,
      "dcu_self_us": 10.24,
      "cpu_total_us": 414.5019999999313,
      "dcu_total_us": 10.24,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 24,
      "cpu_self_us_per_generation_step": 51.81274999999141,
      "dcu_self_us_per_generation_step": 1.28
    },
    {
      "group": "FusedNewGELU / hipModuleLaunchKernel",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 1560.976999999726,
      "dcu_self_us": 8.16,
      "cpu_total_us": 1560.976999999726,
      "dcu_total_us": 8.16,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 25,
      "cpu_self_us_per_generation_step": 195.12212499996576,
      "dcu_self_us_per_generation_step": 1.02
    },
    {
      "group": "ProGenModel / aten::view",
      "rows": 1,
      "calls": 24,
      "cpu_self_us": 35.12000000005355,
      "dcu_self_us": null,
      "cpu_total_us": 35.12000000005355,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 4.390000000006694,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::empty",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 54.88000000001921,
      "dcu_self_us": null,
      "cpu_total_us": 54.88000000001921,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 6.860000000002401,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::resize_",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 40.57000000005428,
      "dcu_self_us": null,
      "cpu_total_us": 40.57000000005428,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 5.071250000006785,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / hipLaunchKernel",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 88.41100000006918,
      "dcu_self_us": null,
      "cpu_total_us": 88.41100000006918,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 11.051375000008647,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::unsqueeze",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 18.9900000000016,
      "dcu_self_us": null,
      "cpu_total_us": 29.10999999998603,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 2.3737500000002,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::as_strided",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 10.11999999998443,
      "dcu_self_us": null,
      "cpu_total_us": 10.11999999998443,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 1.2649999999980537,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::embedding",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 39.02999999994063,
      "dcu_self_us": 0.0,
      "cpu_total_us": 332.34999999998035,
      "dcu_total_us": 52.63999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 4.8787499999925785,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Embedding / aten::reshape",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 9.040000000048167,
      "dcu_self_us": null,
      "cpu_total_us": 17.2699999999968,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 1.1300000000060209,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::view",
      "rows": 1,
      "calls": 16,
      "cpu_self_us": 14.459999999977299,
      "dcu_self_us": null,
      "cpu_total_us": 14.459999999977299,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 1.8074999999971624,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::empty",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 38.47999999999229,
      "dcu_self_us": null,
      "cpu_total_us": 38.47999999999229,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 4.809999999999036,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::resize_",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 35.86000000003696,
      "dcu_self_us": null,
      "cpu_total_us": 35.86000000003696,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 4.48250000000462,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / hipLaunchKernel",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 58.169999999994616,
      "dcu_self_us": null,
      "cpu_total_us": 58.169999999994616,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 7.271249999999327,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Dropout / aten::dropout",
      "rows": 55,
      "calls": 440,
      "cpu_self_us": 256.0700000006145,
      "dcu_self_us": null,
      "cpu_total_us": 256.0700000006145,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 55,
      "cpu_self_us_per_generation_step": 32.008750000076816,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "LayerNorm / aten::layer_norm",
      "rows": 28,
      "calls": 224,
      "cpu_self_us": 769.7430000004861,
      "dcu_self_us": 0.0,
      "cpu_total_us": 10735.156000000057,
      "dcu_total_us": 1508.4800000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 96.21787500006076,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "LayerNorm / aten::empty",
      "rows": 28,
      "calls": 672,
      "cpu_self_us": 3407.739999999576,
      "dcu_self_us": null,
      "cpu_total_us": 3407.739999999576,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 28,
      "cpu_self_us_per_generation_step": 425.967499999947,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "LayerNorm / hipLaunchKernel",
      "rows": 28,
      "calls": 224,
      "cpu_self_us": 2085.1759999999013,
      "dcu_self_us": null,
      "cpu_total_us": 2085.1759999999013,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 28,
      "cpu_self_us_per_generation_step": 260.64699999998766,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "LayerNorm / aten::view",
      "rows": 28,
      "calls": 448,
      "cpu_self_us": 455.1500000006163,
      "dcu_self_us": null,
      "cpu_total_us": 455.1500000006163,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 28,
      "cpu_self_us_per_generation_step": 56.893750000077034,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::linear",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 3646.4109999995744,
      "dcu_self_us": 0.0,
      "cpu_total_us": 59899.38200000027,
      "dcu_total_us": 36722.38599999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 455.8013749999468,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Linear / aten::t",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 2744.5080000008747,
      "dcu_self_us": null,
      "cpu_total_us": 5788.744000000657,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 343.06350000010934,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::transpose",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 1692.0609999998487,
      "dcu_self_us": null,
      "cpu_total_us": 3044.2359999997825,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 211.5076249999811,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::as_strided",
      "rows": 109,
      "calls": 1312,
      "cpu_self_us": 1560.5350000001017,
      "dcu_self_us": null,
      "cpu_total_us": 1560.5350000001017,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 195.06687500001271,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::matmul",
      "rows": 54,
      "calls": 432,
      "cpu_self_us": 2239.7970000004243,
      "dcu_self_us": 0.0,
      "cpu_total_us": 20620.97799999986,
      "dcu_total_us": 12841.275,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 279.97462500005304,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Linear / aten::reshape",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 878.502999998811,
      "dcu_self_us": null,
      "cpu_total_us": 1936.9239999996098,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 109.81287499985137,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::view",
      "rows": 109,
      "calls": 1312,
      "cpu_self_us": 1529.0020000007898,
      "dcu_self_us": null,
      "cpu_total_us": 1529.0020000007898,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 191.12525000009873,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / hipExtModuleLaunchKernel",
      "rows": 109,
      "calls": 1285,
      "cpu_self_us": 8046.719999999132,
      "dcu_self_us": null,
      "cpu_total_us": 8046.719999999132,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 1005.8399999998915,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::_unsafe_view",
      "rows": 54,
      "calls": 432,
      "cpu_self_us": 428.06099999978323,
      "dcu_self_us": null,
      "cpu_total_us": 428.06099999978323,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 54,
      "cpu_self_us_per_generation_step": 53.507624999972904,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::split",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 573.5319999997228,
      "dcu_self_us": null,
      "cpu_total_us": 3002.1980000002077,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 71.69149999996534,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::narrow",
      "rows": 27,
      "calls": 648,
      "cpu_self_us": 1082.380999999812,
      "dcu_self_us": null,
      "cpu_total_us": 2428.666000000485,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 135.2976249999765,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::slice",
      "rows": 27,
      "calls": 1944,
      "cpu_self_us": 2938.9150000020163,
      "dcu_self_us": null,
      "cpu_total_us": 4056.9780000007268,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 367.36437500025204,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::as_strided",
      "rows": 27,
      "calls": 3888,
      "cpu_self_us": 2621.9539999996014,
      "dcu_self_us": null,
      "cpu_total_us": 2621.9539999996014,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 327.74424999995017,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::view",
      "rows": 27,
      "calls": 1458,
      "cpu_self_us": 1093.4510000006085,
      "dcu_self_us": null,
      "cpu_total_us": 1093.4510000006085,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 136.68137500007606,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::permute",
      "rows": 27,
      "calls": 864,
      "cpu_self_us": 1360.8729999989882,
      "dcu_self_us": null,
      "cpu_total_us": 2079.36299999975,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 170.10912499987353,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::empty",
      "rows": 27,
      "calls": 513,
      "cpu_self_us": 4194.257999999605,
      "dcu_self_us": null,
      "cpu_total_us": 4194.257999999605,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 524.2822499999506,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::scaled_dot_product_attention",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 1012.5410000003176,
      "dcu_self_us": 0.0,
      "cpu_total_us": 39941.62700000008,
      "dcu_total_us": 3525.4380000000006,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 126.5676250000397,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::_scaled_dot_product_attention_math",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 2396.1860000004854,
      "dcu_self_us": 0.0,
      "cpu_total_us": 38929.08599999976,
      "dcu_total_us": 3525.4380000000006,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 299.52325000006067,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::mul",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 7852.117999998773,
      "dcu_self_us": null,
      "cpu_total_us": 9721.917999999041,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 981.5147499998466,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / hipLaunchKernel",
      "rows": 27,
      "calls": 1215,
      "cpu_self_us": 5965.415000000336,
      "dcu_self_us": null,
      "cpu_total_us": 5965.415000000336,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 745.676875000042,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::ones",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 84.63000000001557,
      "dcu_self_us": 0.0,
      "cpu_total_us": 552.2500000000218,
      "dcu_total_us": 50.399999999999984,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 10.578750000001946,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::zeros_like",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 61.30999999999767,
      "dcu_self_us": 0.0,
      "cpu_total_us": 569.1720000000023,
      "dcu_total_us": 55.84,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 7.663749999999709,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::empty_like",
      "rows": 27,
      "calls": 54,
      "cpu_self_us": 98.43100000000413,
      "dcu_self_us": null,
      "cpu_total_us": 397.89100000000326,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 12.303875000000517,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::empty_strided",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 141.16999999999098,
      "dcu_self_us": null,
      "cpu_total_us": 141.16999999999098,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 17.646249999998872,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::zero_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 56.800999999999476,
      "dcu_self_us": 0.0,
      "cpu_total_us": 318.8810000000012,
      "dcu_total_us": 55.84,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 7.1001249999999345,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::resize_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 110.55100000000675,
      "dcu_self_us": null,
      "cpu_total_us": 110.55100000000675,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 13.818875000000844,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::transpose",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 448.58000000005995,
      "dcu_self_us": null,
      "cpu_total_us": 789.8200000001088,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 56.072500000007494,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::matmul",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 2844.3110000011766,
      "dcu_self_us": 0.0,
      "cpu_total_us": 19347.097000000264,
      "dcu_total_us": 2019.0390000000004,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 355.5388750001471,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::expand",
      "rows": 27,
      "calls": 864,
      "cpu_self_us": 916.7340000001277,
      "dcu_self_us": null,
      "cpu_total_us": 1360.8950000002078,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 114.59175000001596,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::reshape",
      "rows": 27,
      "calls": 864,
      "cpu_self_us": 1498.2629999987184,
      "dcu_self_us": null,
      "cpu_total_us": 2162.8749999994616,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 187.2828749998398,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::_reshape_alias",
      "rows": 27,
      "calls": 270,
      "cpu_self_us": 195.8110000002016,
      "dcu_self_us": null,
      "cpu_total_us": 195.8110000002016,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 24.4763750000252,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / hipExtModuleLaunchKernel",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 2570.7370000001647,
      "dcu_self_us": null,
      "cpu_total_us": 2570.7370000001647,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 321.3421250000206,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::_unsafe_view",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 400.7109999997483,
      "dcu_self_us": null,
      "cpu_total_us": 400.7109999997483,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 50.08887499996854,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::softmax",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 328.79099999946993,
      "dcu_self_us": 0.0,
      "cpu_total_us": 3811.099999999835,
      "dcu_total_us": 928.64,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 41.09887499993374,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::contiguous",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 33.499999999989086,
      "dcu_self_us": 0.0,
      "cpu_total_us": 770.5619999999908,
      "dcu_total_us": 103.83999999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 4.187499999998636,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::clone",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 63.45100000001912,
      "dcu_self_us": 0.0,
      "cpu_total_us": 737.0620000000017,
      "dcu_total_us": 103.83999999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 7.93137500000239,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Linear / aten::expand",
      "rows": 55,
      "calls": 440,
      "cpu_self_us": 1058.8539999995228,
      "dcu_self_us": null,
      "cpu_total_us": 1267.2139999996907,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 55,
      "cpu_self_us_per_generation_step": 132.35674999994035,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / hipLaunchKernel",
      "rows": 55,
      "calls": 55,
      "cpu_self_us": 456.4400000000169,
      "dcu_self_us": null,
      "cpu_total_us": 456.4400000000169,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 55,
      "cpu_self_us_per_generation_step": 57.05500000000211,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "FusedNewGELU / aten::empty_like",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 539.5740000002843,
      "dcu_self_us": null,
      "cpu_total_us": 2769.2390000000014,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 67.44675000003554,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "FusedNewGELU / aten::empty_strided",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 2229.664999999717,
      "dcu_self_us": null,
      "cpu_total_us": 2229.664999999717,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 278.70812499996464,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenBlock / hipLaunchKernel",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 2443.813999999751,
      "dcu_self_us": null,
      "cpu_total_us": 2443.813999999751,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 305.4767499999689,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenForCausalLM / aten::to",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 3.519999999960419,
      "dcu_self_us": null,
      "cpu_total_us": 3.519999999960419,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 0.43999999999505235,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / hipMemcpyAsync",
      "rows": 55,
      "calls": 385,
      "cpu_self_us": 3513.729999999865,
      "dcu_self_us": null,
      "cpu_total_us": 3513.729999999865,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 55,
      "cpu_self_us_per_generation_step": 439.2162499999831,
      "dcu_self_us_per_generation_step": null
    }
  ]
}
```

### profile-B8

无 Profiler timing：0.189363s；带采集：0.380757s。
每 token 按8个生成步骤归一，包含 prefill；B8 也不除以64。

```json
{
  "timeline": {
    "window_start_us": 2595950280348.008,
    "window_end_us": 2595950682365.255,
    "window_us": 402017.2470703125,
    "any_device_busy_us": 72834.64208984375,
    "device_idle_us": 329182.60498046875,
    "device_busy_fraction": 0.18117292882487956,
    "kernel_busy_us": 72811.9619140625,
    "activity_counts": {
      "gpu_memcpy": 2,
      "kernel": 4609
    },
    "exact_duplicates_removed": 0,
    "host_runtime_api_count": 6772,
    "host_runtime_api_counts": {
      "hipMemcpyWithStream": 2,
      "hipLaunchKernel": 2433,
      "hipExtModuleLaunchKernel": 1528,
      "hipPointerGetAttribute": 2160,
      "hipModuleLaunchKernel": 648,
      "hipDeviceSynchronize": 1
    },
    "host_runtime_union_us": 35411.48486328125,
    "idle_gap_count": 4307,
    "idle_gap_median_us": 47.83984375,
    "idle_gap_p90_us": 149.82412109375002,
    "idle_gap_p99_us": 213.42075195312486,
    "largest_idle_gaps": [
      {
        "start_us": 2595950661523.239,
        "end_us": 2595950682365.255,
        "duration_us": 20842.01611328125
      },
      {
        "start_us": 2595950280348.008,
        "end_us": 2595950286629.107,
        "duration_us": 6281.09912109375
      },
      {
        "start_us": 2595950287076.9473,
        "end_us": 2595950287448.627,
        "duration_us": 371.6796875
      },
      {
        "start_us": 2595950351909.144,
        "end_us": 2595950352201.144,
        "duration_us": 292.0
      },
      {
        "start_us": 2595950286631.347,
        "end_us": 2595950286909.587,
        "duration_us": 278.23974609375
      },
      {
        "start_us": 2595950287757.427,
        "end_us": 2595950288010.067,
        "duration_us": 252.64013671875
      },
      {
        "start_us": 2595950431944.2573,
        "end_us": 2595950432169.057,
        "duration_us": 224.7998046875
      },
      {
        "start_us": 2595950385787.854,
        "end_us": 2595950386009.454,
        "duration_us": 221.60009765625
      },
      {
        "start_us": 2595950601791.01,
        "end_us": 2595950602012.45,
        "duration_us": 221.4404296875
      },
      {
        "start_us": 2595950484736.059,
        "end_us": 2595950484957.499,
        "duration_us": 221.43994140625
      },
      {
        "start_us": 2595950473871.605,
        "end_us": 2595950474091.765,
        "duration_us": 220.16015625
      },
      {
        "start_us": 2595950374843.5376,
        "end_us": 2595950375063.378,
        "duration_us": 219.84033203125
      },
      {
        "start_us": 2595950565855.181,
        "end_us": 2595950566074.701,
        "duration_us": 219.52001953125
      },
      {
        "start_us": 2595950591765.253,
        "end_us": 2595950591984.133,
        "duration_us": 218.8798828125
      },
      {
        "start_us": 2595950379879.696,
        "end_us": 2595950380098.256,
        "duration_us": 218.56005859375
      },
      {
        "start_us": 2595950478069.8438,
        "end_us": 2595950478288.244,
        "duration_us": 218.400390625
      },
      {
        "start_us": 2595950369795.379,
        "end_us": 2595950370013.779,
        "duration_us": 218.39990234375
      },
      {
        "start_us": 2595950395889.6113,
        "end_us": 2595950396108.011,
        "duration_us": 218.39990234375
      },
      {
        "start_us": 2595950364754.421,
        "end_us": 2595950364972.501,
        "duration_us": 218.080078125
      },
      {
        "start_us": 2595950576736.1377,
        "end_us": 2595950576954.058,
        "duration_us": 217.92041015625
      }
    ],
    "decode_bubble_status": "Unknown: no explicit prefill/decode boundaries in this profiler; gaps cannot be called decode bubbles",
    "scope": "contest_generate including logging/sync; captured timeline occupancy, not physical device utilization"
  },
  "module_report": {
    "cpu_definition": "sum of per-call synchronous module scope durations; self subtracts union of direct child module ranges",
    "module_ops_definition": "nearest-module synchronous CPU events with scope=FUNCTION; total may nest, self subtracts direct CPU children",
    "dcu_definition": "unique raw device activity duration via linked_correlation_id -> unique CPU event id -> native cpu_parent module",
    "dcu_duration_is_wall_time": false,
    "cpu_pct_denominator_us": 373107.073,
    "cpu_pct_denominator": "union of root module intervals per thread/node, summed across threads/nodes",
    "dcu_pct_denominator_us": null,
    "dcu_pct_denominator": "sum of unique captured non-annotation device activity durations, including outside-module activities; blank for partial/unavailable",
    "dcu_status": "partial",
    "cpu_tree_available": true,
    "cpu_link_policy": "kineto_frontend_linked_id_zero",
    "raw_kineto_available": true,
    "module_invocations": 2424,
    "module_paths": 303,
    "event_counts": {
      "unique_device_events": 4611,
      "unique_cpu_links": 3374,
      "outside_module_events": 27,
      "excluded_device_annotations": 1761,
      "owned_device_events": 3347,
      "operator_linked_device_events": 3347,
      "missing_cpu_links": 1057,
      "cpu_id_collision_events": 480,
      "ambiguous_cpu_links": 180,
      "namespace_resolved_device_events": 300
    },
    "effective_sort": "dcu_self_us",
    "hierarchy": {
      "coverage": {
        "cpu_link_event_rate": 0.731728475384949,
        "module_event_rate": 0.7258729126003036,
        "cpu_link_duration_rate": 0.9013237779345123,
        "module_duration_rate": 0.8978204929458073,
        "durations_us": {
          "captured_us": 72834.4970000002,
          "outside_module_us": 255.16000000000003,
          "cpu_linked_us": 65647.4640000001,
          "owned_us": 65392.30400000011,
          "function_linked_us": 65392.30400000011,
          "missing_cpu_links_us": 3571.997999999977,
          "ambiguous_cpu_links_us": 3615.0349999999985
        }
      },
      "accounting": {
        "status": "pass",
        "checks": {
          "device_count_balanced": true,
          "kernel_count_balanced": true,
          "kernel_duration_balanced": true,
          "module_self_balanced": true,
          "hierarchy_module_self_balanced": true,
          "category_self_balanced": true,
          "operator_self_balanced": true,
          "hierarchy_operator_self_balanced": true,
          "operator_self_not_exceeding_module": true
        },
        "module_self_us": 65392.304000000004,
        "operator_self_us": 65392.30400000007,
        "kernel_duration_us": 72834.49699999999,
        "kernel_events": 4611,
        "module_duration_without_function_link_us": 4.3655745685100555e-11
      },
      "categories": 10,
      "grouped_nodes": 281,
      "expand": null,
      "cpu_group_definition": "per-thread/node interval union; Self excludes direct child modules or CPU events",
      "device_definition": "unique correlated device activities; categories deduplicate each activity by module type"
    }
  },
  "kernel_launch_api_count": 4609
}
```

|实际模块类型|CPU Self us/step|DCU Self us/step|
|---|---:|---:|
|Linear|12032.524|6384.458*|
|ProGenAttention|19390.265|1414.700*|
|LayerNorm|2517.789|223.240*|
|ProGenBlock|3637.024|137.600*|
|Embedding|103.619|9.980*|
|ProGenModel|934.957|2.180*|
|FusedNewGELU|3078.999|1.880*|
|ProGenForCausalLM|119.565|0.000*|
|ProGenMLP|2817.154|0.000*|
|Dropout|2006.488|n/a|

实际路径角色排序及 Direct 算子排序（保留原生名称）：

```json
{
  "roles": [
    {
      "group": "Linear / fc_out",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 27267.157999999945,
      "dcu_self_us": 16254.554,
      "cpu_total_us": 27267.157999999945,
      "dcu_total_us": 16254.554,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 3408.394749999993,
      "dcu_self_us_per_generation_step": 2031.81925
    },
    {
      "group": "Linear / fc_in",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 25863.642000000527,
      "dcu_self_us": 15453.434000000001,
      "cpu_total_us": 25863.642000000527,
      "dcu_total_us": 15453.434000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 3232.955250000066,
      "dcu_self_us_per_generation_step": 1931.6792500000001
    },
    {
      "group": "ProGenAttention / attn",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 155122.11900000006,
      "dcu_self_us": 11317.599,
      "cpu_total_us": 205139.55300000007,
      "dcu_total_us": 30555.357000000007,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 19390.264875000008,
      "dcu_self_us_per_generation_step": 1414.699875
    },
    {
      "group": "Linear / qkv_proj",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 20564.735999999568,
      "dcu_self_us": 9794.079000000002,
      "cpu_total_us": 20564.735999999568,
      "dcu_total_us": 9794.079000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2570.591999999946,
      "dcu_self_us_per_generation_step": 1224.2598750000002
    },
    {
      "group": "Linear / out_proj",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 21520.35300000018,
      "dcu_self_us": 9443.679,
      "cpu_total_us": 21520.35300000018,
      "dcu_total_us": 9443.679,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2690.0441250000226,
      "dcu_self_us_per_generation_step": 1180.459875
    },
    {
      "group": "LayerNorm / ln_1",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 19398.388999999737,
      "dcu_self_us": 1720.0000000000002,
      "cpu_total_us": 19398.388999999737,
      "dcu_total_us": 1720.0000000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2424.798624999967,
      "dcu_self_us_per_generation_step": 215.00000000000003
    },
    {
      "group": "Linear / lm_head",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1044.3040000000037,
      "dcu_self_us": 129.92000000000002,
      "cpu_total_us": 1044.3040000000037,
      "dcu_total_us": 129.92000000000002,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 130.53800000000047,
      "dcu_self_us_per_generation_step": 16.240000000000002
    },
    {
      "group": "Embedding / wte",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 828.9529999999759,
      "dcu_self_us": 79.84,
      "cpu_total_us": 828.9529999999759,
      "dcu_total_us": 79.84,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 103.61912499999698,
      "dcu_self_us_per_generation_step": 9.98
    },
    {
      "group": "LayerNorm / ln_f",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 743.9220000000496,
      "dcu_self_us": 65.92,
      "cpu_total_us": 743.9220000000496,
      "dcu_total_us": 65.92,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 92.9902500000062,
      "dcu_self_us_per_generation_step": 8.24
    },
    {
      "group": "ProGenBlock / 19",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1066.0010000000475,
      "dcu_self_us": 44.00000000000001,
      "cpu_total_us": 13375.016999999985,
      "dcu_total_us": 2577.9199999999996,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 133.25012500000594,
      "dcu_self_us_per_generation_step": 5.500000000000001
    },
    {
      "group": "ProGenBlock / 11",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1063.8850000000893,
      "dcu_self_us": 43.52,
      "cpu_total_us": 13332.609000000048,
      "dcu_total_us": 2398.878999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 132.98562500001117,
      "dcu_self_us_per_generation_step": 5.44
    },
    {
      "group": "ProGenBlock / 24",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1073.5719999998837,
      "dcu_self_us": 43.51999999999999,
      "cpu_total_us": 13355.597999999933,
      "dcu_total_us": 2577.759,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.19649999998546,
      "dcu_self_us_per_generation_step": 5.439999999999999
    },
    {
      "group": "ProGenBlock / 26",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1064.824000000197,
      "dcu_self_us": 43.36,
      "cpu_total_us": 13288.549000000043,
      "dcu_total_us": 2437.6,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 133.10300000002462,
      "dcu_self_us_per_generation_step": 5.42
    },
    {
      "group": "ProGenBlock / 2",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1094.054000000193,
      "dcu_self_us": 43.35999999999999,
      "cpu_total_us": 13408.149000000001,
      "dcu_total_us": 2550.8779999999992,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 136.7567500000241,
      "dcu_self_us_per_generation_step": 5.419999999999999
    },
    {
      "group": "ProGenBlock / 9",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1103.7210000000487,
      "dcu_self_us": 43.199999999999996,
      "cpu_total_us": 13398.439999999995,
      "dcu_total_us": 2377.598999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.96512500000608,
      "dcu_self_us_per_generation_step": 5.3999999999999995
    },
    {
      "group": "ProGenBlock / 14",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1062.6749999998501,
      "dcu_self_us": 43.040000000000006,
      "cpu_total_us": 13283.959999999948,
      "dcu_total_us": 2288.0,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 132.83437499998126,
      "dcu_self_us_per_generation_step": 5.380000000000001
    },
    {
      "group": "ProGenBlock / 5",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1072.0420000000704,
      "dcu_self_us": 43.04,
      "cpu_total_us": 13316.347999999973,
      "dcu_total_us": 2258.5599999999995,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.0052500000088,
      "dcu_self_us_per_generation_step": 5.38
    },
    {
      "group": "ProGenBlock / 7",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1081.694000000105,
      "dcu_self_us": 43.04,
      "cpu_total_us": 13489.758000000016,
      "dcu_total_us": 2422.5589999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 135.21175000001313,
      "dcu_self_us_per_generation_step": 5.38
    },
    {
      "group": "ProGenBlock / 17",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1076.1429999999527,
      "dcu_self_us": 43.04,
      "cpu_total_us": 13319.34700000006,
      "dcu_total_us": 2407.359000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.5178749999941,
      "dcu_self_us_per_generation_step": 5.38
    },
    {
      "group": "ProGenBlock / 16",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1060.641999999949,
      "dcu_self_us": 42.72,
      "cpu_total_us": 13370.317999999948,
      "dcu_total_us": 2353.9199999999996,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 132.5802499999936,
      "dcu_self_us_per_generation_step": 5.34
    },
    {
      "group": "ProGenBlock / 22",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1083.711000000112,
      "dcu_self_us": 42.400000000000006,
      "cpu_total_us": 13372.286999999946,
      "dcu_total_us": 2517.277999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 135.463875000014,
      "dcu_self_us_per_generation_step": 5.300000000000001
    },
    {
      "group": "ProGenBlock / 8",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1076.5609999998342,
      "dcu_self_us": 40.64,
      "cpu_total_us": 13343.966999999888,
      "dcu_total_us": 2386.24,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.57012499997927,
      "dcu_self_us_per_generation_step": 5.08
    },
    {
      "group": "ProGenBlock / 13",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1078.4119999999675,
      "dcu_self_us": 40.64,
      "cpu_total_us": 13392.785999999978,
      "dcu_total_us": 2406.3999999999987,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.80149999999594,
      "dcu_self_us_per_generation_step": 5.08
    },
    {
      "group": "ProGenBlock / 23",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1067.9849999999205,
      "dcu_self_us": 40.48000000000001,
      "cpu_total_us": 13318.109000000019,
      "dcu_total_us": 2607.5189999999993,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 133.49812499999007,
      "dcu_self_us_per_generation_step": 5.060000000000001
    },
    {
      "group": "ProGenBlock / 1",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1077.5330000000831,
      "dcu_self_us": 40.480000000000004,
      "cpu_total_us": 13435.408000000014,
      "dcu_total_us": 2567.6789999999983,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.6916250000104,
      "dcu_self_us_per_generation_step": 5.0600000000000005
    },
    {
      "group": "ProGenBlock / 25",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1072.962999999887,
      "dcu_self_us": 40.480000000000004,
      "cpu_total_us": 13408.948999999979,
      "dcu_total_us": 2408.7999999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.12037499998587,
      "dcu_self_us_per_generation_step": 5.0600000000000005
    },
    {
      "group": "ProGenBlock / 0",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1059.051999999996,
      "dcu_self_us": 40.160000000000004,
      "cpu_total_us": 13981.801000000014,
      "dcu_total_us": 2379.3599999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 132.3814999999995,
      "dcu_self_us_per_generation_step": 5.0200000000000005
    },
    {
      "group": "ProGenBlock / 20",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1064.4020000000091,
      "dcu_self_us": 39.68,
      "cpu_total_us": 13344.43900000005,
      "dcu_total_us": 2535.9999999999986,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 133.05025000000114,
      "dcu_self_us_per_generation_step": 4.96
    },
    {
      "group": "ProGenBlock / 3",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1091.5640000000349,
      "dcu_self_us": 38.879000000000005,
      "cpu_total_us": 13391.048999999974,
      "dcu_total_us": 2282.5589999999997,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 136.44550000000436,
      "dcu_self_us_per_generation_step": 4.859875000000001
    },
    {
      "group": "ProGenBlock / 21",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1097.193000000123,
      "dcu_self_us": 38.559999999999995,
      "cpu_total_us": 13363.808000000063,
      "dcu_total_us": 2271.3600000000006,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.14912500001537,
      "dcu_self_us_per_generation_step": 4.819999999999999
    },
    {
      "group": "ProGenBlock / 4",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1087.0519999999742,
      "dcu_self_us": 38.4,
      "cpu_total_us": 13433.078999999983,
      "dcu_total_us": 2340.7999999999993,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 135.88149999999678,
      "dcu_self_us_per_generation_step": 4.8
    },
    {
      "group": "ProGenBlock / 12",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1088.6850000002014,
      "dcu_self_us": 38.239999999999995,
      "cpu_total_us": 13423.299000000057,
      "dcu_total_us": 2160.9590000000003,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 136.08562500002517,
      "dcu_self_us_per_generation_step": 4.779999999999999
    },
    {
      "group": "ProGenBlock / 6",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1077.6339999999,
      "dcu_self_us": 37.599999999999994,
      "cpu_total_us": 13385.518000000007,
      "dcu_total_us": 2375.8399999999992,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.7042499999875,
      "dcu_self_us_per_generation_step": 4.699999999999999
    },
    {
      "group": "ProGenBlock / 18",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1103.6439999998693,
      "dcu_self_us": 36.160000000000004,
      "cpu_total_us": 13414.497999999956,
      "dcu_total_us": 2269.4399999999987,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 137.95549999998366,
      "dcu_self_us_per_generation_step": 4.5200000000000005
    },
    {
      "group": "ProGenBlock / 10",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1077.3040000000256,
      "dcu_self_us": 36.16,
      "cpu_total_us": 13406.198999999964,
      "dcu_total_us": 2420.797999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.6630000000032,
      "dcu_self_us_per_generation_step": 4.52
    },
    {
      "group": "ProGenBlock / 15",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 1073.2420000001002,
      "dcu_self_us": 36.0,
      "cpu_total_us": 13405.70000000007,
      "dcu_total_us": 2517.119000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 134.15525000001253,
      "dcu_self_us_per_generation_step": 4.5
    },
    {
      "group": "ProGenModel / transformer",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 7479.654000000177,
      "dcu_self_us": 17.44,
      "cpu_total_us": 371106.2480000001,
      "dcu_total_us": 65262.38400000012,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 934.9567500000221,
      "dcu_self_us_per_generation_step": 2.18
    },
    {
      "group": "FusedNewGELU / act",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 24631.994000000024,
      "dcu_self_us": 15.040000000000001,
      "cpu_total_us": 24631.994000000024,
      "dcu_total_us": 15.040000000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 22,
      "cpu_self_us_per_generation_step": 3078.999250000003,
      "dcu_self_us_per_generation_step": 1.8800000000000001
    },
    {
      "group": "ProGenForCausalLM / <root>",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 956.5209999999715,
      "dcu_self_us": 0.0,
      "cpu_total_us": 373107.073,
      "dcu_total_us": 65392.30400000011,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 119.56512499999644,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenMLP / mlp",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 22537.229999999385,
      "dcu_self_us": 0.0,
      "cpu_total_us": 108124.85699999973,
      "dcu_total_us": 31723.028000000006,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2817.153749999923,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Dropout / drop",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 294.72999999993044,
      "dcu_self_us": null,
      "cpu_total_us": 294.72999999993044,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 36.841249999991305,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Dropout / resid_dropout",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 7932.345000000172,
      "dcu_self_us": null,
      "cpu_total_us": 7932.345000000172,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 991.5431250000215,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Dropout / dropout",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 7824.83299999985,
      "dcu_self_us": null,
      "cpu_total_us": 7824.83299999985,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 978.1041249999812,
      "dcu_self_us_per_generation_step": null
    }
  ],
  "direct": [
    {
      "group": "Linear / aten::addmm",
      "rows": 55,
      "calls": 440,
      "cpu_self_us": 20787.00900000003,
      "dcu_self_us": 31837.908,
      "cpu_total_us": 28906.531000000105,
      "dcu_total_us": 31837.908,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 2598.376125000004,
      "dcu_self_us_per_generation_step": 3979.7385
    },
    {
      "group": "Linear / aten::mm",
      "rows": 54,
      "calls": 432,
      "cpu_self_us": 12234.548999999344,
      "dcu_self_us": 19237.757999999994,
      "cpu_total_us": 15939.007999999732,
      "dcu_total_us": 19237.757999999994,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 1529.318624999918,
      "dcu_self_us_per_generation_step": 2404.7197499999993
    },
    {
      "group": "ProGenAttention / aten::cat",
      "rows": 27,
      "calls": 378,
      "cpu_self_us": 6033.851999999999,
      "dcu_self_us": 5639.84,
      "cpu_total_us": 8309.40800000033,
      "dcu_total_us": 5639.84,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 754.2314999999999,
      "dcu_self_us_per_generation_step": 704.98
    },
    {
      "group": "ProGenAttention / aten::bmm",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 9760.628000000132,
      "dcu_self_us": 2619.8389999999995,
      "cpu_total_us": 12230.269999999622,
      "dcu_total_us": 2619.8389999999995,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 1220.0785000000164,
      "dcu_self_us_per_generation_step": 327.47987499999994
    },
    {
      "group": "LayerNorm / aten::native_layer_norm",
      "rows": 28,
      "calls": 224,
      "cpu_self_us": 4029.4439999995884,
      "dcu_self_us": 1785.9200000000003,
      "cpu_total_us": 9803.351999999817,
      "dcu_total_us": 1785.9200000000003,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 503.68049999994855,
      "dcu_self_us_per_generation_step": 223.24000000000004
    },
    {
      "group": "ProGenAttention / aten::_softmax",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 2421.877000000608,
      "dcu_self_us": 1582.72,
      "cpu_total_us": 3496.8310000004203,
      "dcu_total_us": 1582.72,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 302.734625000076,
      "dcu_self_us_per_generation_step": 197.84
    },
    {
      "group": "ProGenBlock / aten::add",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 6070.380000000514,
      "dcu_self_us": 1100.7989999999995,
      "cpu_total_us": 8357.07800000058,
      "dcu_total_us": 1100.7989999999995,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 758.7975000000642,
      "dcu_self_us_per_generation_step": 137.59987499999994
    },
    {
      "group": "ProGenAttention / aten::copy_",
      "rows": 27,
      "calls": 108,
      "cpu_self_us": 947.3019999999706,
      "dcu_self_us": 788.7999999999998,
      "cpu_total_us": 1393.482999999971,
      "dcu_total_us": 788.7999999999998,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 118.41274999999632,
      "dcu_self_us_per_generation_step": 98.59999999999998
    },
    {
      "group": "ProGenAttention / aten::tril",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 310.8610000000044,
      "dcu_self_us": 269.9200000000001,
      "cpu_total_us": 413.33099999999104,
      "dcu_total_us": 269.9200000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 38.85762500000055,
      "dcu_self_us_per_generation_step": 33.74000000000001
    },
    {
      "group": "ProGenAttention / aten::add_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 284.68100000002596,
      "dcu_self_us": 128.15999999999994,
      "cpu_total_us": 388.7609999999986,
      "dcu_total_us": 128.15999999999994,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 35.585125000003245,
      "dcu_self_us_per_generation_step": 16.019999999999992
    },
    {
      "group": "ProGenAttention / aten::fill_",
      "rows": 27,
      "calls": 54,
      "cpu_self_us": 350.6000000000422,
      "dcu_self_us": 113.27999999999999,
      "cpu_total_us": 578.3510000000315,
      "dcu_total_us": 113.27999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 43.825000000005275,
      "dcu_self_us_per_generation_step": 14.159999999999998
    },
    {
      "group": "Embedding / aten::index_select",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 128.3400000000256,
      "dcu_self_us": 79.84,
      "cpu_total_us": 256.12999999996464,
      "dcu_total_us": 79.84,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 16.0425000000032,
      "dcu_self_us_per_generation_step": 9.98
    },
    {
      "group": "ProGenAttention / aten::logical_not",
      "rows": 27,
      "calls": 54,
      "cpu_self_us": 278.8299999999326,
      "dcu_self_us": 62.559999999999995,
      "cpu_total_us": 992.3929999999636,
      "dcu_total_us": 62.559999999999995,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 34.85374999999158,
      "dcu_self_us_per_generation_step": 7.819999999999999
    },
    {
      "group": "ProGenAttention / aten::masked_fill_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 227.13099999995757,
      "dcu_self_us": 60.16,
      "cpu_total_us": 326.18199999997887,
      "dcu_total_us": 60.16,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 28.391374999994696,
      "dcu_self_us_per_generation_step": 7.52
    },
    {
      "group": "ProGenAttention / hipPointerGetAttribute",
      "rows": 27,
      "calls": 1728,
      "cpu_self_us": 1167.2310000002872,
      "dcu_self_us": 40.8,
      "cpu_total_us": 1167.2310000002872,
      "dcu_total_us": 40.8,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 16,
      "cpu_self_us_per_generation_step": 145.9038750000359,
      "dcu_self_us_per_generation_step": 5.1
    },
    {
      "group": "ProGenModel / aten::arange",
      "rows": 1,
      "calls": 16,
      "cpu_self_us": 109.91999999995824,
      "dcu_self_us": 17.44,
      "cpu_total_us": 487.90999999995984,
      "dcu_total_us": 17.44,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 13.73999999999478,
      "dcu_self_us_per_generation_step": 2.18
    },
    {
      "group": "ProGenAttention / hipModuleLaunchKernel",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 3248.9099999999744,
      "dcu_self_us": 11.52,
      "cpu_total_us": 3248.9099999999744,
      "dcu_total_us": 11.52,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 23,
      "cpu_self_us_per_generation_step": 406.1137499999968,
      "dcu_self_us_per_generation_step": 1.44
    },
    {
      "group": "FusedNewGELU / hipModuleLaunchKernel",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 1529.753999999626,
      "dcu_self_us": 7.84,
      "cpu_total_us": 1529.753999999626,
      "dcu_total_us": 7.84,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 24,
      "cpu_self_us_per_generation_step": 191.21924999995326,
      "dcu_self_us_per_generation_step": 0.98
    },
    {
      "group": "FusedNewGELU / hipPointerGetAttribute",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 386.2999999998392,
      "dcu_self_us": 7.2,
      "cpu_total_us": 386.2999999998392,
      "dcu_total_us": 7.2,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 25,
      "cpu_self_us_per_generation_step": 48.2874999999799,
      "dcu_self_us_per_generation_step": 0.9
    },
    {
      "group": "ProGenModel / aten::view",
      "rows": 1,
      "calls": 24,
      "cpu_self_us": 35.71999999999389,
      "dcu_self_us": null,
      "cpu_total_us": 35.71999999999389,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 4.464999999999236,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::empty",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 53.249999999992724,
      "dcu_self_us": null,
      "cpu_total_us": 53.249999999992724,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 6.6562499999990905,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::resize_",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 37.690000000060536,
      "dcu_self_us": null,
      "cpu_total_us": 37.690000000060536,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 4.711250000007567,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / hipLaunchKernel",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 85.33000000000902,
      "dcu_self_us": null,
      "cpu_total_us": 85.33000000000902,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 10.666250000001128,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::unsqueeze",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 25.330000000045402,
      "dcu_self_us": null,
      "cpu_total_us": 34.98999999997977,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 3.1662500000056752,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenModel / aten::as_strided",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 9.65999999993437,
      "dcu_self_us": null,
      "cpu_total_us": 9.65999999993437,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 1.2074999999917964,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::embedding",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 40.76199999999517,
      "dcu_self_us": 0.0,
      "cpu_total_us": 319.82200000004013,
      "dcu_total_us": 79.84,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 5.095249999999396,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Embedding / aten::reshape",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 8.440000000082364,
      "dcu_self_us": null,
      "cpu_total_us": 17.110000000051514,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 1.0550000000102955,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::view",
      "rows": 1,
      "calls": 16,
      "cpu_self_us": 14.489999999997963,
      "dcu_self_us": null,
      "cpu_total_us": 14.489999999997963,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 1.8112499999997453,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::empty",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 35.50999999998021,
      "dcu_self_us": null,
      "cpu_total_us": 35.50999999998021,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 4.438749999997526,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / aten::resize_",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 33.58999999997832,
      "dcu_self_us": null,
      "cpu_total_us": 33.58999999997832,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 4.19874999999729,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Embedding / hipLaunchKernel",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 58.6899999999805,
      "dcu_self_us": null,
      "cpu_total_us": 58.6899999999805,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 7.3362499999975626,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Dropout / aten::dropout",
      "rows": 55,
      "calls": 440,
      "cpu_self_us": 254.05000000005748,
      "dcu_self_us": null,
      "cpu_total_us": 254.05000000005748,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 55,
      "cpu_self_us_per_generation_step": 31.756250000007185,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "LayerNorm / aten::layer_norm",
      "rows": 28,
      "calls": 224,
      "cpu_self_us": 736.7210000000086,
      "dcu_self_us": 0.0,
      "cpu_total_us": 10540.072999999826,
      "dcu_total_us": 1785.9200000000003,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 92.09012500000108,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "LayerNorm / aten::empty",
      "rows": 28,
      "calls": 672,
      "cpu_self_us": 3307.182000000623,
      "dcu_self_us": null,
      "cpu_total_us": 3307.182000000623,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 28,
      "cpu_self_us_per_generation_step": 413.39775000007785,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "LayerNorm / hipLaunchKernel",
      "rows": 28,
      "calls": 224,
      "cpu_self_us": 2005.4749999996893,
      "dcu_self_us": null,
      "cpu_total_us": 2005.4749999996893,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 28,
      "cpu_self_us_per_generation_step": 250.68437499996116,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "LayerNorm / aten::view",
      "rows": 28,
      "calls": 448,
      "cpu_self_us": 461.25099999991653,
      "dcu_self_us": null,
      "cpu_total_us": 461.25099999991653,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 28,
      "cpu_self_us_per_generation_step": 57.656374999989566,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::linear",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 3720.063999999773,
      "dcu_self_us": 0.0,
      "cpu_total_us": 59084.11599999981,
      "dcu_total_us": 51075.66600000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 465.0079999999716,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Linear / aten::t",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 2700.9500000002517,
      "dcu_self_us": null,
      "cpu_total_us": 5514.167000000165,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 337.61875000003147,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::transpose",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 1533.841999999644,
      "dcu_self_us": null,
      "cpu_total_us": 2813.2169999999132,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 191.7302499999555,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::as_strided",
      "rows": 109,
      "calls": 1312,
      "cpu_self_us": 1517.5250000002998,
      "dcu_self_us": null,
      "cpu_total_us": 1517.5250000002998,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 189.69062500003747,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::matmul",
      "rows": 54,
      "calls": 432,
      "cpu_self_us": 2164.8460000010928,
      "dcu_self_us": 0.0,
      "cpu_total_us": 19233.48700000003,
      "dcu_total_us": 19237.757999999994,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 270.6057500001366,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Linear / aten::reshape",
      "rows": 109,
      "calls": 872,
      "cpu_self_us": 851.9139999988874,
      "dcu_self_us": null,
      "cpu_total_us": 1952.817999999097,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 106.48924999986093,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::view",
      "rows": 109,
      "calls": 1312,
      "cpu_self_us": 1574.036000000393,
      "dcu_self_us": null,
      "cpu_total_us": 1574.036000000393,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 196.75450000004912,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / hipExtModuleLaunchKernel",
      "rows": 109,
      "calls": 1096,
      "cpu_self_us": 6961.735000000735,
      "dcu_self_us": null,
      "cpu_total_us": 6961.735000000735,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 109,
      "cpu_self_us_per_generation_step": 870.2168750000919,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / aten::_unsafe_view",
      "rows": 54,
      "calls": 432,
      "cpu_self_us": 413.5499999996646,
      "dcu_self_us": null,
      "cpu_total_us": 413.5499999996646,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 54,
      "cpu_self_us_per_generation_step": 51.69374999995807,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::split",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 581.0620000004565,
      "dcu_self_us": null,
      "cpu_total_us": 3052.239000000336,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 72.63275000005706,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::narrow",
      "rows": 27,
      "calls": 648,
      "cpu_self_us": 1051.0419999996193,
      "dcu_self_us": null,
      "cpu_total_us": 2471.1769999998796,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 131.3802499999524,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::slice",
      "rows": 27,
      "calls": 1944,
      "cpu_self_us": 2891.977000000832,
      "dcu_self_us": null,
      "cpu_total_us": 4049.140000001007,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 361.497125000104,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::as_strided",
      "rows": 27,
      "calls": 3888,
      "cpu_self_us": 2640.608000000466,
      "dcu_self_us": null,
      "cpu_total_us": 2640.608000000466,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 330.07600000005823,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::view",
      "rows": 27,
      "calls": 1458,
      "cpu_self_us": 1124.7549999994371,
      "dcu_self_us": null,
      "cpu_total_us": 1124.7549999994371,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 140.59437499992964,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::permute",
      "rows": 27,
      "calls": 864,
      "cpu_self_us": 1344.963999999327,
      "dcu_self_us": null,
      "cpu_total_us": 2062.6369999993876,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 168.12049999991586,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::empty",
      "rows": 27,
      "calls": 594,
      "cpu_self_us": 4415.751999999473,
      "dcu_self_us": null,
      "cpu_total_us": 4415.751999999473,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 551.9689999999341,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::scaled_dot_product_attention",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 985.5419999998812,
      "dcu_self_us": 0.0,
      "cpu_total_us": 40926.53100000013,
      "dcu_total_us": 5442.079,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 123.19274999998515,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::_scaled_dot_product_attention_math",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 2364.722000000631,
      "dcu_self_us": 0.0,
      "cpu_total_us": 39940.98900000025,
      "dcu_total_us": 5442.079,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 295.59025000007887,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::mul",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 7674.232999999513,
      "dcu_self_us": null,
      "cpu_total_us": 9495.609999999397,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 959.2791249999391,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / hipLaunchKernel",
      "rows": 27,
      "calls": 1296,
      "cpu_self_us": 6252.961000000032,
      "dcu_self_us": null,
      "cpu_total_us": 6252.961000000032,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 781.620125000004,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::ones",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 84.27999999998792,
      "dcu_self_us": 0.0,
      "cpu_total_us": 537.8219999999892,
      "dcu_total_us": 57.91999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 10.53499999999849,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::zeros_like",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 62.219999999982974,
      "dcu_self_us": 0.0,
      "cpu_total_us": 569.4810000000034,
      "dcu_total_us": 55.36000000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 7.777499999997872,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::empty_like",
      "rows": 27,
      "calls": 135,
      "cpu_self_us": 177.05100000003222,
      "dcu_self_us": null,
      "cpu_total_us": 897.2810000000027,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 22.131375000004027,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::empty_strided",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 140.02000000001863,
      "dcu_self_us": null,
      "cpu_total_us": 140.02000000001863,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 17.50250000000233,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::zero_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 57.35099999999875,
      "dcu_self_us": 0.0,
      "cpu_total_us": 320.46100000002116,
      "dcu_total_us": 55.36000000000001,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 2,
      "cpu_self_us_per_generation_step": 7.168874999999844,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::resize_",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 98.23000000000684,
      "dcu_self_us": null,
      "cpu_total_us": 98.23000000000684,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 12.278750000000855,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::transpose",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 415.0620000002782,
      "dcu_self_us": null,
      "cpu_total_us": 735.3630000000521,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 51.882750000034775,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::matmul",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 2778.299000000614,
      "dcu_self_us": 0.0,
      "cpu_total_us": 20726.75399999999,
      "dcu_total_us": 3225.2789999999995,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 347.28737500007674,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::expand",
      "rows": 27,
      "calls": 864,
      "cpu_self_us": 937.2509999996655,
      "dcu_self_us": null,
      "cpu_total_us": 1382.7220000001216,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 117.15637499995819,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::reshape",
      "rows": 27,
      "calls": 864,
      "cpu_self_us": 1582.575000000037,
      "dcu_self_us": 0.0,
      "cpu_total_us": 3939.462999999523,
      "dcu_total_us": 605.4399999999998,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 197.82187500000464,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::clone",
      "rows": 27,
      "calls": 108,
      "cpu_self_us": 213.90300000004572,
      "dcu_self_us": 0.0,
      "cpu_total_us": 2317.86700000002,
      "dcu_total_us": 788.7999999999998,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 26.737875000005715,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::_unsafe_view",
      "rows": 27,
      "calls": 513,
      "cpu_self_us": 472.27000000006956,
      "dcu_self_us": null,
      "cpu_total_us": 472.27000000006956,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 59.033750000008695,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / hipExtModuleLaunchKernel",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 2469.6419999994905,
      "dcu_self_us": null,
      "cpu_total_us": 2469.6419999994905,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 308.7052499999363,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::softmax",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 314.4299999998184,
      "dcu_self_us": 0.0,
      "cpu_total_us": 3811.2610000002387,
      "dcu_total_us": 1582.72,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 39.3037499999773,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "ProGenAttention / aten::contiguous",
      "rows": 27,
      "calls": 27,
      "cpu_self_us": 26.589999999945576,
      "dcu_self_us": 0.0,
      "cpu_total_us": 660.8409999999785,
      "dcu_total_us": 183.35999999999999,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 0,
      "cpu_self_us_per_generation_step": 3.323749999993197,
      "dcu_self_us_per_generation_step": 0.0
    },
    {
      "group": "Linear / aten::expand",
      "rows": 55,
      "calls": 440,
      "cpu_self_us": 1050.8339999999262,
      "dcu_self_us": null,
      "cpu_total_us": 1288.9839999999567,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 55,
      "cpu_self_us_per_generation_step": 131.35424999999077,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "Linear / hipLaunchKernel",
      "rows": 55,
      "calls": 440,
      "cpu_self_us": 3573.2619999997696,
      "dcu_self_us": null,
      "cpu_total_us": 3573.2619999997696,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 55,
      "cpu_self_us_per_generation_step": 446.6577499999712,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "FusedNewGELU / aten::empty_like",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 536.511000000588,
      "dcu_self_us": null,
      "cpu_total_us": 2633.5830000000897,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 67.0638750000735,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "FusedNewGELU / aten::empty_strided",
      "rows": 27,
      "calls": 216,
      "cpu_self_us": 2097.0719999995017,
      "dcu_self_us": null,
      "cpu_total_us": 2097.0719999995017,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 262.1339999999377,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenBlock / hipLaunchKernel",
      "rows": 27,
      "calls": 432,
      "cpu_self_us": 2286.698000000066,
      "dcu_self_us": null,
      "cpu_total_us": 2286.698000000066,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 285.8372500000082,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenForCausalLM / aten::to",
      "rows": 1,
      "calls": 8,
      "cpu_self_us": 4.880000000091968,
      "dcu_self_us": null,
      "cpu_total_us": 4.880000000091968,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 1,
      "cpu_self_us_per_generation_step": 0.610000000011496,
      "dcu_self_us_per_generation_step": null
    },
    {
      "group": "ProGenAttention / aten::_reshape_alias",
      "rows": 27,
      "calls": 189,
      "cpu_self_us": 121.99000000003434,
      "dcu_self_us": null,
      "cpu_total_us": 121.99000000003434,
      "dcu_total_us": null,
      "attribution_status": [
        "cpu_scope_tree;dcu_partial"
      ],
      "missing_dcu_rows": 27,
      "cpu_self_us_per_generation_step": 15.248750000004293,
      "dcu_self_us_per_generation_step": null
    }
  ]
}
```

## 下一项实验审核与旧结论边界

Confirmed：上表仅描述本次捕获活动与完整 Benchmark 样本。Accounting pass 只证明捕获数据守恒。
Inferred：由热点大小提出候选，不把热点时长直接等同可回收收益。需结合 B1/B8 角色和 Direct 排名人工完成 P0/P1 决策。
Unknown：没有当前前驱配置的同环境配对 Trace，不能量化 grouped QKV 的占比下降幅度；没有独立边界不能拆分 QK/AV 或宣称 decode bubble 根因。

|候选|本轮处理|证据要求|
|---|---|---|
|Attention 链融合/布局|P1，待角色/Direct 排名审核后才可升 P0|bmm、scale/mask、softmax、布局活动份额及空隙重合；不靠名称猜 kernel 归属|
|Attention 输出线性|P1，按实际 out_proj 路径核对|若成为热点，只走真实输入原生候选筛选 → 低开销接入 → 模型 ABBA|
|MLP/GEMM/activation|P1，待类别/角色排名审核|比较 MLP Self 与 fc_in/act/fc_out，不能把父子 Total 累加|
|Host launch/Python/ATen|P1，需要因果验证|API计数/并集与设备 idle 不能单独证明可回收瓶颈|
|固定 solution 8880 + Python 逐模块 Tunable|Stop|既有路线失败，不恢复|
|直接合并 FP16/BF16|Hold|独立 low-precision-review 的 full-batch cross-generation boundary tracing 尚未完成|

旧分支提升百分比不得相加；旧 integration 总收益、旧 QKV/输出线性占比、旧 MLP 排序、旧 launch 相对占比与布局残留结论均不能直接沿用。
旧 profile 仅供历史对照，不能视为 11e27f8 的当前画像。未执行任何下一项优化。

本文件为自动复算材料；在人工阅读本轮原始日志与 Trace 并给出最终瓶颈排序前，不构成完成的最终报告。
