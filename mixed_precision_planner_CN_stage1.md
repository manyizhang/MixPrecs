# MixPrecs Stage 1：Dense LLM 硬件友好混合精度 Planner 落地方案

本文档是 `mixed_precision_planner_CN.md` 的第一阶段执行版。原方案覆盖 W4A4 / W4A8 / W8A8 / W16A16、后端约束、并行感知、真实 latency profile、MoE expert bucket 等完整目标；Stage 1 需要收窄范围，优先做出一个可验证、可复现、能和 baseline 比较的 dense LLM planner。

Stage 1 的核心目标不是一次性解决所有部署问题，而是回答三个问题：

```text
1. 给定 target_bpw，planner 能否生成比 uniform quant 更好的混精 plan？
2. fusion-aware group 是否比自由 module-wise 搜索更硬件友好，且精度损失可接受？
3. group output error / calibration loss 这类 proxy 和真实 PPL / downstream eval 是否有足够相关性？
```

如果这三个问题没有先验证清楚，后续加入 MoE、TP/PP/EP、真实 latency 和多后端导出都会变成建立在不稳假设上的复杂工程。

## 1. Stage 1 范围

### 1.1 做什么

Stage 1 只覆盖 dense decoder-only LLM，例如 Llama / Qwen / Mistral 系列的小中规模模型。

支持两档搜索粒度：

```text
1. per-layer
   每个 transformer layer 选择一个 precision。

2. per-module-group
   每层拆成 qkv / o / gate_up / down 四类 group：
     attn.qkv    = q_proj + k_proj + v_proj
     attn.o      = o_proj
     mlp.gate_up = gate_proj + up_proj
     mlp.down    = down_proj
```

候选 precision 保留原方案的抽象：

```text
W4A4
W4A8
W8A8
W16A16
```

但 Stage 1 必须进一步把每个 precision 映射成具体 quant scheme，例如：

```text
name: W4A8
weight:
  dtype: int4 或 mxfp4
  granularity: per_group
  group_size: 128
  scale_dtype: fp16
activation:
  dtype: int8 或 mxfp8
  granularity: per_token / per_tensor
  dynamic: true / false
backend_status:
  fake_quant: supported
  export: unknown / supported / unsupported
  runtime_kernel: unknown / supported / unsupported
```

Stage 1 的主要优化约束：

```text
1. target_bpw
2. weight memory budget
3. fusion-aware hard constraints
4. backend capability hard reject
```

Stage 1 的主要评估指标：

```text
1. avg_bpw
2. model size / estimated weight memory
3. group output error
4. calibration loss delta
5. perplexity delta
6. 1-2 个 downstream task score drop
7. fusion violation count
8. kernel_count proxy
```

### 1.2 暂时不做什么

Stage 1 暂时不把以下内容作为硬目标：

```text
1. MoE expert-wise / bucket-wise planner
2. TP / PP / DP / EP 下的精确 memory / latency 建模
3. latency_budget 硬约束
4. 多后端完整导出闭环
5. 真实生产推理吞吐优化
6. KV cache quantization 搜索
7. 任意模型结构的自动识别
```

这些不是不重要，而是依赖 Stage 1 的基础结论。第一阶段最多保留接口和报告字段，不把它们放进验收标准。

## 2. 关键风险和需要修正的假设

### 2.1 Precision label 不能只写 W4A8

`W4A4 / W4A8 / W8A8 / W16A16` 只是高层状态，不足以驱动真实量化或部署。真正影响精度和后端可用性的细节包括：

```text
1. INT 还是 MXFP。
2. weight 是 per-channel、per-group 还是 per-tensor。
3. activation 是 static 还是 dynamic。
4. activation 是 per-token、per-tensor 还是 per-channel。
5. scale / zero point / metadata 的 dtype 和 layout。
6. group size 是否满足 kernel packing 要求。
7. 是否配合 SmoothQuant / AWQ / GPTQ / AutoRound。
8. prefill 和 decode 是否都支持。
```

因此 Stage 1 的 `precision_set` 应该从字符串升级为结构化 `PrecisionOption`。planner 内部可以继续显示 `W4A8`，但导出和 cost 计算必须使用完整 scheme。

### 2.2 不开发 kernel 与 W4A4 目标存在潜在冲突

原方案希望不依赖额外 kernel 开发，这是正确的工程边界。但 W4A4，尤其是 A4，未必在目标后端上有成熟 runtime kernel。

Stage 1 必须显式区分：

```text
fake_quant_supported:
  能用于研究和 PPL 评估。

export_supported:
  能导出到 AutoRound / LLM Compressor / INC / modelslim 等配置。

runtime_supported:
  能在目标推理后端真实运行。

runtime_profiled:
  有实测 latency / throughput 数据。
```

如果某个 precision 只有 fake quant 支持，报告中必须标为 `research_only`，不能把它包装成真实部署结果。

### 2.3 Group output error 只是 proxy，不是最终精度

Stage 1 推荐使用 group output error：

```text
error_y[g, p] =
  E_calib ||Y_fp16[g] - Y_quant[g, p]||_2^2
  / E_calib ||Y_fp16[g]||_2^2
```

这个指标比 weight MSE 更合理，但仍然有相关性风险：

```text
1. 单个 group 误差不能线性代表整网误差。
2. residual connection 可能放大或抵消局部误差。
3. attention softmax、RMSNorm、RoPE 后的误差传播非线性较强。
4. 多个低精度 group 同时出现时，误差不是简单相加。
5. calibration data 和下游任务分布不一致时，ranking 会失真。
```

因此 Stage 1 的必要产出不是只给一个 best plan，而是要给出 proxy 与真实评估之间的相关性分析：

```text
proxy_error_vs_ppl_delta.csv
proxy_error_vs_task_drop.csv
proxy_correlation_report.md
```

如果相关性很差，下一阶段应优先改 sensitivity proxy，而不是继续堆复杂搜索算法。

### 2.4 Latency 第一阶段只能作为 proxy

Stage 1 可以记录 latency proxy 和 kernel_count proxy，但不建议把 `latency_budget` 作为硬约束。

原因是 latency 很难按 group 独立相加：

```text
1. fused qkv 不是三个 Linear latency 相加。
2. dtype switch 可能引入 cast / reorder。
3. prefill 和 decode 的瓶颈不同。
4. batch size、seq len、KV cache、TP all-reduce 都会改变最优解。
5. 某些低 bit kernel 小 batch 不快，大 batch 才快。
```

Stage 1 的 latency 字段建议这样处理：

```text
latency_proxy:
  只用于排序辅助和风险提示。

runtime_latency:
  如果没有真实 profile，必须写 unknown。

latency_claim:
  禁止写“预计加速多少倍”作为结论，只能写“proxy 显示可能有收益，需要真实 profile 验证”。
```

## 3. Stage 1 硬约束

违反硬约束的 plan 不能生成。

```text
1. q_proj / k_proj / v_proj 必须同一 precision option。
2. gate_proj / up_proj 默认必须同一 precision option。
3. lm_head 默认 W16A16 或 W8A8，不参与低精度搜索。
4. embed_tokens 默认 W16A16 或 W8A8，不参与低精度搜索。
5. precision option 必须在 backend_capability.yaml 中声明。
6. 如果 backend_capability 标记 unsupported，则 hard reject。
7. shape 不满足 group_size、tile、packing 要求时 hard reject。
8. 同一个 precision group 内不允许混合 activation dtype、scale layout 或 group size。
9. 每层最多出现 2 种 precision，避免过碎组合。
```

`gate_up_same_precision` 可以在 ablation 中放松，但默认应保持硬约束。否则容易得到精度看似更优、但融合路径不友好的 plan。

## 4. Stage 1 软惩罚

软惩罚不直接 reject plan，但会提高搜索代价。

```text
1. 同一层 attention 和 MLP precision 不同。
2. 相邻 layer precision 频繁切换。
3. W16A16 fallback 数量过多。
4. W4A4 被标记为 slow_or_unprofiled_kernel。
5. group 粒度过碎导致 kernel_count proxy 增加。
6. plan 使用了 research_only precision option。
```

建议第一版 objective：

```text
score(plan) =
  proxy_error(plan)
  + lambda_mem * memory_cost(plan)
  + lambda_kernel * kernel_count_proxy(plan)
  + lambda_switch * dtype_switch_penalty(plan)
  + lambda_research_only * research_only_penalty(plan)
```

其中 memory / avg_bpw 可以作为硬约束，kernel / switch / research_only 作为软惩罚。

## 5. 推荐配置格式

### 5.1 Precision options

```yaml
precision_options:
  - name: W4A4_INT
    display: W4A4
    weight:
      dtype: int4
      granularity: per_group
      group_size: 128
      scale_dtype: fp16
      zero_point: false
    activation:
      dtype: int4
      granularity: per_token
      dynamic: true
      scale_dtype: fp16
    backend_status:
      fake_quant: supported
      export: unknown
      runtime_kernel: unknown
      runtime_profile: unknown

  - name: W4A8_INT
    display: W4A8
    weight:
      dtype: int4
      granularity: per_group
      group_size: 128
      scale_dtype: fp16
      zero_point: false
    activation:
      dtype: int8
      granularity: per_token
      dynamic: true
      scale_dtype: fp16
    backend_status:
      fake_quant: supported
      export: unknown
      runtime_kernel: unknown
      runtime_profile: unknown

  - name: W8A8_INT
    display: W8A8
    weight:
      dtype: int8
      granularity: per_channel
      scale_dtype: fp16
      zero_point: false
    activation:
      dtype: int8
      granularity: per_token
      dynamic: true
      scale_dtype: fp16
    backend_status:
      fake_quant: supported
      export: unknown
      runtime_kernel: unknown
      runtime_profile: unknown

  - name: W16A16
    display: W16A16
    weight:
      dtype: fp16
    activation:
      dtype: fp16
    backend_status:
      fake_quant: supported
      export: supported
      runtime_kernel: supported
      runtime_profile: supported
```

### 5.2 Backend capability

```yaml
backend:
  name: stage1_fake_quant
  target_runtime: unknown

rules:
  qkv_same_precision: true
  gate_up_same_precision: true
  max_precisions_per_layer: 2

supported_options:
  W4A4_INT:
    fake_quant: true
    export: false
    runtime: false
    reason: "Stage 1 research-only option unless backend kernel is confirmed."
  W4A8_INT:
    fake_quant: true
    export: false
    runtime: false
  W8A8_INT:
    fake_quant: true
    export: false
    runtime: false
  W16A16:
    fake_quant: true
    export: true
    runtime: true

shape_rules:
  default_group_size: 128
  require_k_multiple_of: 128
  require_n_multiple_of: 64
```

### 5.3 Search config

```yaml
model: Qwen/Qwen3-8B

calibration:
  dataset: pile-10k
  nsamples: 128
  seqlen: 2048

granularity: module_group

target:
  avg_bpw: 6.0
  weight_memory_budget_gb: null
  ppl_delta_max: 0.2
  downstream_score_drop_max: 0.5

fixed_layers:
  lm_head: W16A16
  embed_tokens: W16A16

groups:
  qkv:
    modules: [q_proj, k_proj, v_proj]
    same_precision: true
  gate_up:
    modules: [gate_proj, up_proj]
    same_precision: true
  o:
    modules: [o_proj]
  down:
    modules: [down_proj]

search:
  method: greedy_lagrangian
  topk_plans: 8
  budget_schedule: [5.0, 5.5, 6.0, 6.5, 7.0]
  rerank_with_calib_loss: true
  output_pareto_frontier: true

objective:
  proxy_error: group_output_error
  lambda_kernel: 0.05
  lambda_switch: 0.05
  lambda_research_only: 0.2
```

## 6. Stage 1 实现模块

建议先实现独立研究代码，不直接改复杂生产框架。

```text
mixprecs/
  planner/
    graph.py
      识别 transformer layer、qkv、o、gate_up、down。

    options.py
      定义 PrecisionOption，解析 W4A4/W4A8/W8A8/W16A16 的完整 scheme。

    capability.py
      读取 backend_capability.yaml，执行 hard reject。

    sensitivity.py
      通过 hooks 收集 group 输入 / 输出，计算 error table。

    cost.py
      计算 effective bpw、weight memory、kernel_count proxy、dtype switch penalty。

    search.py
      greedy / Lagrangian / 简单 DP，输出 top-k plan。

    report.py
      输出 precision_plan、cost_table、search_report、pareto_frontier。

  quant/
    fake_quant.py
      实现 INT / MXFP 的 fake quant 接口。

  eval/
    ppl.py
      PPL 评估。

    tasks.py
      少量 downstream task 评估入口。
```

## 7. Stage 1 执行步骤

### Step 0：Baseline 和后端能力确认

目标：确认搜索空间中哪些选项是真实可用，哪些只是 fake quant。

产出：

```text
backend_capability.yaml
uniform_baseline_results.csv
manual_group_config_eval.md
```

必须完成：

```text
1. FP16 / BF16 baseline。
2. uniform W8A8 / W4A8 / W4A4 fake quant baseline。
3. 手写 qkv / gate_up group plan，确认配置可以生效。
4. 标记每个 precision option 的 fake_quant / export / runtime 状态。
```

### Step 1：Graph grouping

目标：稳定识别 dense LLM 的 precision group。

产出：

```text
group_map.json
group_summary.md
```

必须覆盖：

```text
1. Llama-style q_proj/k_proj/v_proj/o_proj。
2. Qwen-style q_proj/k_proj/v_proj/o_proj。
3. gate_proj/up_proj/down_proj。
4. lm_head / embed_tokens fixed rule。
```

### Step 2：Error table

目标：计算每个 group 在每个 precision option 下的 proxy error。

产出：

```text
cost_table.json
error_table_summary.csv
```

建议字段：

```json
{
  "group": "model.layers.0.attn.qkv",
  "option": "W4A8_INT",
  "num_params": 123456,
  "effective_bpw": 4.125,
  "weight_memory_mb": 64.0,
  "group_output_error": 0.0123,
  "supported": true,
  "support_level": "fake_quant_only"
}
```

### Step 3：Search

目标：在 target_bpw 下生成 top-k precision plan。

产出：

```text
precision_plan_topk.json
search_report.json
pareto_frontier.csv
```

第一版建议：

```text
1. 先实现 greedy_lagrangian。
2. target_bpw 从 5.0 到 7.0 扫描。
3. 每个预算输出 top-k plan。
4. hard reject unsupported option。
5. 记录每个 plan 的 fusion violation、kernel_count proxy、research_only ratio。
```

### Step 4：PPL 和 downstream 验收

目标：验证 proxy 搜索结果是否真的优于 uniform baseline。

产出：

```text
ppl_eval_results.csv
downstream_eval_results.csv
proxy_correlation_report.md
```

必要对比：

```text
1. FP16 / BF16。
2. uniform W8A8。
3. uniform W4A8。
4. uniform W4A4。
5. sensitivity ranking mixed precision。
6. MixPrecs per-layer planner。
7. MixPrecs fusion-aware module-group planner。
```

### Step 5：Ablation

目标：证明 fusion-aware 约束和 group 粒度是有价值的。

产出：

```text
free_vs_fusion_aware_ablation.md
layer_vs_module_group_ablation.md
proxy_metric_ablation.md
```

建议实验：

```text
1. raw module-wise 自由搜索 vs qkv/gate_up group 搜索。
2. per-layer vs per-module-group。
3. weight MSE vs activation-aware error vs group output error。
4. 有 dtype switch penalty vs 无 dtype switch penalty。
5. 有 backend hard reject vs 无 backend hard reject。
```

## 8. Stage 1 验收标准

Stage 1 成功标准：

```text
1. 能在至少一个 dense LLM 上生成合法 precision_plan.json。
2. plan 满足 target_bpw 或 weight memory budget。
3. fusion violations = 0。
4. unsupported backend option 不会进入 deployable plan。
5. 在相同 avg_bpw 下，MixPrecs plan 的 PPL 优于 uniform 低精度 baseline。
6. 至少输出 5 个 budget 点的 Pareto frontier。
7. 给出 proxy error 与 PPL delta 的相关性分析。
8. 明确标注 fake_quant_only / exportable / runtime_supported。
```

Stage 1 失败也要可解释：

```text
1. 如果 target_bpw 太低导致 PPL 不达标，返回 accuracy_failed。
2. 如果所有低精度 option 都 backend unsupported，返回 unsupported_backend。
3. 如果 proxy 与 PPL 几乎无相关性，返回 proxy_invalid，并建议改 sensitivity。
4. 如果最大预算仍无法满足精度，返回 infeasible，并输出下一档预算建议。
```

## 9. 最小可行结论模板

Stage 1 最终报告建议用以下结构：

```text
1. 实验设置
   model、calibration data、precision options、backend capability。

2. Baseline
   FP16、uniform W8A8、uniform W4A8、uniform W4A4。

3. Planner 结果
   target_bpw -> plan -> PPL / downstream / memory / support level。

4. Pareto frontier
   展示不同 bpw 下的精度和压缩率折中。

5. Proxy 相关性
   group_output_error / calibration loss 与 PPL delta 的相关性。

6. Fusion-aware ablation
   证明 qkv/gate_up group 降低了硬件风险。

7. 后端可用性
   明确哪些结果是 fake quant，哪些可以导出，哪些能真实运行。

8. 下一阶段建议
   是否进入真实 profile、后端导出、并行感知或 MoE expert bucket。
```

## 10. 结论

Stage 1 应该把 MixPrecs 从“完整设想”推进到“可验证 planner”。最重要的不是搜索算法多复杂，而是建立可信的实验闭环：

```text
precision option 定义清楚
-> backend capability 明确
-> fusion-aware group 合法
-> proxy error 可计算
-> target_bpw 下能生成 plan
-> PPL / downstream 真实验收
-> fake quant 和真实部署边界说清楚
```

只要 Stage 1 能证明在 dense LLM 上，fusion-aware mixed precision plan 在相同 bpw 下稳定优于 uniform baseline，并且 proxy 与真实评估有可接受相关性，这个方向就值得继续扩展到真实 backend profile、并行感知 memory / latency，以及 MoE expert bucket。
