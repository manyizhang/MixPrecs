# W4A4 / W4A8 / W8A8 硬件友好自动混合精度搜索方案

## TODO
- 


本文档整理 MixPrecs 的一个建议研究与实现方向：在给定显存预算、平均 bpw 或延迟预算下，自动决定 LLM 中不同 layer/module 使用 W4A4、W4A8、W8A8 或 FP16，同时尽量保持硬件友好，避免破坏常见融合算子，也避免依赖额外 kernel 开发。

## 1. 目标

目标不是做任意 bit 的自由搜索，而是做一个带后端约束的 precision planner：

```text
输入:
  - 模型结构
  - calibration data
  - 候选精度集合
  - 显存 / 平均 bpw / 延迟预算
  - 后端支持能力和融合约束

输出:
  - per-layer 或 per-module 的 precision plan
  - 可导出到 AutoRound / LLM Compressor / Neural Compressor 等框架的配置
```

核心问题：

```text
在 memory(plan) <= budget、avg_bpw(plan) <= target_bpw 或 latency(plan) <= target_latency 下，
如何自动决定哪些 group 用 W4A4，哪些用 W4A8，哪些用 W8A8，哪些保留 W16A16。
```

### 1.1 框架输入、输出与可满足条件

MixPrecs planner 可以被定义为一个独立的自动混合精度规划器。它不直接发明新的 kernel，而是在已有后端能力范围内，根据模型结构、校准数据、候选精度和部署预算，生成一份尽量不破坏融合算子的混合精度配置。

#### 输入

核心输入包括：

```text
1. model
   Hugging Face 模型路径、已加载的 PyTorch 模型，或后续扩展的 MoE 模型。

2. calibration data
   用于估计每个 layer/module/group 在 W4A4、W4A8、W8A8 下的敏感度。

3. precision candidates
   默认候选集合为 W4A4、W4A8、W8A8、W16A16。

4. search granularity
   可选择 per-layer 或 per-module-group。
   第一版建议重点支持 qkv / o_proj / gate_up / down_proj 这类 fusion-aware group。

5. budget
   支持 target_bpw、memory_budget、latency_budget 中的一个或多个约束。

6. accuracy target
   下游任务精度要求，例如 PPL 增量、MMLU/GSM8K/HumanEval 等任务分数下降上限。

7. parallel config
   目标部署并行方式，例如 TP、PP、DP、EP，用于估算单卡显存、通信开销和吞吐收益。

8. backend profile / backend constraints
   描述目标后端支持哪些 W/A 组合、哪些 shape 合法、哪些 module 需要同精度才能保持融合。

9. fixed rules
   例如 lm_head 保留 W16A16，embedding 保留 W16A16 或 W8A8，q/k/v 必须同一精度。
```

一个典型配置可以写成：

```yaml
model: Qwen/Qwen3-8B

calibration:
  dataset: pile-10k
  nsamples: 128
  seqlen: 2048

precision_set:
  - W4A4
  - W4A8
  - W8A8
  - W16A16

granularity: module_group

target:
  avg_bpw: 6.0
  memory_budget_gb: null
  latency_budget_ms: null
  ppl_delta_max: 0.2
  downstream_score_drop_max: 0.5

parallel:
  tp: 1
  pp: 1
  dp: 1
  ep: 1

constraints:
  qkv_same_precision: true
  gate_up_same_precision: true
  max_precisions_per_layer: 2
  reject_unsupported_backend: true

fixed_layers:
  lm_head: W16A16
  embed_tokens: W16A16

backend:
  name: autoround_or_llm_compressor_or_inc
  profile: ./profiles/a100.json
```

#### 输出

输出建议分为三层。

第一层是中间 precision plan，用于研究、调试和跨后端转换：

```json
{
  "model.layers.0.attn.qkv": {
    "modules": [
      "model.layers.0.self_attn.q_proj",
      "model.layers.0.self_attn.k_proj",
      "model.layers.0.self_attn.v_proj"
    ],
    "precision": "W8A8"
  },
  "model.layers.0.mlp.gate_up": {
    "modules": [
      "model.layers.0.mlp.gate_proj",
      "model.layers.0.mlp.up_proj"
    ],
    "precision": "W4A8"
  },
  "model.layers.0.mlp.down": {
    "modules": [
      "model.layers.0.mlp.down_proj"
    ],
    "precision": "W4A4"
  }
}
```

第二层是具体后端配置：

```text
AutoRound layer_config
LLM Compressor recipe / config groups
Neural Compressor / INC config
自定义 fake-quant eval config
```

第三层是搜索报告：

```text
status: success
target avg bpw: 6.0
actual avg bpw: 5.98
estimated memory: 5.7 GB
estimated latency proxy: 0.62x FP16
fusion violations: 0
kernel groups: 84
calibration loss delta: +0.03
PPL delta: +0.12
downstream score drop: -0.3
```

如果搜索方案不满足精度或预算要求，报告中应显式给出失败状态和下一步建议：

```text
status: accuracy_failed
reason: downstream score drop exceeds target
best observed plan:
  avg_bpw: 6.0
  PPL delta: +0.41
  downstream score drop: -1.2
recommended next budget:
  avg_bpw: 6.5
recommended action:
  promote sensitive down_proj / o_proj groups to W8A8
```

第四层是 Pareto frontier，用来展示不同预算下的精度、显存和延迟折中：

```text
avg_bpw=4.8, memory=4.6GB, latency=0.56x, PPL_delta=+0.90, task_drop=-4.8
avg_bpw=5.5, memory=5.2GB, latency=0.61x, PPL_delta=+0.36, task_drop=-1.7
avg_bpw=6.2, memory=5.9GB, latency=0.68x, PPL_delta=+0.13, task_drop=-0.4
avg_bpw=7.0, memory=6.7GB, latency=0.75x, PPL_delta=+0.05, task_drop=-0.1
```

#### 可满足条件

MixPrecs planner 的目标是生成满足以下条件的 plan：

```text
1. 满足显存预算
   memory(plan) <= memory_budget

2. 满足平均 bpw
   avg_bpw(plan) <= target_bpw

3. 满足延迟预算或尽量降低延迟
   latency_proxy(plan) <= latency_budget

4. 不破坏关键融合
   q/k/v 同精度
   gate/up 同精度
   同一个 fused group 内 dtype、scale layout 和 group size 兼容

5. 不选择后端不支持的组合
   unsupported_patterns(plan) = false

6. 精度损失尽量小
   minimize calibration loss / group output error / delta loss

7. 满足下游任务精度要求
   downstream_score(plan) >= target_score
   或 score_drop(plan) <= max_allowed_drop

8. 尽量减少额外 kernel 开销
   kernel_count 和 dtype switch 受控
```

因此，这个框架最终希望达到的效果是：

```text
比 uniform W4A4 精度更好；
比 uniform W8A8 更省显存；
比随意 module-wise 混精更硬件友好；
尽量不破坏 qkv、gate_up、MoE grouped GEMM 等融合路径；
不依赖额外底层 kernel 开发即可先形成可验证结果。
```

如果在最大允许预算下仍无法满足下游精度，planner 不应强行返回“成功”结果，而应该返回 `accuracy_failed` 或 `infeasible`，并输出 Pareto frontier 和推荐的下一档预算。

## 2. 候选精度状态

建议把候选精度定义成完整的 weight/activation pair，而不是只定义 weight bit：

| 状态 | 含义 | 典型用途 |
| --- | --- | --- |
| `W4A4` | 4-bit weight + 4-bit activation | 最激进压缩，适合不敏感 group |
| `W4A8` | 4-bit weight + 8-bit activation | 权重省显存，激活更稳，是重要中间档 |
| `W8A8` | 8-bit weight + 8-bit activation | 精度更稳，适合敏感 group |
| `W16A16` | FP16/BF16 fallback | lm_head、embedding、异常敏感 group 或后端不支持路径 |

如果研究对象是 MX 格式，可以映射为：

```text
W4A4   = MXFP4 weight + MXFP4 activation
W4A8   = MXFP4 weight + MXFP8 activation
W8A8   = MXFP8 weight + MXFP8 activation
W16A16 = FP16/BF16
```

如果研究对象是 INT 格式，也可以用同一个 planner 抽象，只需要替换量化器和后端 profile。

## 3. 搜索粒度

### 3.1 不建议直接按 raw module 自由搜索

直接让每个 Linear 独立选择精度会产生很多硬件不友好的组合。例如：

```text
q_proj = W4A4
k_proj = W8A8
v_proj = W4A8
```

这种组合可能破坏 QKV fused projection，增加 kernel launch，也让后端难以复用统一 layout。

### 3.2 建议使用 fusion-aware precision group

planner 的基本单位建议是 precision group，而不是单个原始 module。

Dense LLM 的默认分组可以是：

```text
每层:
  attn.qkv      = q_proj + k_proj + v_proj，强制同一精度
  attn.o        = o_proj，可单独选择
  mlp.gate_up   = gate_proj + up_proj，建议同一精度
  mlp.down      = down_proj，可单独选择

全局:
  embed_tokens  = 单独处理，默认 W16A16 或 W8A8
  lm_head       = 单独处理，默认 W16A16 或 W8A8
```

如果希望更硬件友好，可以进一步采用 block-wise 或 layer-wise：

```text
每层 attention block 使用同一精度
每层 MLP block 使用同一精度
或者整层使用同一精度
```

推荐先实现两档粒度：

```text
per-layer:
  每个 transformer layer 一个精度

per-module-group:
  qkv / o / gate_up / down 四类 group 分开搜索
```

## 4. 硬件友好约束

约束分为硬约束和软惩罚。

### 4.1 硬约束

违反后不能生成 plan：

```text
1. q_proj / k_proj / v_proj 必须同一精度。
2. 被同一个 fused kernel 覆盖的 module 必须使用兼容 dtype、scale layout 和 group size。
3. 后端不支持的 W/A 组合禁止选择。
4. shape 不满足 kernel tile / packing 要求时禁止选择对应低精度格式。
5. 同一个 precision group 内不允许混合不同 activation dtype。
```

### 4.2 软惩罚

允许出现，但会提高代价：

```text
1. 同一层内出现过多精度类型。
2. attention 和 MLP 之间频繁切换 activation dtype。
3. W4A4 路径 kernel 不成熟或没有实测加速。
4. W16A16 fallback 数量过多。
5. precision group 太碎导致 kernel launch 增多。
```

## 5. 代价模型

对每个 precision group `g` 和候选精度 `p`，预先建立 cost table：

```text
error[g, p]
memory[g, p]
latency[g, p]
fusion_penalty[g, p]
kernel_cost[g, p]
supported[g, p]
```

### 5.1 显存代价

显存主要来自 weight、scale、zero point 和必要的 metadata。

MX 格式可以用近似有效 bit：

```text
MXFP4 weight: 4 + 8 / 32 = 4.25 bits/param
MXFP8 weight: 8 + 8 / 32 = 8.25 bits/param
```

如果 activation 需要缓存或 KV cache 也被量化，需要额外计入 activation/KV 的存储成本。第一阶段可以先只计权重显存，第二阶段再加入 activation memory 和 KV cache。

### 5.2 平均 bpw

平均 bpw 可以定义为：

```text
avg_bpw(plan) =
  sum_g num_params[g] * effective_weight_bits[g, selected_p]
  / sum_g num_params[g]
```

如果需要把 activation bit 也纳入统一指标，可以定义扩展指标：

```text
avg_compute_bits(plan) =
  alpha * avg_weight_bits(plan) + beta * avg_activation_bits(plan)
```

其中 `alpha` 和 `beta` 由目标硬件上的瓶颈决定。

### 5.3 延迟代价

建议优先使用实测 profile，而不是纯理论估计：

```text
profile_key = (op_type, M, K, N, precision, backend)
latency[g, p] = lookup(profile_key)
```

如果暂时没有 kernel 或 profile，可以先用 proxy：

```text
W16A16: 1.00
W8A8:   0.65
W4A8:   0.55
W4A4:   0.45
```

但要注意：如果某个低精度格式没有高效 kernel，不能假设它一定更快。可以给它加 backend penalty：

```text
latency[g, W4A4] = proxy_latency + unsupported_or_slow_kernel_penalty
```

### 5.4 融合和 kernel 代价

可以定义：

```text
fusion_penalty(plan):
  - qkv 不同精度: hard reject
  - gate_up 不同精度: hard reject 或 high penalty
  - 同一层 dtype 切换次数: soft penalty

kernel_count(plan):
  - 每个 precision group 至少一个 kernel
  - 如果相邻 group 精度兼容并且后端支持融合，则减少 kernel count
```

最终优化目标可以写成：

```text
minimize:
  accuracy_loss(plan)
  + lambda_lat * latency_proxy(plan)
  + lambda_fusion * fusion_penalty(plan)
  + lambda_kernel * kernel_count(plan)

subject to:
  memory(plan) <= memory_budget
  avg_bpw(plan) <= target_bpw
  latency_proxy(plan) <= latency_budget
  downstream_score(plan) >= target_score
  supported(plan) = true
```

### 5.5 精度验收与失败回退

下游任务精度不适合直接放在内层搜索里逐个 plan 评估，因为完整 evaluation 代价很高。推荐使用两层闭环：

```text
内层搜索:
  用 group output error / delta loss 快速生成 top-k plan。

外层验收:
  对 top-k plan 跑 PPL 和下游任务评估。
  如果不达标，自动提高预算、调整约束或回退敏感模块后重搜。
```

可支持的失败回退策略：

```text
1. 提高 target_bpw
   例如 5.0 -> 5.5 -> 6.0 -> 6.5。

2. 增加高精度 fallback
   允许更多 W8A8 或 W16A16。

3. 锁定敏感模块
   lm_head、embed_tokens、前几层、后几层、down_proj、o_proj 优先升精度。

4. 收紧搜索粒度
   如果 per-module-group 太激进，可以退回 block-wise 或 layer-wise。

5. 扩大 calibration data
   当 calibration 数据和下游任务分布不一致时，增加样本或加入任务相关校准集。

6. 返回 infeasible
   如果最大预算下仍不满足精度目标，明确报告预算和精度目标冲突。
```

推荐把搜索过程组织为：

```text
for budget in budget_schedule:
  candidates = inner_search(budget, constraints)
  reports = evaluate_topk(candidates)
  if any(report satisfies accuracy_target):
    return best_feasible_plan

return infeasible_report_with_pareto_frontier
```

其中 `budget_schedule` 可以是：

```text
target_bpw: 5.0, 5.5, 6.0, 6.5, 7.0
或 memory_budget: 4.5GB, 5.0GB, 5.5GB, 6.0GB
```

### 5.6 并行方式下的 memory / latency 初始模型

不同并行策略下，混精带来的显存和吞吐收益不同。第一版可以用保守 proxy 初始化，后续逐步替换成真实 backend profile。

Dense 模型的单卡权重显存可先近似为：

```text
weight_memory_per_gpu
  ~= quantized_weight_memory / (TP * PP)
```

其中：

```text
TP: tensor parallel，切分 Linear 权重和计算，但增加 all-reduce / all-gather 通信。
PP: pipeline parallel，按层切分模型，降低单卡权重显存，但可能引入 pipeline bubble。
DP: data parallel，每个 replica 一份完整模型，不降低单卡模型显存，但提高多请求总吞吐。
EP: expert parallel，MoE 中切分 expert 权重，但引入 all-to-all 和路由负载不均衡。
```

MoE 模型可以进一步拆成 shared weight 和 expert weight：

```text
shared_weight_memory_per_gpu
  ~= shared_weight_memory / (TP * PP)

expert_weight_memory_per_gpu
  ~= expert_weight_memory / EP
```

单卡可用权重预算建议从总显存中扣除 runtime、KV cache、activation workspace 和碎片余量：

```text
available_weight_memory_per_gpu =
  gpu_memory
  - runtime_reserved
  - kv_cache_budget
  - activation_workspace
  - fragmentation_margin
```

保守初值建议：

```text
runtime_reserved_ratio:        0.10 - 0.15
fragmentation_margin_ratio:    0.05 - 0.10
activation_workspace_ratio:    0.05 - 0.15
kv_cache_budget_gb:            根据 batch、seq_len、layers、hidden、kv dtype 估算
```

延迟/吞吐不要只按 bit 数线性缩放。推荐初始 proxy：

```text
latency(plan) =
  compute_latency(plan)
  + memory_bandwidth_latency(plan)
  + communication_latency(parallel)
  + kernel_launch_penalty(plan)
  + fusion_break_penalty(plan)
```

第一版可使用如下默认值，后续用实测 profile 替换：

```yaml
parallel:
  tp: 1
  pp: 1
  dp: 1
  ep: 1

memory_model:
  runtime_reserved_ratio: 0.12
  fragmentation_margin_ratio: 0.08
  activation_workspace_ratio: 0.10
  kv_cache_budget_gb: auto

latency_proxy:
  W16A16: 1.00
  W8A8: 0.70
  W4A8: 0.60
  W4A4: 0.55
  tp_comm_penalty: 0.05
  pp_bubble_penalty: 0.10
  ep_all_to_all_penalty: 0.15
  fusion_break_penalty: 0.20
```

注意：如果 W4A4 kernel 不成熟，不应假设它一定比 W8A8 快。此时 W4A4 的主要收益可以先建模为显存收益，而不是吞吐收益。

## 6. 敏感度和误差估计

由于目标包含 W4A4/W4A8/W8A8，activation error 很关键。不要只使用 weight MSE。

建议依次实现三种 error：

### 6.1 Weight reconstruction error

最便宜，适合初筛：

```text
error_w[g, p] =
  ||W_g - Q_p(W_g)||_2^2 / ||W_g||_2^2
```

缺点是无法反映 activation 分布，也不一定和最终 loss 相关。

### 6.2 Activation-aware reconstruction error

用 calibration activation 加权：

```text
error_xw[g, p] =
  E_x ||x W_g - Q_p(x) Q_p(W_g)||_2^2
  / E_x ||x W_g||_2^2
```

这里 `Q_p(x)` 根据候选精度选择 A4、A8 或 A16。

### 6.3 Group output error

最推荐作为主指标：

```text
error_y[g, p] =
  E_calib ||Y_fp16[g] - Y_quant[g, p]||_2^2
  / E_calib ||Y_fp16[g]||_2^2
```

实现方式：

```text
1. 跑一小批 calibration data。
2. 保存 group 输入和 FP16 输出。
3. 对每个候选精度 p，单独 fake-quant weight 和 activation。
4. 计算 group 输出误差。
```

优点是它同时捕捉了 weight 和 activation 误差，且开销远低于每个 plan 都跑完整模型评测。

### 6.4 可选：局部 loss / perplexity delta

对候选 plan 的 top-k 结果，可以再跑短 calibration loss：

```text
delta_loss(plan) = loss_quant(plan) - loss_fp16
```

这适合作为 beam search 后的 rerank，而不是每个候选组合都跑。

## 7. 搜索算法

### 7.1 表格化建模

每个 group 选择一个 precision：

```text
x[g, p] in {0, 1}
sum_p x[g, p] = 1
```

目标：

```text
min sum_g sum_p x[g, p] * error[g, p]
```

约束：

```text
sum_g sum_p x[g, p] * memory[g, p] <= memory_budget
sum_g sum_p x[g, p] * latency[g, p] <= latency_budget
sum_g sum_p x[g, p] * bpw[g, p] <= target_bpw
```

### 7.2 第一版：Lagrangian / greedy

最容易落地：

```text
score[g, p] =
  error[g, p]
  + lambda_mem * memory[g, p]
  + lambda_lat * latency[g, p]
  + lambda_kernel * kernel_cost[g, p]
```

对每组选择 score 最低的 precision，然后调节 `lambda_mem` 和 `lambda_lat`，直到满足预算。

适合快速实验和大模型。

### 7.3 第二版：Knapsack / DP

如果只约束平均 bpw 或 memory，可以把 budget 离散化后做 DP：

```text
dp[group_idx][budget] = min_error
```

优点是能找到更稳定的全局解。缺点是多个预算维度时复杂度较高。

### 7.4 第三版：Beam search + rerank

对大型模型和多个代价项，推荐 beam search：

```text
1. 按 layer 顺序扩展 precision assignment。
2. 每步保留 top-B 个 partial plan。
3. partial plan 的 score 包含 error、memory、latency 和 penalty。
4. 对最终 top-k plan 跑 calibration loss rerank。
```

Beam search 更容易加入复杂约束，例如每层最多出现两种精度、相邻层 dtype 切换惩罚等。

## 8. 推荐实现架构

建议把 MixPrecs 拆成几个相对独立的模块：

```text
mixprecs/
  planner/
    graph.py            # 识别模型结构和 fusion-aware group
    profile.py          # memory / latency / kernel / backend profile
    sensitivity.py      # calibration hooks 和 error table 计算
    search.py           # greedy / DP / beam search
    constraints.py      # 硬约束和软惩罚
    export.py           # 导出 AutoRound / LLM Compressor / INC 配置
  quant/
    fake_quant.py       # W4A4 / W4A8 / W8A8 fake quant
    mxfp.py             # MXFP4 / MXFP8 模拟
  eval/
    ppl.py
    lm_eval.py
```

### 8.1 Planner 和量化后端解耦

核心 planner 不应绑定某一个框架。推荐输出一个中间 plan：

```json
{
  "precision_set": ["W4A4", "W4A8", "W8A8", "W16A16"],
  "groups": {
    "model.layers.0.attn.qkv": {
      "modules": [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj"
      ],
      "precision": "W8A8"
    },
    "model.layers.0.mlp.gate_up": {
      "modules": [
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj"
      ],
      "precision": "W4A8"
    }
  }
}
```

然后再转换到具体框架：

```text
AutoRound layer_config
LLM Compressor recipe/config groups
Neural Compressor AutoRoundConfig 或 MXQuant config
自定义 fake quant eval config
可以转换到modelslim？
```

## 9. 框架选择建议

### 9.1 核心研究代码

建议使用：

```text
PyTorch + Transformers hooks + 自研 planner
```

原因：

```text
1. 易于收集 per-module activation 和 output。
2. 易于插入 fake quant。
3. 不被某个量化框架的 recipe 限制。
4. 方便同时导出到多个后端。
```

### 9.2 AutoRound

适合作为：

```text
1. 量化和导出后端之一。
2. layer_config / mixed precision baseline。
3. 已有 W/A quant scheme 的实验入口。
```

### 9.3 LLM Compressor

适合作为：

```text
1. activation quantization recipe 的工程接口。
2. compressed-tensors / vLLM 生态验证。
3. non-uniform quantization 的部署侧导出。
```

### 9.4 Neural Compressor / INC

适合作为：

```text
1. MXFP4 / MXFP8 mixed precision baseline。
2. target_bits、options、shared_layers 等接口的参考。
3. 对比已有自动混精策略。
```

## 10. Dense LLM 实验路线

第一阶段建议只做 Dense LLM：

```text
模型:
  Llama / Qwen / Mistral 系列小中规模模型

粒度:
  per-layer
  per-module-group: qkv / o / gate_up / down

候选精度:
  W4A4 / W4A8 / W8A8 / W16A16

约束:
  qkv 同精度
  gate_up 同精度
  每层最多 2 种精度
  unsupported backend path hard reject

指标:
  model size
  avg bpw
  calibration loss
  perplexity
  downstream eval
  latency proxy 或实测 latency
```

推荐 baseline：

```text
FP16/BF16
uniform W8A8
uniform W4A8
uniform W4A4
sensitivity ranking mixed precision
AutoRound / INC mixed precision baseline
MixPrecs fusion-aware planner
```

## 11. MoE 扩展路线

MoE 不建议第一版就做任意 expert-wise 自由搜索。推荐做 expert bucket。

### 11.1 MoE precision group

```text
shared attention:
  继续使用 dense 阶段的 qkv / o 分组

experts:
  每个 MoE layer 内，把 expert 分成 2-3 个 bucket
```

示例：

```text
hot experts:       W8A8 或 W16A16
normal experts:    W4A8
cold experts:      W4A4
```

### 11.2 Expert importance

可以组合以下指标：

```text
router hit frequency
router probability mass
expert output norm
expert activation quantization error
expert group output error
expert 对 calibration loss 的影响
```

### 11.3 MoE 硬件约束

```text
1. 同一个 MoE layer 内只允许 2-3 种 expert precision。
2. 相同 precision 的 expert 分到同一个 bucket。
3. grouped GEMM 按 precision bucket 执行。
4. 避免每个 expert 都有独立 dtype，防止 kernel launch 和 dispatch 成本失控。
```

## 12. 执行路线

执行路线建议按“先复现 baseline，再做独立 planner，再加硬件和精度验收闭环”的顺序推进。这样每一步都有可验证结果，不会一开始就被完整部署链路卡住。

### Milestone 0: Baseline 和接口对齐

目标：确认现有框架能表达基础混精配置，并建立可比较的 baseline。

```text
1. 跑通 AutoRound AutoScheme:
   options = W4A4 / W4A8 / W8A8 / W16A16 或 MXFP4 / MXFP8 / BF16。

2. 跑通手写 layer_config:
   固定 qkv、gate_up 等 group 的 precision，验证配置能生效。

3. 建立 uniform baseline:
   FP16/BF16、uniform W8A8、uniform W4A8、uniform W4A4。

4. 建立评测脚本:
   calibration loss、PPL、至少 1-2 个下游任务。

5. 明确后端限制:
   哪些 W/A 组合能真实导出，哪些只能 fake quant 研究。
```

产出：

```text
baseline_results.csv
backend_capability.yaml
uniform_quant_eval_report.md
```

### Milestone 1: Dense fake-quant planner

目标：实现与后端解耦的第一版 dense planner。

```text
1. 识别 transformer layer 和 qkv / gate_up group。
2. 实现 W4A4 / W4A8 / W8A8 / W16A16 fake quant。
3. 用 calibration data 计算 group output error table。
4. 实现 memory / avg_bpw cost。
5. 用 greedy、Lagrangian 或 DP 生成 plan。
6. 输出中间 precision plan 和搜索报告。
7. 跑 PPL 对比 uniform baseline 和 AutoScheme baseline。
```

产出：

```text
precision_plan.json
cost_table.json
search_report.json
target_bpw_to_ppl_curve.csv
```

### Milestone 2: Fusion-aware cost model

目标：让搜索结果默认硬件友好。

```text
1. 加入 qkv、gate_up 硬约束。
2. 加入每层 dtype 数量惩罚。
3. 加入 kernel_count proxy。
4. 加入 dtype switch penalty。
5. 加入 backend unsupported hard reject。
6. 对比自由 module-wise 搜索和 fusion-aware group 搜索。
```

产出：

```text
fusion_violation_report.json
kernel_count_proxy_report.json
free_vs_fusion_aware_ablation.md
```

### Milestone 3: 精度验收和自动回退

目标：解决“搜出来但下游任务不达标”的问题。

```text
1. 增加 accuracy target:
   ppl_delta_max、downstream_score_drop_max。

2. 内层搜索生成 top-k plan。

3. 外层对 top-k plan 跑 PPL / downstream eval。

4. 如果不达标，按 budget_schedule 自动重搜:
   target_bpw = 5.0 -> 5.5 -> 6.0 -> 6.5 -> 7.0。

5. 加入 fallback 策略:
   提升敏感模块到 W8A8/W16A16；
   收紧搜索粒度；
   扩大 calibration data。

6. 若最大预算仍不达标，返回 infeasible 并输出 Pareto frontier。
```

产出：

```text
pareto_frontier.csv
accuracy_gate_report.json
fallback_trace.json
infeasible_report.json
```

### Milestone 4: 并行感知 memory / latency proxy

目标：让同一个 plan 能在不同 TP/PP/DP/EP 下给出不同显存和吞吐估计。

```text
1. 增加 parallel config:
   tp、pp、dp、ep。

2. 实现 dense 权重显存估计:
   weight_memory_per_gpu ~= quantized_weight_memory / (TP * PP)。

3. 实现 MoE 权重显存估计:
   shared_weight / (TP * PP) + expert_weight / EP。

4. 扣除 runtime、KV cache、activation workspace、fragmentation margin。

5. 实现 latency proxy:
   compute + memory bandwidth + communication + kernel launch + fusion penalty。

6. 在不同 parallel config 下输出 plan 的 memory / latency / throughput proxy。
```

产出：

```text
parallel_profile.yaml
memory_estimator_report.json
latency_proxy_report.json
tp_pp_ep_ablation.csv
```

### Milestone 5: 后端导出和真实 profile

目标：把 planner 输出接到真实压缩和部署工具。

```text
1. 导出 AutoRound layer_config。
2. 导出 LLM Compressor recipe/config groups。
3. 导出 INC/Neural Compressor config。
4. 对能实际运行的后端做 latency / throughput sanity check。
5. 用真实 profile 替换部分 latency proxy。
6. 标注哪些结果是真实部署结果，哪些是 fake-quant/proxy 结果。
```

产出：

```text
autoround_layer_config.json
llm_compressor_recipe.yaml
inc_config.json
real_backend_profile.json
proxy_vs_real_latency.md
```

### Milestone 6: MoE expert bucket

目标：把 dense planner 平滑扩展到 MoE，同时避免任意 expert-wise 异构导致 grouped GEMM 失效。

```text
1. 统计 router hit frequency 和 probability mass。
2. 计算 expert-level sensitivity。
3. 每个 MoE layer 内把 expert 分成 2-3 个 precision bucket。
4. 相同 precision 的 expert 分桶执行。
5. 加入 EP 下的 expert memory 和 all-to-all penalty。
6. 对比 uniform expert precision 和 expert bucket mixed precision。
```

产出：

```text
expert_importance.json
expert_bucket_plan.json
moe_memory_latency_report.json
uniform_vs_bucketed_moe_eval.md
```

## 13. 论文/项目卖点

可以把项目表述为：

```text
Fusion-Aware Automatic Mixed Precision Search for W4A4/W4A8/W8A8 LLM Quantization
```

主要贡献：

```text
1. 面向 W4A4/W4A8/W8A8 的 activation-aware sensitivity，而不是只看 weight MSE。
2. 后端约束感知的 precision group 搜索，避免破坏 qkv、gate_up 等常见融合。
3. 同时支持 memory、avg bpw、latency proxy、kernel count 的多目标优化。
4. 引入下游任务精度验收和失败回退机制，输出 Pareto frontier 而不是单个孤立 plan。
5. 引入 TP/PP/DP/EP 并行配置下的 memory / latency proxy，使预算估计更贴近部署场景。
6. Dense LLM 先落地，MoE 通过 expert bucket 平滑扩展。
7. planner 与量化后端解耦，可导出到 AutoRound、LLM Compressor、INC 等框架。
```

## 14. 推荐默认配置

第一版默认配置建议：

```yaml
precision_set:
  - W4A4
  - W4A8
  - W8A8
  - W16A16

granularity: module_group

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

constraints:
  max_precisions_per_layer: 2
  reject_unsupported_backend: true
  qkv_same_precision: true
  gate_up_same_precision: true

objective:
  accuracy_loss: group_output_error
  memory_budget: null
  target_bpw: 6.0
  latency_budget: null
  ppl_delta_max: 0.2
  downstream_score_drop_max: 0.5
  lambda_latency: 0.1
  lambda_kernel: 0.05
  lambda_fusion: 1.0

accuracy_gate:
  eval_topk: 8
  budget_schedule: [5.0, 5.5, 6.0, 6.5, 7.0]
  fallback:
    promote_sensitive_groups: true
    fallback_precision_order: [W4A4, W4A8, W8A8, W16A16]
    return_infeasible_if_failed: true

parallel:
  tp: 1
  pp: 1
  dp: 1
  ep: 1

memory_model:
  runtime_reserved_ratio: 0.12
  fragmentation_margin_ratio: 0.08
  activation_workspace_ratio: 0.10
  kv_cache_budget_gb: auto

latency_proxy:
  W16A16: 1.00
  W8A8: 0.70
  W4A8: 0.60
  W4A4: 0.55
  tp_comm_penalty: 0.05
  pp_bubble_penalty: 0.10
  ep_all_to_all_penalty: 0.15
  fusion_break_penalty: 0.20

search:
  method: lagrangian
  rerank_topk_with_calib_loss: 8
  output_pareto_frontier: true
```

## 15. 关键结论

这个方向的核心不是追求任意精度组合，而是在有限、硬件友好的候选集合中搜索：

```text
W4A4 / W4A8 / W8A8 / W16A16
```

并且把以下因素显式放进 planner：

```text
1. activation-aware 误差。
2. 显存和平均 bpw。
3. 延迟 proxy 或实测 latency。
4. qkv / gate_up 融合约束。
5. kernel count 和 dtype 切换成本。
6. 下游任务精度验收和失败回退。
7. TP/PP/DP/EP 并行方式下的 memory / latency 估计。
```

Dense LLM 可以先用 precision group 做稳定落地，MoE 后续通过 expert bucket 扩展。最终输出不应只是一个混精配置，而应包括 plan、搜索报告、Pareto frontier、精度验收结果、并行配置下的显存/延迟估计，以及失败时的下一档预算建议。这样既保留算法研究空间，又避免陷入底层 kernel 开发。
