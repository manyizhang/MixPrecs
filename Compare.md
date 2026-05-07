# msmodelslim 自动混合精度能力对比与完善建议

## 1. 背景和结论

本文档对 `/data/zhangmy/workspace/project/MixPrecs/msmodelslim` 中已有的自动混合精度/自动精度调优能力进行整理，并对比 `/data/zhangmy/workspace/project/MixPrecs/neural-compressor` 与 `/data/zhangmy/workspace/project/MixPrecs/auto-round` 中可参考的设计。

这里的“自动混合精度”需要先做一个区分：

- `msmodelslim` 当前主线不是训练时的 PyTorch AMP/autocast，而是量化场景下的自动精度调优：自动生成量化配置、自动选择回退层、自动评估精度，并缓存历史结果。
- 旧版 LLM PTQ 中已经有 `disable_level`、`amp_num`、`mix_cfg`、`rollback_names` 等机制，可以理解为早期的层级混合精度/浮点回退能力。
- 新版 `auto_tuning` 则提供了更完整的调优应用框架，包括调优计划、策略插件、量化服务、评估服务、历史记录和精度缓存。

总体结论：

`msmodelslim` 已经具备自动调优的框架基础，但搜索目标和搜索空间还比较窄。目前更像“自动找回退层 + 尝试离群值抑制策略”，还不是 AutoRound AutoScheme 那种“按 bit 预算和层敏感度自动生成逐层混合精度配置”的 planner。后续可以参考 neural-compressor 的通用 autotune 框架和 auto-round 的 AutoScheme，把 msmodelslim 扩展成支持 W4A4/W4A8/W8A8/BF16 等多状态的硬件友好混合精度搜索器。

## 2. msmodelslim 当前已实现能力

### 2.1 旧版 LLM PTQ 的回退和混合配置能力

旧版路径主要分布在：

- `msmodelslim/pytorch/llm_ptq/llm_ptq_tools/quant_tools.py`
- `msmodelslim/pytorch/llm_ptq/llm_ptq_tools/layer_config_manager.py`
- `msmodelslim/pytorch/llm_ptq/llm_ptq_tools/layer_select.py`
- `msmodelslim/pytorch/llm_ptq/llm_ptq_tools/quant_config/quant_config_classes/config_utils.py`

已支持能力：

1. `disable_level`

   `Calibrator` 支持 `disable_level='L0'/'L1'/...`。当 `disable_level` 非 `L0` 时，会按层敏感度选择一定数量的层回退为浮点计算。

2. 自动回退部分层

   当前逻辑会自动回退：

   - 用户通过 `disable_names` 指定的层。
   - 最后一个 Linear，通常是 `lm_head`。
   - `Conv2d` 层。
   - 根据校准数据和敏感度指标选出的高风险 Linear 层。

3. `amp_num` / `use_amp`

   低 bit 稀疏量化场景下，`disable_level` 会触发 `use_amp=True`，并把 `amp_num` 设置为对应回退数量。`run_amp()` 会根据每层输入统计值排序，选择前 `amp_num` 个高风险层禁用量化。

4. `mix_cfg`

   `LayerConfigManager` 支持按层名或通配符指定量化类型，例如：

   - `rollback`: W16A16
   - `default`: W8A8
   - `w8a8`
   - `w8a8_dynamic`
   - `w8a16`

   这已经具备了手动 per-layer 混合配置的基础。

5. `LayerSelector`

   `LayerSelector` 支持基于 activation 的统计指标对层排序，并按 disable level、threshold 等方式选择回退层。当前支持的方法包括 `std` 和部分环境下的 `quantile`。

### 2.2 新版 auto_tuning 应用框架

新版路径主要分布在：

- `msmodelslim/app/auto_tuning/application.py`
- `msmodelslim/core/tune_strategy/interface.py`
- `msmodelslim/core/tune_strategy/standing_high/strategy.py`
- `msmodelslim/core/tune_strategy/standing_high_with_experience/strategy.py`
- `msmodelslim/core/tune_strategy/common/config_builder/expert_experience/`

主流程如下：

```text
读取模型路径和调优配置
  -> 创建模型适配器
  -> 读取 tuning plan
  -> 创建 tuning strategy
  -> strategy 生成 PracticeConfig
  -> quantization_service 执行量化
  -> evaluation_service 拉起服务并评估
  -> 写入 history.yaml 和 accuracy.yaml
  -> 将评估结果送回 strategy，继续生成下一个候选配置
```

已支持能力：

1. 插件化策略

   通过 `StrategyConfig` 和 `ITuningStrategy` 抽象调优策略，不同策略可以生成不同的 `PracticeConfig`。

2. 自动量化和自动评估闭环

   每次迭代都会执行：

   ```text
   PracticeConfig -> 量化模型 -> vLLM-Ascend 服务化 -> AISBench 评估 -> EvaluateResult
   ```

3. 精度缓存

   `accuracy.yaml` 会缓存已评估过的量化配置和评估配置。重新运行时，如果当前 practice 和 evaluation 完全一致，可以直接复用历史精度结果，避免重复评估。

4. 调优历史

   `history.yaml` 记录每次迭代的配置和评估结果，便于复现和分析。

5. `standing_high` 策略

   `standing_high` 的核心逻辑是：

   - 首先尝试无回退层的量化配置。
   - 如果精度满足，则停止。
   - 如果不满足，则通过二分搜索找到能满足精度目标的最小回退层级。
   - 在满足精度的基础上逐步减少回退层数量，尝试更激进配置。
   - 同时在多个离群值抑制策略中轮换选择。

6. `standing_high_with_experience` 策略

   该策略通过专家经验表自动生成：

   - 基础量化配置。
   - 结构类型到量化配置的映射。
   - 离群值抑制策略候选空间。

   当前专家经验支持的量化类型主要是：

   - `w8a8`
   - `w4a8`

   结构类型包括：

   - `MHA`
   - `GQA`
   - `MLA`
   - `FFN`
   - `MoE`
   - `DSA`
   - `SWA`
   - `GatedDeltaNet`

## 3. msmodelslim 当前不足

### 3.1 搜索目标单一

当前主要判断 `EvaluateResult.is_satisfied`，也就是精度是否达标。还没有把以下目标统一纳入搜索：

- 模型大小
- 平均 bit / bpw
- 推理延迟
- 吞吐
- 显存峰值
- kernel 支持程度
- fusion 友好程度

这会导致搜索结果可能精度达标，但不一定是性能或压缩率最优。

### 3.2 搜索空间偏窄

`standing_high` 主要搜索：

- 回退多少层。
- 回退哪些高敏感层。
- 使用哪种离群值抑制策略。

它还没有系统搜索：

- 每层 W4A4 / W4A8 / W8A8 / W16A16。
- 每层不同 group size。
- 每层不同 scale layout。
- 不同 module group 的共享精度。
- 基于目标平均 bit 的全局分配。

因此当前更像自动 fallback，而不是完整 mixed precision planner。

### 3.3 敏感度指标还不够强

当前可用指标主要是 activation range、std、quantile、max input 等。这些指标计算便宜，但和最终 loss/accuracy 的相关性有限。

缺少 AutoRound 中更强的敏感度估计：

- weight quantization delta。
- activation quantization delta。
- gradient * quantization error。
- loss proxy。
- 多候选 scheme 下的 per-layer loss/bit trade-off。

### 3.4 专家经验仍然偏静态

`standing_high_with_experience` 中 `_auto_detect_structure_configs()` 仍是预留接口，当前没有真正自动识别模型结构。用户仍需要手动提供 `structure_configs`，否则只能退化到默认结构。

这会影响：

- MoE / MLA / DSA / SWA 等结构的自动识别。
- QKV、gate/up、expert、shared expert 等模块的自动分组。
- 后端融合约束的自动生成。

### 3.5 最优结果管理不完善

`auto_tuning` 会记录历史和缓存精度，但主流程里的 `quant_model` 更接近“最后一次量化结果”。如果因为超时或达到最大迭代次数退出，最后一次不一定是历史最优配置。

更合理的方式是维护一个 `best_practice`：

```text
best_practice = 精度满足时压缩率最高 / 延迟最低 / 回退层最少的配置
```

或者：

```text
best_practice = 所有尝试中 weighted objective 最优的配置
```

### 3.6 旧版和新版配置表达不统一

旧版使用：

- `disable_level`
- `disable_names`
- `amp_num`
- `mix_cfg`
- `rollback_names`

新版使用：

- `PracticeConfig`
- `process`
- `LinearProcessorConfig.include/exclude`
- `qconfig`
- tuning strategy

两套表达可以互相转化，但目前缺少统一的中间层，例如：

```text
PrecisionPlan:
  group_name -> precision_state
```

后续如果要做 W4A4/W4A8/W8A8/BF16 planner，建议先引入统一 plan 表达，再分别导出到旧版、新版或第三方格式。

## 4. neural-compressor 可参考点

`neural-compressor` 的优势是通用 autotune 框架比较清晰，适合参考其调优控制流。

相关路径：

- `neural_compressor/common/base_tuning.py`
- `neural_compressor/torch/quantization/autotune.py`
- `neural_compressor/torch/quantization/config.py`
- `neural_compressor/torch/algorithms/mixed_precision/`

### 4.1 TuningConfig / ConfigLoader / Sampler

neural-compressor 把调优抽象成：

```text
TuningConfig:
  - config_set
  - sampler
  - tolerable_loss
  - max_trials

ConfigLoader:
  - 展开 config_set
  - 按 sampler 生成候选配置
  - 跳过已验证配置
```

这比 msmodelslim 当前策略内部手写搜索更通用。

可借鉴方向：

- 为 msmodelslim 增加通用 search space 展开器。
- 支持不同 sampler，例如 sequential、random、greedy、bayesian、cost-aware。
- 支持跳过已评估 practice。
- 把 `MAX_ITERATION = 30` 改成配置项。

### 4.2 baseline + tolerable_loss

neural-compressor 会先评估 FP32 baseline，然后用相对精度损失判断是否达标：

```text
relative_loss = (baseline - quant_result) / baseline
relative_loss <= tolerable_loss
```

msmodelslim 当前依赖用户手动配置 target/tolerance。可以同时支持两种方式：

- 绝对目标：accuracy >= target - tolerance。
- 相对目标：accuracy >= baseline * (1 - tolerable_loss)。

相对目标对不同数据集更稳，不需要用户提前知道浮点模型精度。

### 4.3 TuningMonitor 和 best trial

neural-compressor 会记录每次 trial，并能返回 best trial。如果当前 trial 不是历史最优，会用 best config 重新量化。

msmodelslim 可以补充：

- `best_practice` 选择。
- `best_evaluate_result` 记录。
- 调优结束时导出最优配置，而不是只保留最后一次配置。
- history 中增加 objective score。

### 4.4 真正的 FP16/BF16/FP32 mixed precision

neural-compressor 的 `MixedPrecisionConfig` 支持：

```python
MixedPrecisionConfig(dtype=["fp16", "bf16", "fp32"])
```

并通过 wrapper 对 Linear/Conv 等 module 使用 autocast，必要时 fallback 到 FP32。

如果 msmodelslim 后续希望覆盖非量化的浮点混精，可以参考这一层：

- 引入 `FloatPrecisionProcessor`。
- 支持 `fp16/bf16/fp32` per-module 配置。
- 对不稳定层自动 fallback 到 fp32。
- 作为量化失败时的 fallback 状态。

## 5. auto-round 可参考点

`auto-round` 的优势是 AutoScheme：按目标平均 bit 和层敏感度自动生成逐层混合配置。它更接近 MixPrecs 后续要做的 precision planner。

相关路径：

- `auto_round/auto_scheme/gen_auto_scheme.py`
- `auto_round/auto_scheme/delta_loss.py`
- `auto_round/auto_scheme/utils.py`
- `auto_round/compressors/base.py`
- `auto-round/docs/step_by_step_CN.md`

### 5.1 AutoScheme 抽象

AutoRound 的 `AutoScheme` 核心输入是：

```python
AutoScheme(
    avg_bits=target_bits,
    options=("W2A16", "W4A16", "W8A16"),
    shared_layers=shared_layers,
    ignore_scale_zp_bits=True,
)
```

它会输出：

```text
layer_config:
  layer_name -> selected_quant_scheme
```

msmodelslim 可以设计类似接口：

```yaml
strategy:
  type: mixed_precision_planner
  target_avg_bits: 5.0
  options:
    - w4a4
    - w4a8
    - w8a8
    - bf16
  shared_groups:
    - ["*.self_attn.q_proj", "*.self_attn.k_proj", "*.self_attn.v_proj"]
    - ["*.mlp.gate_proj", "*.mlp.up_proj"]
```

### 5.2 层敏感度和 bit 预算

AutoRound 会对每个候选 scheme 计算每层代价：

```text
layer -> scheme -> (bit_cost, loss_cost)
```

再在目标 bit budget 下选择全局较优组合。

msmodelslim 可以参考这个流程：

```text
1. 枚举 precision group。
2. 对每个 group 和候选 precision 计算 error proxy。
3. 计算每个候选 precision 的 bit/memory/latency 成本。
4. 使用 DP 或 greedy search 生成 PrecisionPlan。
5. 把 PrecisionPlan 转成 PracticeConfig。
6. 量化并评估。
```

### 5.3 shared_layers / fusion-aware group

AutoRound 支持 `shared_layers`，用于让 QKV、MoE fused 层共享同一量化配置。这点对硬件友好非常重要。

msmodelslim 后续应该把搜索单位从单个 Linear 提升为 precision group，例如：

```text
每层:
  attn.qkv    = q_proj + k_proj + v_proj
  attn.o      = o_proj
  mlp.gate_up = gate_proj + up_proj
  mlp.down    = down_proj

全局:
  embed_tokens
  lm_head
```

这样可以避免产生后端难以支持的组合，例如 q/k/v 三个 projection 使用不同精度。

### 5.4 平均 bit 计算

AutoRound 的 `compute_layer_bits()` 不只计算权重 bit，还会估算 scale 和 zero point 的开销。

msmodelslim 当前如果要支持 `target_avg_bits` 或模型大小预算，也应该引入类似计算：

```text
effective_bits =
  weight_bits
  + scale_bits / group_size
  + zero_point_bits / group_size
  + metadata_bits / group_size
```

这样 W4A8、W8A8、MXFP4、MXFP8 等方案才能公平比较。

### 5.5 低显存评分路径

AutoRound 在 AutoScheme 中考虑了 `low_gpu_mem_usage`、`low_cpu_mem_usage`、offload、分块前向/反向等问题。

msmodelslim 面向大模型时也需要类似能力，否则真正做 per-layer/per-scheme 评分时会很容易爆显存。

## 6. 建议新增 mixed_precision_planner 策略

建议在 msmodelslim 新增一个独立策略：

```text
msmodelslim/core/tune_strategy/mixed_precision_planner/
```

目标是作为 `standing_high` 的升级版，而不是直接修改现有策略。

### 6.1 输入协议建议

示例 YAML：

```yaml
strategy:
  type: mixed_precision_planner

  target:
    avg_bits: 5.0
    tolerable_loss: 0.01
    optimize: accuracy_size

  options:
    - name: w4a4
      weight:
        dtype: int4
        scope: per_channel
        method: ssz
      act:
        dtype: int4
        scope: per_token
        method: minmax

    - name: w4a8
      weight:
        dtype: int4
        scope: per_channel
        method: ssz
      act:
        dtype: int8
        scope: per_token
        method: minmax

    - name: w8a8
      weight:
        dtype: int8
        scope: per_channel
        method: minmax
      act:
        dtype: int8
        scope: per_token
        method: minmax

    - name: bf16
      fallback: true

  groups:
    granularity: module_group
    shared_layers:
      - ["*.self_attn.q_proj", "*.self_attn.k_proj", "*.self_attn.v_proj"]
      - ["*.mlp.gate_proj", "*.mlp.up_proj"]

  constraints:
    force_lm_head_fp16: true
    force_embedding_fp16: true
    backend: ascend
```

### 6.2 内部数据结构建议

引入统一中间表达：

```python
PrecisionOption:
    name
    qconfig
    effective_bits
    backend_support

PrecisionGroup:
    name
    layer_names
    group_type
    num_params

PrecisionPlan:
    group_name -> precision_option_name
```

再提供导出器：

```text
PrecisionPlan -> ModelslimV1ServiceConfig
PrecisionPlan -> old mix_cfg
PrecisionPlan -> AutoRound layer_config
```

这样可以避免旧版和新版配置割裂。

### 6.3 搜索算法建议

第一阶段实现 greedy：

```text
1. 初始全部使用最低 bit，例如 W4A4。
2. 评估每个 group 升级到更高精度的收益/成本。
3. 按收益成本比逐步升级，直到精度 proxy 或 bit 预算满足。
```

第二阶段实现 DP：

```text
输入:
  group_i 的候选 option_j
  cost_bits[i][j]
  cost_error[i][j]

目标:
  在 sum bits <= budget 下最小化 sum error
```

第三阶段接入真实评估闭环：

```text
1. planner 先用 proxy 生成若干候选 plan。
2. auto_tuning 框架逐个量化评估。
3. 根据真实 accuracy 更新 best_plan。
4. 必要时继续局部搜索。
```

## 7. 推荐开发路线

### 阶段 1：统一配置表达

目标：

- 定义 `PrecisionOption`、`PrecisionGroup`、`PrecisionPlan`。
- 支持从模型自动抽取 Linear group。
- 支持手写 `shared_layers`。
- 支持导出到 `PracticeConfig`。

价值：

- 打通 planner 和现有量化服务。
- 不改变现有 `standing_high`，风险低。

### 阶段 2：实现 bit/memory 预算

目标：

- 参考 AutoRound 实现 `compute_layer_bits()`。
- 支持 `target_avg_bits`。
- 支持 scale/zp 开销估计。
- 支持固定层，例如 `lm_head -> bf16`。

价值：

- 可以自动生成满足平均 bit 的混合配置。

### 阶段 3：实现敏感度评分

目标：

- 第一版使用 weight MSE 和 activation-aware MSE。
- 第二版加入 gradient * quantization error。
- 第三版加入真实评估反馈。

价值：

- 从“按经验回退”升级为“按误差收益分配精度”。

### 阶段 4：接入 auto_tuning

目标：

- 新增 `MixedPrecisionPlannerStrategy`。
- 通过 generator 产出多个 `PracticeConfig`。
- 使用现有 AISBench/vLLM 评估链路。
- 复用 `accuracy.yaml`。

价值：

- 保持和现有 msmodelslim 自动调优体验一致。

### 阶段 5：补齐 best trial 和 baseline

目标：

- 参考 neural-compressor 增加 baseline 评估。
- 支持 `tolerable_loss`。
- 维护 best practice。
- 调优结束导出历史最优模型和配置。

价值：

- 避免最终结果只是最后一次 trial。
- 用户不需要手动写死目标精度。

### 阶段 6：硬件友好约束

目标：

- 后端支持矩阵。
- QKV / gate_up / MoE shared expert 强制同精度。
- shape / group size / tile 约束。
- latency profile 或 proxy。

价值：

- 生成的 plan 更可能真实加速，而不是只在理论上压缩。

## 8. 建议优先级

优先级从高到低：

1. `PrecisionPlan` 中间表达。
2. `target_avg_bits` 和 bit 预算计算。
3. `shared_layers` / fusion-aware group。
4. `MixedPrecisionPlannerStrategy` 接入 `auto_tuning`。
5. best trial 和 baseline/tolerable_loss。
6. activation-aware / gradient-aware 敏感度。
7. latency/profile/backend constraint。
8. 自动结构识别和专家经验表扩展。

## 9. 一句话总结

`msmodelslim` 已经有自动调优闭环和回退层搜索能力；`neural-compressor` 可以补通用 autotune 控制、baseline 和 best trial；`auto-round` 可以补目标平均 bit、层敏感度和逐层混合配置生成。建议新增 `mixed_precision_planner` 策略，把三者的优势合并成一个硬件友好的 W4A4/W4A8/W8A8/BF16 自动混合精度搜索器。
