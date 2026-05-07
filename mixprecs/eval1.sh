#!/bin/bash
cd "$(dirname "$0")/.." || exit 1


MODEL_DIR=/data/zhangmy/workspace/models/Qwen3-8B
LMEVAL_TASKS="arc_easy arc_challenge piqa hellaswag winogrande"
LMEVAL_CACHE=/data/zhangmy/workspace/datasets/hf_cache
# GROUP_PLAN_AVGBITS6=outputs/qwen3_8b_plan_avgbits6_group_output_error_g144_s4_l128.json
# SIGNROUND_PLAN_AVGBITS6=outputs/qwen3_8b_plan_avgbits6_signroundv2_proxy.json
# CONTROL_FRONT_PLAN_AVGBITS6=outputs/qwen3_8b_plan_avgbits6_control_front_rollback_w4a8_to_w8a8.json
# CONTROL_BACK_PLAN_AVGBITS6=outputs/qwen3_8b_plan_avgbits6_control_back_rollback_w4a8_to_w8a8.json
export HF_DATASETS_CACHE="$LMEVAL_CACHE"
export PYTHONPATH=/data/zhangmy/workspace/project/MixPrecs:$PYTHONPATH
DEVICE=$1
# run_lmeval() {
#   conda run -n lmeval env PYTHONPATH=. HF_DATASETS_CACHE="$LMEVAL_CACHE" python "$@"
# }

# python -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --output outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_baseline.json \
#   --device cuda:0 \
#   --batch-size 8 \
#   --dtype bf16

# python -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --plan  /data/zhangmy/workspace/project/MixPrecs/outputs/qwen3_8b_plan_uniform_w4a8_int_group_output_error_g144_s4_l128.json \
#   --output outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_uniform_w4a8_int.json \
#   --device $DEVICE \
#   --batch-size 8 \
#   --dtype bf16

# python -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --plan  /data/zhangmy/workspace/project/MixPrecs/outputs/qwen3_8b_plan_uniform_w8a8_int_group_output_error_g144_s4_l128.json\
#   --output outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_uniform_w8a8_int.json \
#   --device $DEVICE \
#   --batch-size 8 \
#   --dtype bf16

# python -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --plan "$CONTROL_FRONT_PLAN_AVGBITS6" \
#   --output outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_control_front_rollback.json \
#   --device cuda:0 \
#   --batch-size 8 \
#   --dtype bf16

# python -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --plan "$CONTROL_BACK_PLAN_AVGBITS6" \
#   --output outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_control_back_rollback.json \
#   --device cuda:0 \
#   --batch-size 8 \
#   --dtype bf16

python -m mixprecs summarize-lmeval \
  --inputs \
    outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_baseline.json \
    outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_group_output_error.json \
    outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_signroundv2_proxy.json \
    outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_control_front_rollback.json \
    outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_control_back_rollback.json \
    outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_uniform_w8a8_int.json \
    outputs/eval_results/qwen3_8b_lmeval_arc_piqa_hellaswag_winogrande_plan_avgbits6_uniform_w4a8_int.json \
  --output outputs/eval_results/downstream_eval_results_lmeval.csv
