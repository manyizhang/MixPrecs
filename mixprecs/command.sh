#!/usr/bin/env bash

# MixPrecs Stage 1 command reference

MODEL_DIR=/data/zhangmy/workspace/models/Qwen3-8B
DATA_DIR=/data/zhangmy/workspace/datasets/wikitext/wikitext-2-raw-v1
DATA_FILE=$DATA_DIR/wiki.test.raw

GROUP_MAP=outputs/qwen3_8b_group_map.json
PRECISION_OPTIONS=mixprecs/configs/precision_options_stage1.json
CAPABILITY=mixprecs/configs/backend_capability_stage1.json
COST_TABLE=outputs/qwen3_8b_cost_table.json
GROUP_ERROR_TABLE=outputs/qwen3_8b_cost_table_group_output_error_g144_s4_l128.json
PLAN=outputs/qwen3_8b_plan_avgbits6_group_output_error_g144_s4_l128.json

BASELINE_PPL=outputs/qwen3_8b_ppl_wikitext2_raw_baseline_segmented_s2048_n32.json
PLAN_PPL=outputs/qwen3_8b_ppl_wikitext2_raw_plan_avgbits6_segmented_s2048_n32.json

UNIFORM_W8A8_PLAN=outputs/qwen3_8b_plan_uniform_w8a8_int_group_output_error_g144_s4_l128.json
UNIFORM_W4A8_PLAN=outputs/qwen3_8b_plan_uniform_w4a8_int_group_output_error_g144_s4_l128.json
UNIFORM_W4A4_PLAN=outputs/qwen3_8b_plan_uniform_w4a4_int_group_output_error_g144_s4_l128.json

UNIFORM_W8A8_PPL=outputs/qwen3_8b_ppl_wikitext2_raw_uniform_w8a8_s2048_n32.json
UNIFORM_W4A8_PPL=outputs/qwen3_8b_ppl_wikitext2_raw_uniform_w4a8_s2048_n32.json
UNIFORM_W4A4_PPL=outputs/qwen3_8b_ppl_wikitext2_raw_uniform_w4a4_s2048_n32.json

run() {
  conda run -n mixprecs env PYTHONPATH=. python "$@"
}

# 1) Build group map
# run -m mixprecs group-model \
#   --model "$MODEL_DIR" \
#   --output "$GROUP_MAP"

# 2) Build cost table
# run -m mixprecs build-cost-table \
#   --group-map "$GROUP_MAP" \
#   --precision-options "$PRECISION_OPTIONS" \
#   --capability "$CAPABILITY" \
#   --output "$COST_TABLE"

# 3) Compute group output error
# run -m mixprecs compute-group-output-error \
#   --cost-table "$COST_TABLE" \
#   --group-map "$GROUP_MAP" \
#   --precision-options "$PRECISION_OPTIONS" \
#   --model "$MODEL_DIR" \
#   --output "$GROUP_ERROR_TABLE" \
#   --max-groups 144 \
#   --max-samples 4 \
#   --seqlen 128 \
#   --device cuda:0

# 4) Search plan
# run -m mixprecs search-plan \
#   --cost-table "$GROUP_ERROR_TABLE" \
#   --precision-options "$PRECISION_OPTIONS" \
#   --target-bpw 6.0 \
#   --error-field group_output_error \
#   --output "$PLAN"

# 5) Validate plan
# run -m mixprecs validate-plan \
#   --plan "$PLAN" \
#   --capability "$CAPABILITY" \
#   --output outputs/qwen3_8b_plan_avgbits6_group_output_error_g144_s4_l128_validation.json

# 6) Export plan to backends
# run -m mixprecs export --plan "$PLAN" --target autoround --output outputs/qwen3_8b_plan_avgbits6_group_output_error_g144_s4_l128_autoround.json
# run -m mixprecs export --plan "$PLAN" --target msmodelslim --output outputs/qwen3_8b_plan_avgbits6_group_output_error_g144_s4_l128_msmodelslim.json
# run -m mixprecs export --plan "$PLAN" --target neural_compressor --output outputs/qwen3_8b_plan_avgbits6_group_output_error_g144_s4_l128_neural_compressor.json

# 7) Baseline PPL
# run -m mixprecs eval-ppl \
#   --model "$MODEL_DIR" \
#   --data "$DATA_FILE" \
#   --output "$BASELINE_PPL" \
#   --device cuda:0 \
#   --seqlen 2048 \
#   --max-samples 32

# 8) Plan PPL
# run -m mixprecs eval-ppl \
#   --model "$MODEL_DIR" \
#   --data "$DATA_FILE" \
#   --plan "$PLAN" \
#   --output "$PLAN_PPL" \
#   --device cuda:0 \
#   --seqlen 2048 \
#   --max-samples 32

# 9) Uniform baselines
# run -m mixprecs eval-ppl --model "$MODEL_DIR" --data "$DATA_FILE" --plan "$UNIFORM_W8A8_PLAN" --output "$UNIFORM_W8A8_PPL" --device cuda:0 --seqlen 2048 --max-samples 32
# run -m mixprecs eval-ppl --model "$MODEL_DIR" --data "$DATA_FILE" --plan "$UNIFORM_W4A8_PLAN" --output "$UNIFORM_W4A8_PPL" --device cuda:0 --seqlen 2048 --max-samples 32
# run -m mixprecs eval-ppl --model "$MODEL_DIR" --data "$DATA_FILE" --plan "$UNIFORM_W4A4_PLAN" --output "$UNIFORM_W4A4_PPL" --device cuda:0 --seqlen 2048 --max-samples 32

# 10) Weight error table
# run -m mixprecs compute-weight-error \
#   --cost-table "$COST_TABLE" \
#   --group-map "$GROUP_MAP" \
#   --precision-options "$PRECISION_OPTIONS" \
#   --model "$MODEL_DIR" \
#   --output outputs/qwen3_8b_cost_table_weight_error.json

# 11) SignRound-v2 style proxy
# run -m mixprecs compute-signroundv2-proxy \
#   --cost-table "$COST_TABLE" \
#   --group-map "$GROUP_MAP" \
#   --precision-options "$PRECISION_OPTIONS" \
#   --model "$MODEL_DIR" \
#   --output outputs/qwen3_8b_cost_table_signroundv2_proxy.json \
#   --max-groups 144 \
#   --max-samples 4 \
#   --seqlen 128 \
#   --device cuda:0

# 11) Avg-bits sweep
# for bpw in 4.0 4.5 5.0 5.5 6.0 6.5 7.0 8.0; do
#   tag=${bpw/./p}
#   run -m mixprecs search-plan \
#     --cost-table "$GROUP_ERROR_TABLE" \
#     --precision-options "$PRECISION_OPTIONS" \
#     --target-bpw "$bpw" \
#     --error-field group_output_error \
#     --output "outputs/qwen3_8b_plan_avgbits${tag}_group_output_error_g144_s4_l128.json"
# done

# 12) Avg-bits sweep validation/export
# for bpw in 4.0 4.5 5.0 5.5 6.0 6.5 7.0 8.0; do
#   tag=${bpw/./p}
#   plan="outputs/qwen3_8b_plan_avgbits${tag}_group_output_error_g144_s4_l128.json"
#   run -m mixprecs validate-plan --plan "$plan" --capability "$CAPABILITY" \
#     --output "outputs/qwen3_8b_plan_avgbits${tag}_group_output_error_g144_s4_l128_validation.json"
#   run -m mixprecs export --plan "$plan" --target autoround \
#     --output "outputs/qwen3_8b_plan_avgbits${tag}_group_output_error_g144_s4_l128_autoround.json"
#   run -m mixprecs export --plan "$plan" --target msmodelslim \
#     --output "outputs/qwen3_8b_plan_avgbits${tag}_group_output_error_g144_s4_l128_msmodelslim.json"
#   run -m mixprecs export --plan "$plan" --target neural_compressor \
#     --output "outputs/qwen3_8b_plan_avgbits${tag}_group_output_error_g144_s4_l128_neural_compressor.json"
# done

# 13) Avg-bits sweep PPL
# for bpw in 4.0 4.5 5.0 5.5 6.0 6.5 7.0 8.0; do
#   tag=${bpw/./p}
#   run -m mixprecs eval-ppl \
#     --model "$MODEL_DIR" \
#     --data "$DATA_FILE" \
#     --plan "outputs/qwen3_8b_plan_avgbits${tag}_group_output_error_g144_s4_l128.json" \
#     --output "outputs/qwen3_8b_ppl_wikitext2_raw_plan_avgbits${tag}_segmented_s2048_n32.json" \
#     --device cuda:0 \
#     --seqlen 2048 \
#     --max-samples 32
# done

# 14) Downstream lm-eval in the lmeval environment
LMEVAL_TASKS="arc_easy arc_challenge piqa hellaswag winogrande"
LMEVAL_CACHE=/data/zhangmy/workspace/datasets/hf_cache
GROUP_PLAN_AVGBITS6=outputs/qwen3_8b_plan_avgbits6_group_output_error_g144_s4_l128.json
SIGNROUND_PLAN_AVGBITS6=outputs/qwen3_8b_plan_avgbits6_signroundv2_proxy.json

run_lmeval() {
  conda run -n lmeval env PYTHONPATH=. HF_DATASETS_CACHE="$LMEVAL_CACHE" python "$@"
}

# run_lmeval -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --output outputs/qwen3_8b_lmeval_arc_piqa_hellaswag_limit200_baseline.json \
#   --device cuda:0 \
#   --batch-size 1 \
#   --limit 200 \
#   --dtype bf16

# run_lmeval -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --plan "$GROUP_PLAN_AVGBITS6" \
#   --output outputs/qwen3_8b_lmeval_arc_piqa_hellaswag_limit200_plan_avgbits6_group_output_error.json \
#   --device cuda:0 \
#   --batch-size 1 \
#   --limit 200 \
#   --dtype bf16

# run_lmeval -m mixprecs eval-lmeval \
#   --model "$MODEL_DIR" \
#   --tasks $LMEVAL_TASKS \
#   --plan "$SIGNROUND_PLAN_AVGBITS6" \
#   --output outputs/qwen3_8b_lmeval_arc_piqa_hellaswag_limit200_plan_avgbits6_signroundv2_proxy.json \
#   --device cuda:0 \
#   --batch-size 1 \
#   --limit 200 \
#   --dtype bf16

# conda run -n lmeval env PYTHONPATH=. python -m mixprecs summarize-lmeval \
#   --inputs \
#     outputs/qwen3_8b_lmeval_arc_piqa_hellaswag_limit200_baseline.json \
#     outputs/qwen3_8b_lmeval_arc_piqa_hellaswag_limit200_plan_avgbits6_group_output_error.json \
#     outputs/qwen3_8b_lmeval_arc_piqa_hellaswag_limit200_plan_avgbits6_signroundv2_proxy.json \
#   --output outputs/downstream_eval_results_lmeval_limit200.csv
