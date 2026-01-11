#!/usr/bin/env bash
echo "Starting Iterative Pareto Pruning..."
set -euo pipefail

# ==========================================
# 路径设置 (请根据你的实际情况确认)
# ==========================================
MODEL_PATH="/root/autodl-tmp/model/tofu_Llama-3.2-1B-Instruct_full"
OUTPUT_DIR="output/llama3_tofu_pareto_iterative"

# 显存优化
export PYTORCH_ALLOC_CONF=expandable_segments:True

# ==========================================
# 运行命令
# ==========================================
# 参数解释：
# --num_batches -1: 全量扫描数据
# --global_pruning_ratio 0.05: 剪掉总神经元的 5% (约4500个)
# --retain_safety_threshold 0.5: 保护保留集表现好的神经元
# --batch_size 4: 根据显存大小调整

python ./src/main.py \
  --model_path "$MODEL_PATH" \
  --forget_name "forget01" \
  --retain_names "retain99" \
  --question_key "question" \
  --forget_answer_key "answer" \
  --retain_answer_key "" \
  --output_dir "$OUTPUT_DIR" \
  --batch_size 4 \
  --num_batches -1 \
  --max_length 512 \
  --global_pruning_ratio 0.05 \
  --retain_safety_threshold 0.5