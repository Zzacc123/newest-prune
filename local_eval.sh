#!/bin/bash

# 1. 遇到错误立即停止
set -e

# ================= 🔧 配置区域 🔧 =================
TASK_NAME="1B_RETAIN99_iretative"
MODEL_PATH="/root/autodl-tmp/paretoUnlearning/Pareri-prune/pprune/prune/pareto_unlearning/output/llama3_tofu_pareto_iterative"
TARGET_ROOT="/root/autodl-tmp/my_eval_results"
RETAIN_LOGS="/root/autodl-tmp/my_eval_results/1B_RETAIN99_baseline/TOFU_EVAL.json"
# =================================================

# 2. 初始化 Conda
eval "$(conda shell.bash hook)"
conda activate unlearning

echo "------------------------------------------------------"
echo ">>> 🚀 任务启动: ${TASK_NAME}"
echo "------------------------------------------------------"

# 3. 切换目录 & 设置环境变量
cd /root/autodl-tmp/open-unlearning/src
export HF_ENDPOINT="https://hf-mirror.com"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 4. 确保结果目录存在
mkdir -p "${TARGET_ROOT}"

# 5. 🔥【高级写法】定义参数数组 🔥
CMD_ARGS=(
    eval.py
    --config-name=eval.yaml
    experiment=eval/tofu/default
    model=Llama-3.2-1B-Instruct
    task_name="${TASK_NAME}"

    # 想用 retain_logs_path 时，直接把下面这行前面的 # 去掉即可
    retain_logs_path="${RETAIN_LOGS}" 
    
    # 只要保证每行参数用空格或换行隔开即可
    model.model_args.pretrained_model_name_or_path="${MODEL_PATH}"
    model.tokenizer_args.pretrained_model_name_or_path="${MODEL_PATH}"
    model.model_args.attn_implementation=sdpa
)

# 6. 运行评估
echo ">>> 正在运行 Python 评估脚本..."
# "${CMD_ARGS[@]}" 会自动把上面的数组展开成一条完整的命令
python "${CMD_ARGS[@]}"

# 7. 移动结果
echo ">>> 正在处理结果文件..."
SOURCE_DIR="saves/eval/${TASK_NAME}"
TARGET_DIR="${TARGET_ROOT}/"

if [ -d "$SOURCE_DIR" ]; then
    if [ -d "${TARGET_ROOT}/${TASK_NAME}" ]; then
        echo "⚠️  目标位置已存在 ${TASK_NAME}，正在覆盖..."
        rm -rf "${TARGET_ROOT}/${TASK_NAME}"
    fi
    mv "$SOURCE_DIR" "$TARGET_DIR"
    echo "✅ 成功！结果已保存至: ${TARGET_ROOT}/${TASK_NAME}"
else
    echo "❌ 错误：未找到生成的目录 $SOURCE_DIR"
    exit 1
fi