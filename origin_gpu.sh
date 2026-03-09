#!/bin/bash

# ================= 配置区域 =================
# Hugging face tokens key
export HF_TOKEN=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
export HF_ENDPOINT=https://hf-mirror.com
export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
# 模型路径
MODEL_PATH="/afs-c-mtc/gongruihao/deepseek_910b/DeepSeek-V2-Lite/bsline"
# 输出目录
OUTPUT_DIR="./results_final"
MODEL_NAME="dpsk_bsline"
# 显卡数量
NUM_GPUS=8
# 混合精度
PRECISION="bf16"
# 存放结果的目录
RESULT="./scores"
FILE="$RESULT/$MODEL_NAME"
# 创建文件夹
mkdir -p "$OUTPUT_DIR"
mkdir -p "$FILE"

echo "========================================================"
echo "开始评估 Llama3 Fine-tune 模型"
echo "模型路径: $MODEL_PATH"
echo "结果输出: $FILE"
echo "========================================================"

# -----------------------------------------------------------------------
# 第一部分：数学与代码 (minerva_math)
# 注意：
# 1. math_datasets 对应 minerva_math
# -----------------------------------------------------------------------
echo "[1/3] Running minerva_math & Code Tasks..."

echo "Starting minerva_math..."
python -m accelerate.commands.launch \
    --multi_gpu \
    --num_processes $NUM_GPUS \
    --mixed_precision $PRECISION \
    -m lm_eval \
    --model hf \
    --model_args pretrained=$MODEL_PATH,trust_remote_code=True \
    --tasks math \
    --num_fewshot 4 \
    --batch_size 1 \
    --output_path $OUTPUT_DIR \
    --log_samples \
    | tee "$FILE/minerva_math.log"
