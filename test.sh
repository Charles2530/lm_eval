#!/bin/bash

export http_proxy=http://devsft:d0663c03baee@10.119.176.202:3128
export https_proxy=http://devsft:d0663c03baee@10.119.176.202:3128
wandb login d3b5107634e84e5de18f138bef28e4e91bcb00c6

# export ASCEND_RT_VISIBLE_DEVICES="8,9,10,11,12,13,14,15"
# export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export ASCEND_RT_VISIBLE_DEVICES="0"
MODEL_PATH="/afs-c-mtc/gongruihao/Meta-Llama-3.1-8B/bsline"
OUTPUT_DIR="./results_final"
MODEL_NAME="llama_bsline"
NUM_NPUS=1
PRECISION="bf16"

RESULT="./scores"
FILE="$RESULT/$MODEL_NAME"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$FILE"

cat <<EOT > accelerate_npu_config.yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_NPU
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
mixed_precision: $PRECISION
num_machines: 1
num_processes: $NUM_NPUS
rdzv_backend: static
same_network: true
use_cpu: false
EOT

# --tasks "mmlu,cmmlu,hellaswag,piqa,arc_easy,ceval-valid,triviaqa,bbh" \

python -m accelerate.commands.launch \
    --config_file accelerate_npu_config.yaml \
    run_eval_npu.py \
    --model hf \
    --model_args pretrained=$MODEL_PATH \
    --num_fewshot 2 \
    --batch_size 1 \
    --tasks "mmlu_redux_generative" \
    --output_path $OUTPUT_DIR \
    --log_samples \
    --wandb_args project=lm-eval-harness-integration \
    --device "npu:0"
