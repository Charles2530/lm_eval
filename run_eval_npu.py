# run_eval_npu.py
import torch
import torch_npu  # 核心：强行让 PyTorch 提前认识 NPU
import runpy

if __name__ == "__main__":
    # 模拟直接运行 python -m lm_eval
    runpy.run_module("lm_eval", run_name="__main__")
