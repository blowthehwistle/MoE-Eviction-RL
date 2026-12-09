"""공통 도구: GPU 점유 확인, 모델 로딩."""
import subprocess
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MID = "allenai/OLMoE-1B-7B-0924"


def check_gpu_free():
    """다른 GPU 작업이 돌고 있으면 중단한다 (16GB에 7B 두 개가 올라가면 OOM으로 머신이 멈춘 적이 있음)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    if out:
        sys.exit(f"다른 GPU 작업이 실행 중:\n{out}")


def load_olmoe(experts_impl="eager"):
    """OLMoE-1B-7B를 bf16으로 GPU에 올린다. 추론 전용이라 eval 모드."""
    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa",
                                                 experts_implementation=experts_impl).eval()
    return model, tok
