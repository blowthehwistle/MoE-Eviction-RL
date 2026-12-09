import os

# 메모리 단편화로 OOM이 나지 않게 (16GB에 7B bf16을 올리면 여유가 약 2GB뿐). torch가 CUDA를 쓰기 전에 설정해야 해서 여기에 둔다.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
