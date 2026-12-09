#!/bin/bash
# 실제 offloading 실측 전체: C=32 (정책 7개 × 3회), 이어서 C=64 (전부 GPU, 비교 기준, LRU 3회).
# 끝난 실행은 runs.csv에 있어 다시 실행하면 이어서 한다. systemd 서비스로 실행 (세션이 끊겨도 계속):
#   systemd-run --user --unit=offload -p MemoryMax=24G -p MemorySwapMax=0 -p Restart=on-failure \
#     --working-directory=$PWD scripts/run/run_offload.sh
set -e
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}   # systemd 안에서는 PATH에 uv가 없을 수 있음
mkdir -p results/offload
$UV run python -m scripts.eval.offload_bench --C 32 --tokens 6000 --reps 3 >> results/offload/C32.log 2>&1
$UV run python -m scripts.eval.offload_bench --C 64 --tokens 6000 --reps 3 --policies lru >> results/offload/C64.log 2>&1
echo finished >> results/offload/C32.log
