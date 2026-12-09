#!/bin/bash
# 일반화 평가 전체: layer 1..15 각각을 별도 프로세스로 (N개 병렬, 메모리 4GB 상한). 결과 results/gen/L*.csv
#   bash scripts/run/run_generalization.sh 8
par=${1:-8}
seq 1 15 | xargs -P "$par" -I{} bash -c '
  if grep -q "^done" results/gen/logs/gen_L{}.log 2>/dev/null; then echo "skip L{}"; exit 0; fi
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 \
    uv run python -m scripts.eval.eval_generalization --layer {} > results/gen/logs/gen_L{}.log 2>&1
  echo "done L{}"'
