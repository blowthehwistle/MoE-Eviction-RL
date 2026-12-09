#!/bin/bash
# 평가 작업 목록(한 줄 = eval_generalization.py 인자)을 N개씩 병렬로. 로그는 results/gen/logs/<tag>_L<layer>.log
#   systemd-run --user --unit=<이름> -p WorkingDirectory=$PWD bash scripts/run/run_eval_jobs.sh configs/jobs/jobs_cross_ablation.txt 2
cd "$(dirname "$0")/../.."
grep -v '^#' "$1" | grep -v '^$' | xargs -P "${2:-2}" -I{} bash -c '
  args="{}"; tag=$(echo "$args" | sed -n "s/.*--tag \([^ ]*\).*/\1/p"); L=$(echo "$args" | sed -n "s/.*--layer \([0-9]*\).*/\1/p")
  systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    "${UV:-$HOME/.local/bin/uv}" run python -m scripts.eval.eval_generalization $args > results/gen/logs/${tag}_L${L}.log 2>&1
  echo "done $tag L$L"'
echo "all done $(date)"
