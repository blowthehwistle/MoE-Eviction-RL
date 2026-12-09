#!/bin/bash
# 명령 목록 파일(한 줄 = "이름|스크립트|추가 인자")을 N개씩 병렬로 실행한다. 실행마다 메모리 8GB 상한.
#   bash scripts/run/run_batch.sh configs/batch/batch_main.txt 6
# 이미 results/runs/<이름>/test.yaml이 있으면 건너뛴다 (끊겼다가 다시 돌릴 때).
list=$1; par=${2:-6}
grep -v '^#' "$list" | grep -v '^$' | while IFS='|' read -r name script extra; do
  echo "$name|$script|$extra"
done | xargs -P "$par" -I{} bash -c '
  IFS="|" read -r name script extra <<< "{}"
  if [ -f results/runs/$name/test.yaml ]; then echo "skip $name"; exit 0; fi
  sleep $((RANDOM % 60))                     # 시작 시점을 흩는다 (동시에 데이터를 불러오면 메모리가 몰려 OOM, 2026-12-01)
  echo "start $name"
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    uv run python -m scripts.train.$script --name $name $extra > results/runs/$name.log 2>&1
  echo "done $name ($(grep -o "test_best.: [0-9.]*" results/runs/$name.log))"
'
