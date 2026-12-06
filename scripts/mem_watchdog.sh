#!/bin/bash
# 학습 PID를 감시하다가 시스템 여유 메모리가 임계값(%) 미만이면 즉시 종료 (#23: MLX 상한은 soft라 GPU 메모리가 넘칠 수 있음)
# 사용: scripts/mem_watchdog.sh PID [최소여유%=15]
P=$1; MIN=${2:-15}
while kill -0 "$P" 2>/dev/null; do
  f=$(memory_pressure | tail -1 | grep -o '[0-9]*' | tail -1)
  if [ -n "$f" ] && [ "$f" -lt "$MIN" ]; then
    echo "$(date '+%F %T') watchdog: free ${f}% < ${MIN}% → kill $P"; kill -9 "$P"; exit 1
  fi
  sleep 2
done
