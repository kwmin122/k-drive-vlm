#!/bin/bash
# AI Hub 차량 신호등으로 yolo11s 파인튜닝 (MPS). 여유 메모리 20% 미만이면 watchdog이 종료.
cd "$(dirname "$0")/.."
PY=~/.cache/kdrive-cv/bin/python
[ "$(df -g . | tail -1 | awk '{print $4}')" -lt 5 ] && { echo "디스크 5GB 미만 → 중단"; exit 1; }
PYTORCH_ENABLE_MPS_FALLBACK=1 nice -n 5 $PY -c "
from ultralytics import YOLO
import os
m = YOLO(os.path.expanduser('~/.cache/kdrive-cv/weights/yolo11s.pt'))
m.train(data='data/yolo_light/data.yaml', imgsz=960, epochs=8, batch=4, device='mps', workers=2,
        project='outputs/yolo_runs', name='kdrive_light', exist_ok=True, plots=False, seed=0, patience=5, cache=False)
" > logs/yolo_train.log 2>&1 &
P=$!; echo $P > logs/yolo_train.pid
scripts/mem_watchdog.sh $P 20 >> logs/yolo_train.log &
caffeinate -i -w $P &
wait $P; echo "YOLO_DONE exit=$?" >> logs/yolo_train.log
