#!/bin/zsh
# v3: v2 데이터 + 화살표 문항 오버샘플링(data/train_ds_v3) + vision 마지막 8블록·merger LoRA (#23)
# --grad-checkpoint는 vision blocks에도 mx.checkpoint를 씌워 메모리 폭증 → 제외. 메모리 감시(watchdog) 병행.
set -e
cd "$(dirname "$0")/.."
L=(.venv/bin/python scripts/mlx_limited.py --mem-gb 12 --cache-gb 2)
M=models/qwen25vl3b-4bit-bf16
check_disk() { [ $(df -g / | tail -1 | awk '{print $4}') -ge 5 ] || { echo "디스크 5GB 미만, 중단"; exit 1; }; }
step() { echo "[$(date +%H:%M)] $1"; }
guard() { "$@" & local p=$!; scripts/mem_watchdog.sh $p 20 & wait $p; }
step train_v3; check_disk; guard $L -m mlx_vlm.train --model $M --data data/train_ds_v3 --train-type lora --lora-rank 16 --lora-alpha 32 \
  --target-modules $(cat outputs/v3_targets_last8.txt) \
  --batch-size 1 --epochs 1 --learning-rate 1e-4 --max-seq-length 1024 --train-on-completions \
  --output-path outputs/adapters/kdrive_v3_vis8 --steps-per-report 50 --steps-per-eval 500 --val-batches 40 \
  --steps-per-save 1000 --max-minutes 300 --progress-file logs/train_v3_vis8.jsonl > logs/train_v3_vis8.log 2>&1
step v2test_lora_v3; check_disk; guard $L scripts/eval_qa.py data/train_ds_v2/test.jsonl outputs/eval_v2test_lora_v3.json --model $M --adapter outputs/adapters/kdrive_v3_vis8 > logs/eval_v2test_lora_v3.log 2>&1
step PIPELINE_DONE
