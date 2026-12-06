#!/bin/zsh
# 대조 실험: v3 데이터(화살표 오버샘플링) + language LoRA만(v2와 같은 설정). v3(비전 LoRA)와 비교해 비전 LoRA의 효과를 분리
set -e
cd "$(dirname "$0")/.."
L=(.venv/bin/python scripts/mlx_limited.py --mem-gb 12 --cache-gb 2)
M=models/qwen25vl3b-4bit-bf16
check_disk() { [ $(df -g / | tail -1 | awk '{print $4}') -ge 5 ] || { echo "디스크 5GB 미만, 중단"; exit 1; }; }
step() { echo "[$(date +%H:%M)] $1"; }
guard() { "$@" & local p=$!; scripts/mem_watchdog.sh $p 20 & wait $p; }
step train_v3_lang; check_disk; guard $L -m mlx_vlm.train --model $M --data data/train_ds_v3 --train-type lora --lora-rank 16 --lora-alpha 32 \
  --batch-size 1 --epochs 1 --learning-rate 1e-4 --grad-checkpoint --max-seq-length 1024 --train-on-completions \
  --output-path outputs/adapters/kdrive_v3_lang --steps-per-report 50 --steps-per-eval 500 --val-batches 40 \
  --steps-per-save 1000 --max-minutes 300 --progress-file logs/train_v3_lang.jsonl > logs/train_v3_lang.log 2>&1
step v2test_lora_v3_lang; check_disk; guard $L scripts/eval_qa.py data/train_ds_v2/test.jsonl outputs/eval_v2test_lora_v3_lang.json --model $M --adapter outputs/adapters/kdrive_v3_lang > logs/eval_v2test_lora_v3_lang.log 2>&1
step PIPELINE_DONE
