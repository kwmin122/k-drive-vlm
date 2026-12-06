#!/bin/zsh
# 순차 실행(무거운 작업은 한 번에 하나만): v1 평가 → v2 zero-shot → v1@v2test → v2 학습 → v2 평가
set -e
cd "$(dirname "$0")/.."
L=(.venv/bin/python scripts/mlx_limited.py --mem-gb 12 --cache-gb 2)
M=models/qwen25vl3b-4bit-bf16
check_disk() { [ $(df -g / | tail -1 | awk '{print $4}') -ge 5 ] || { echo "디스크 5GB 미만, 중단"; exit 1; }; }
step() { echo "[$(date +%H:%M)] $1"; }
step v1test_lora; check_disk; $L scripts/eval_qa.py data/train_ds/test.jsonl outputs/eval_v1test_lora_r16.json --model $M --adapter outputs/adapters/kdrive_r16 > logs/eval_v1test_lora_r16.log 2>&1
step v2test_zeroshot; check_disk; $L scripts/eval_qa.py data/train_ds_v2/test.jsonl outputs/eval_v2test_zeroshot.json --model $M > logs/eval_v2test_zeroshot.log 2>&1
step v2test_lora_r16; check_disk; $L scripts/eval_qa.py data/train_ds_v2/test.jsonl outputs/eval_v2test_lora_r16.json --model $M --adapter outputs/adapters/kdrive_r16 > logs/eval_v2test_lora_r16.log 2>&1
step train_v2; check_disk; $L -m mlx_vlm.train --model $M --data data/train_ds_v2 --train-type lora --lora-rank 16 --lora-alpha 32 \
  --batch-size 1 --epochs 1 --learning-rate 1e-4 --grad-checkpoint --max-seq-length 1024 --train-on-completions \
  --output-path outputs/adapters/kdrive_v2_r16 --steps-per-report 50 --steps-per-eval 500 --val-batches 40 \
  --steps-per-save 1000 --max-minutes 240 --progress-file logs/train_v2_r16.jsonl > logs/train_v2_r16.log 2>&1
step v2test_lora_v2; check_disk; $L scripts/eval_qa.py data/train_ds_v2/test.jsonl outputs/eval_v2test_lora_v2.json --model $M --adapter outputs/adapters/kdrive_v2_r16 > logs/eval_v2test_lora_v2.log 2>&1
step PIPELINE_DONE
