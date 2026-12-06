#!/bin/zsh
# 대조 실험 학습이 VM 스왑으로 3,293 iter에서 정체(#24) → 두 모델 모두 3,000 iter 체크포인트로 동일 조건 평가
set -e
cd "$(dirname "$0")/.."
L=(.venv/bin/python scripts/mlx_limited.py --mem-gb 10 --cache-gb 1)
M=models/qwen25vl3b-4bit-bf16
step() { echo "[$(date +%H:%M)] $1"; }
guard() { "$@" & local p=$!; scripts/mem_watchdog.sh $p 20 & wait $p; }
for n in v3_lang v3_vis8; do
  step eval_$n; guard $L scripts/eval_qa.py data/train_ds_v2/test.jsonl outputs/eval_v2test_lora_${n}_it3000.json --model $M --adapter outputs/adapters/kdrive_${n}_it3000 > logs/eval_v2test_lora_${n}_it3000.log 2>&1
done
step PIPELINE_DONE
