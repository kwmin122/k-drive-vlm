"""v3: language_model 기본 LoRA 대상 + vision_tower 블록(attn.qkv/proj, mlp)에 LoRA를 거는 전체 경로 목록 출력.
--train-vision은 bf16 vision 668M 파라미터를 통째로 학습해 메모리 초과·특징 붕괴 위험 → vision에도 LoRA만 건다(#23).
사용: python scripts/vision_lora_targets.py > outputs/v3_targets.txt
"""
import mlx.nn as nn
from mlx_vlm import load
from mlx_vlm.trainer.peft.utils import _resolve_lora_targets

model, _ = load("models/qwen25vl3b-4bit-bf16")
lang = _resolve_lora_targets(model, None)
vis = [n for n, m in model.named_modules()
       if n.startswith("vision_tower.blocks.") and isinstance(m, nn.Linear)
       and n.split(".", 3)[3] in ("attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
print("\n".join(lang + vis))
import sys; print(len(lang), "lang +", len(vis), "vision", file=sys.stderr)
