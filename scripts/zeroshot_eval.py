"""Zero-shot(또는 LoRA 적용) Qwen2.5-VL로 probe 문항 답변 → 키워드 기반 자동 채점 + 결과 저장.
사용: python scripts/zeroshot_eval.py <probe.json> <image_dir> <out.json> [--adapter path]"""
import argparse, json, time
from pathlib import Path
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument("probe"); ap.add_argument("img_dir"); ap.add_argument("out")
ap.add_argument("--model", default="mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
ap.add_argument("--adapter", default=None)
ap.add_argument("--fp16", action="store_true", help="bf16 캐스팅 끄기(비교용)")
ap.add_argument("--max-side", type=int, default=640, help="고해상도 입력 시 출력이 '!!!'(NaN)로 붕괴 → 긴 변 기준 리사이즈")
a = ap.parse_args()

model, processor = load(a.model, adapter_path=a.adapter) if a.adapter else load(a.model)
if not a.fp16:
    # float16 가중치/활성값 overflow로 NaN('!!!') 발생 → 지수 범위가 넓은 bfloat16으로 캐스팅
    import mlx.core as mx
    from mlx.utils import tree_map
    model.update(tree_map(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float16 else x, model.parameters()))
SYS = "당신은 한국 도로 환경을 이해하는 운전 보조 AI입니다. 한국어로 간결하게 답하세요."
rows, hit = [], 0
for it in json.load(open(a.probe)):
    prompt = apply_chat_template(processor, model.config, f"{SYS}\n{it['q']}", num_images=1)
    t = time.time()
    img = Image.open(Path(a.img_dir) / it["file"]).convert("RGB"); img.thumbnail((a.max_side, a.max_side))
    tmp = Path(tempfile.gettempdir()) / "kdrive_eval.jpg"; img.save(tmp, quality=95)
    out = generate(model, processor, prompt, [str(tmp)], max_tokens=150, temperature=0.0, verbose=False)
    text = out.text if hasattr(out, "text") else out
    ok = any(k in text for k in it["keys"]); hit += ok
    rows.append({**it, "pred": text.strip(), "auto_correct": ok, "sec": round(time.time() - t, 2)})
    print(("O" if ok else "X"), it["q"], "→", text.strip().replace("\n", " ")[:120])
json.dump(rows, open(a.out, "w"), ensure_ascii=False, indent=1)
print(f"[max_side={a.max_side}] auto-acc {hit}/{len(rows)} = {hit/len(rows):.0%}")
