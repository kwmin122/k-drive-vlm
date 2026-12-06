"""해상도 가설 검증: 신호등 영역을 라벨 bbox로 잘라 확대하면 화살표를 인식하는가?
test의 light_state 문항에 대해 (전체 이미지 896px) vs (신호등 crop 확대) 정확도를 비교한다.
사용: python scripts/mlx_limited.py scripts/crop_probe.py --adapter outputs/adapters/kdrive_v2_r16
"""
import argparse, hashlib, json, os, sys
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import build_qa as b
from eval_qa import score

ap = argparse.ArgumentParser(); ap.add_argument("--adapter"); ap.add_argument("--out", default="outputs/crop_probe/result.json")
a = ap.parse_args()
# 리사이즈 이미지 → 원본 경로, 원본 → 라벨
src = {}
for sp in ("train", "test"):
    for l in open("data/processed/kdrive_{}.jsonl".format(sp)):
        o = json.loads(l)["images"][0]; src[hashlib.md5(o.encode()).hexdigest()[:16]] = o
lbl = {}
for ld, idir, _ in b.AIHUB_SRC:
    for f in os.listdir(ld): lbl[os.path.join(idir, f[:-5] + ".jpg")] = os.path.join(ld, f)
rows = [json.loads(l) for l in open("data/train_ds_v2/test.jsonl")]
rows = [r for r in rows if r["meta"]["qtype"] == "light_state"]

import mlx.core as mx
from mlx.utils import tree_map
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
model, proc = load("models/qwen25vl3b-4bit-bf16", adapter_path=a.adapter)
model.update(tree_map(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float16 else x, model.parameters()))
res = []
for r in rows:
    orig = src[os.path.basename(r["images"][0])[:-4]]
    anns = json.load(open(lbl[orig]))["annotation"]
    cars = [x for x in anns if x["class"] == "traffic_light" and x.get("type") == "car"]
    x0, y0, x1, y1 = max(cars, key=lambda x: x["box"][2] - x["box"][0])["box"]
    w, h = x1 - x0, y1 - y0; m = max(w, h) * 0.6
    im = Image.open(orig).convert("RGB").crop((max(0, x0 - m), max(0, y0 - m), min(1280, x1 + m), min(720, y1 + m)))
    im = im.resize((448, int(448 * im.height / im.width)))
    cp = "outputs/crop_probe/" + os.path.basename(r["images"][0]); im.save(cp)
    msgs = r["messages"][:-1]
    prompt = apply_chat_template(proc, model.config, msgs, num_images=1)
    out = {}
    for tag, img in (("full", r["images"][0]), ("crop", cp)):
        t = generate(model, proc, prompt, [img], max_tokens=48, temperature=0.0, verbose=False)
        t = (t.text if hasattr(t, "text") else t).strip(); out[tag] = (t, score(r["meta"], t))
    res.append({"key": r["meta"]["key"], "w_px": w, **{k: v for k, v in out.items()}})
    print(r["meta"]["key"], int(w), "| full", out["full"][1], out["full"][0][:20], "| crop", out["crop"][1], out["crop"][0][:20], flush=True)
from collections import defaultdict
by = defaultdict(lambda: [0, 0, 0])
for x in res: k = x["key"]; by[k][0] += x["full"][1]; by[k][1] += x["crop"][1]; by[k][2] += 1
for k, (f, c, n) in by.items(): print(f"{k}: full {f}/{n}  crop {c}/{n}")
print("ALL full", sum(v[0] for v in by.values()), "crop", sum(v[1] for v in by.values()), "/", len(res))
json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
