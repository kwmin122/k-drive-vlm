"""신호등 크롭 데이터셋(화살표 분류기·YOLO 실험용).
- 학습용: AI Hub에서 추출한 모든 이미지의 차량 신호등 중 상태가 명확한 것. 단 v2 test 그룹(주행 블록)의 이미지는 전부 제외.
  valid 그룹은 검증용으로 따로 표시한다. 라벨 색은 build_qa.color_ok로 검증한다.
- 평가용: scripts/arrow_rule.py와 같은 test 이미지 145장의 가장 큰 차량 신호등(outputs/arrow_rule.json 순서).
출력: outputs/light_crops.npz (x: N×32×96×3 uint8, arrow, state, split ∈ {train, valid, test}, img)
사용: python scripts/light_crops.py
"""
import json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import build_qa as b
import arrow_rule as ar

H, W = 32, 96
grp_split = {}
for sp in ("train", "valid", "test"):
    for l in open(f"data/train_ds_v2/{sp}.jsonl"):
        m = json.loads(l)["meta"]
        if m["source"] == "aihub": grp_split[m["group"]] = sp
test_groups = {g for g, s in grp_split.items() if s == "test"}


def crop(path, box):
    return np.asarray(Image.open(path).convert("RGB").crop(tuple(box)).resize((W, H), Image.BICUBIC), dtype=np.uint8)


X, arrow, state, split, imgs = [], [], [], [], []
for ld, idir, _ in b.AIHUB_SRC:
    for f in sorted(os.listdir(ld)):
        grp = f[:7]
        if grp in test_groups: continue
        j = json.load(open(os.path.join(ld, f)))
        img = os.path.join(idir, j["image"]["filename"])
        if not os.path.exists(img): continue
        for a in j["annotation"]:
            if a["class"] != "traffic_light" or a.get("type") != "car": continue
            x0, y0, x1, y1 = a["box"]
            if x1 - x0 < 20: continue
            st = b.light_state(a["attribute"][0])
            if not st or not b.color_ok(img, a["box"], st): continue
            X.append(crop(img, a["box"])); arrow.append("left" in st); state.append(st)
            split.append("valid" if grp_split.get(grp) == "valid" else "train"); imgs.append(img)

for x in json.load(open("outputs/arrow_rule.json"))["test"]:
    orig, box, st = ar.light_of(x["img"])
    X.append(crop(orig, box)); arrow.append("left" in st); state.append(st); split.append("test"); imgs.append(x["img"])

np.savez_compressed("outputs/light_crops.npz", x=np.stack(X), arrow=np.array(arrow), state=np.array(state),
                    split=np.array(split), img=np.array(imgs))
sp = np.array(split); ar_ = np.array(arrow)
for s in ("train", "valid", "test"): print(s, (sp == s).sum(), "화살표", ar_[sp == s].sum())
