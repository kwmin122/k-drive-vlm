"""AI Hub 차량 신호등 검출용 YOLO 데이터셋(클래스 1개: car traffic light). 이미지는 심볼릭 링크(디스크 거의 안 씀).
v2 test 그룹(주행 블록)의 이미지는 제외하고, v2 valid 그룹은 val로 쓴다. 폭 8px 미만 박스는 뺀다.
사용: python scripts/make_yolo_ds.py → data/yolo_light/{images,labels}/{train,val}, data/yolo_light/data.yaml
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import build_qa as b

OUT = os.path.abspath("data/yolo_light")
grp_split = {}
for sp in ("train", "valid", "test"):
    for l in open(f"data/train_ds_v2/{sp}.jsonl"):
        m = json.loads(l)["meta"]
        if m["source"] == "aihub": grp_split[m["group"]] = sp
cnt = {"train": [0, 0], "val": [0, 0]}
for k, (ld, idir, _) in enumerate(b.AIHUB_SRC):
    for f in sorted(os.listdir(ld)):
        grp = f[:7]
        if grp_split.get(grp) == "test": continue
        sp = "val" if grp_split.get(grp) == "valid" else "train"
        j = json.load(open(os.path.join(ld, f)))
        img = os.path.abspath(os.path.join(idir, j["image"]["filename"]))
        if not os.path.exists(img): continue
        W, H = j["image"].get("imsize", [1280, 720])
        lines = []
        for a in j["annotation"]:
            if a["class"] != "traffic_light" or a.get("type") != "car": continue
            x0, y0, x1, y1 = a["box"]
            if x1 - x0 < 8: continue
            lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        name = f"p{k}_{os.path.basename(img)[:-4]}"
        for d in ("images", "labels"): os.makedirs(f"{OUT}/{d}/{sp}", exist_ok=True)
        dst = f"{OUT}/images/{sp}/{name}.jpg"
        if not os.path.lexists(dst): os.symlink(img, dst)
        open(f"{OUT}/labels/{sp}/{name}.txt", "w").write("\n".join(lines))
        cnt[sp][0] += 1; cnt[sp][1] += len(lines)
open(f"{OUT}/data.yaml", "w").write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: car_traffic_light\n")
print({k: f"이미지 {v[0]}, 박스 {v[1]}" for k, v in cnt.items()})
