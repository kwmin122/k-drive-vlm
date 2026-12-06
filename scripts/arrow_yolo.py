"""라벨 bbox(oracle) 대신 YOLO 검출 박스로 화살표 판별: 사진 → YOLO(신호등) → 크롭 → CNN(화살표 유무).
- test 이미지 145장(원본 1280×720)에서 YOLO 'traffic light' 박스 중 가로로 긴 것(차량 신호등, w/h ≥ 1.8) 가운데 가장 넓은 박스를 고른다.
- 검출률: 고른 박스와 라벨 bbox의 IoU ≥ 0.3 비율. 검출이 없으면 판별 결과 없음 → 하이브리드는 VLM 답을 그대로 쓴다.
사용: ~/.cache/kdrive-cv/bin/python scripts/arrow_yolo.py 이름=가중치.pt [이름=가중치.pt ...]
  예: coco=~/.cache/kdrive-cv/weights/yolo11s.pt  (COCO class 9 = traffic light)
      ft=runs/detect/outputs/yolo_runs/kdrive_light/weights/best.pt       (AI Hub 차량 신호등으로 파인튜닝, class 0)
출력: outputs/arrow_yolo.json (pred["yolo_<이름>"][img] = True/False/None)
"""
import json, os, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import arrow_rule as ar
from arrow_clf_net import Net
from ultralytics import YOLO

torch.set_num_threads(4)
c = json.load(open("outputs/arrow_clf.json")); imgs, states = c["test_img"], c["test_state"]
net = Net(); net.load_state_dict(torch.load("outputs/arrow_cnn.pt")); net.eval(); THR = c["cnn"][0]["thr"]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 0


def cnn(path, box):
    x = np.asarray(Image.open(path).convert("RGB").crop(tuple(int(v) for v in box)).resize((96, 32), Image.BICUBIC), dtype=np.float32) / 255
    with torch.no_grad(): return float(torch.sigmoid(net(torch.tensor(x).permute(2, 0, 1)[None])))


out = json.load(open("outputs/arrow_yolo.json")) if os.path.exists("outputs/arrow_yolo.json") else {"pred": {}, "summary": {}}
for arg in sys.argv[1:]:
    name, w = arg.split("=", 1); model = YOLO(os.path.expanduser(w))
    cls = 9 if "coco" in name else 0
    pred, hit, found, rows = {}, 0, 0, []
    for img in imgs:
        orig, gt, st = ar.light_of(img)
        r = model.predict(orig, imgsz=1280, conf=0.15, classes=[cls], verbose=False, device="cpu")[0]
        bx = [b for b in r.boxes.xyxy.tolist() if (b[2] - b[0]) / max(1, b[3] - b[1]) >= 1.8]
        if not bx: pred[img] = None; rows.append((st, None, 0)); continue
        found += 1; b = max(bx, key=lambda b: b[2] - b[0]); u = iou(b, gt); hit += u >= 0.3
        pred[img] = cnn(orig, b) >= THR; rows.append((st, pred[img], u))
    arrow = np.array(["left" in s for s, _, _ in rows]); p = np.array([bool(q) for _, q, _ in rows])
    tp, fp = int((p & arrow).sum()), int((p & ~arrow).sum())
    s = dict(found=found, iou_hit=int(hit), n=len(imgs), tp=tp, fp=fp, pos=int(arrow.sum()))
    print(f"[{name}] 차량 신호등 검출 {found}/{len(imgs)}, 라벨 박스와 일치(IoU≥0.3) {hit}/{len(imgs)} | "
          f"화살표 재현율 {tp}/{s['pos']} ({tp/s['pos']:.0%}), 정밀도 {tp}/{tp+fp} ({tp/max(1,tp+fp):.0%})")
    out["pred"][f"yolo_{name}"] = pred; out["summary"][name] = s
json.dump(out, open("outputs/arrow_yolo.json", "w"), ensure_ascii=False, indent=1)
