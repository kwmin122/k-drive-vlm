"""라이브 데모 CV 서버: 원본 사진(1280×720) → 파인튜닝 YOLO11s(차량 신호등) → 가장 넓은 가로형 박스 크롭 → CNN 화살표 확률.
scripts/arrow_yolo.py와 같은 규칙(imgsz 1280, conf 0.15, w/h ≥ 1.8, CNN seed0 임계값)이다.
사용: ~/.cache/kdrive-cv/bin/python demo/cv_server.py → http://127.0.0.1:8766/detect?i=문항번호
"""
import base64, io, json, os, sys, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "scripts")
import arrow_rule as ar
from arrow_clf_net import Net
from ultralytics import YOLO

torch.set_num_threads(4)
ROWS = [json.loads(l) for l in open("data/train_ds_v2/test.jsonl")]
THR = json.load(open("outputs/arrow_clf.json"))["cnn"][0]["thr"]
net = Net(); net.load_state_dict(torch.load("outputs/arrow_cnn.pt")); net.eval()
yolo = YOLO("outputs/yolo_light_ep4.pt")


def detect(i):
    orig, gt, st = ar.light_of(ROWS[i]["images"][0]); im = Image.open(orig).convert("RGB"); W, H = im.size
    t = time.time(); r = yolo.predict(orig, imgsz=1280, conf=0.15, classes=[0], verbose=False, device="cpu")[0]
    allb = [[*b, c] for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    wide = [b for b in allb if (b[2] - b[0]) / max(1, b[3] - b[1]) >= 1.8]
    out = {"W": W, "H": H, "boxes": allb, "yolo_sec": round(time.time() - t, 2), "thr": THR, "state": st}
    if not wide: return out | {"chosen": None}
    b = max(wide, key=lambda b: b[2] - b[0]); crop = im.crop(tuple(int(v) for v in b[:4]))
    x = np.asarray(crop.resize((96, 32), Image.BICUBIC), dtype=np.float32) / 255
    with torch.no_grad(): p = float(torch.sigmoid(net(torch.tensor(x).permute(2, 0, 1)[None])))
    buf = io.BytesIO(); crop.resize((crop.width * 6, crop.height * 6), Image.NEAREST).save(buf, "PNG")
    return out | {"chosen": b, "prob": p, "arrow": p >= THR, "crop": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        body = json.dumps(detect(int(q["i"]))).encode() if u.path == "/detect" else b"{}"
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); self.wfile.write(body)


detect(1)  # 워밍업
print("http://127.0.0.1:8766/", flush=True)
ThreadingHTTPServer(("127.0.0.1", 8766), H).serve_forever()
