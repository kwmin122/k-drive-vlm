"""라이브 데모 서버(MLX): 같은 test 문항을 base / LoRA v1·v2·v3로 실제 추론해 토큰을 SSE로 흘려보낸다.
모델은 한 번에 하나만 메모리에 둔다(바꿀 때 다시 로드, 약 1초).
사용: .venv/bin/python scripts/mlx_limited.py --mem-gb 8 --cache-gb 1 demo/server.py  → http://127.0.0.1:8765/
화살표 판별(YOLO→CNN)은 demo/cv_server.py(:8766, 별도 venv)가 맡는다.
"""
import json, os, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import mlx.core as mx
from mlx.utils import tree_map
from mlx_vlm import load, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
sys.path.insert(0, "scripts")
from eval_qa import score

MODEL = "models/qwen25vl3b-4bit-bf16"
ADAPTERS = {"base": None, "v1": "outputs/adapters/kdrive_r16", "v2": "outputs/adapters/kdrive_v2_r16", "v3": "outputs/adapters/kdrive_v3_vis8"}
ROWS = [json.loads(l) for l in open("data/train_ds_v2/test.jsonl")]
HERE = os.path.dirname(os.path.abspath(__file__))
lock = threading.Lock(); cur = {"name": None, "model": None, "proc": None}


def get_model(name):
    if cur["name"] == name: return 0.0
    t = time.time(); cur["model"] = cur["proc"] = None; mx.clear_cache()
    model, proc = load(MODEL, adapter_path=ADAPTERS[name]) if ADAPTERS[name] else load(MODEL)
    model.update(tree_map(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float16 else x, model.parameters()))
    cur.update(name=name, model=model, proc=proc)
    return time.time() - t


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            return self.send(200, open(f"{HERE}/index.html", "rb").read(), "text/html; charset=utf-8")
        if u.path.startswith("/fonts/") and u.path.endswith(".woff"):  # 발표자료와 같은 글꼴
            f = os.path.join(HERE, "..", "docs/presentation/fonts", os.path.basename(u.path))
            return self.send(200, open(f, "rb").read(), "font/woff") if os.path.exists(f) else self.send(404, b"", "text/plain")
        if u.path == "/img":
            return self.send(200, open(ROWS[int(q["i"])]["images"][0], "rb").read(), "image/jpeg")
        if u.path == "/q":
            r = ROWS[int(q["i"])]
            return self.send(200, json.dumps({"q": r["messages"][1]["content"], "gt": r["messages"][2]["content"], **r["meta"]}, ensure_ascii=False).encode(), "application/json")
        if u.path == "/score":  # 하이브리드 답도 eval_qa.score로 같은 기준 채점
            return self.send(200, json.dumps({"ok": bool(score(ROWS[int(q["i"])]["meta"], q["text"]))}).encode(), "application/json")
        if u.path == "/gen":
            return self.gen(int(q["i"]), q["m"])
        self.send(404, b"", "text/plain")

    def gen(self, i, name):
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache"); self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers()
        ev = lambda d: (self.wfile.write(f"data: {json.dumps(d, ensure_ascii=False)}\n\n".encode()), self.wfile.flush())
        r = ROWS[i]
        with lock:
            ev({"t": "load", "m": name}); ls = get_model(name); ev({"t": "loaded", "sec": round(ls, 2)})
            prompt = apply_chat_template(cur["proc"], cur["model"].config, r["messages"][:-1], num_images=1)
            t0 = time.time(); text = ""; n = 0
            for ch in stream_generate(cur["model"], cur["proc"], prompt, r["images"], max_tokens=96, temperature=0.0):
                text += ch.text; n += 1; ev({"t": "tok", "text": ch.text})
            ev({"t": "done", "text": text.strip(), "ok": bool(score(r["meta"], text)), "sec": round(time.time() - t0, 2), "ntok": n})


print("http://127.0.0.1:8765/", flush=True)
ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
