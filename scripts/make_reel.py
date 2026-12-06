"""판단 릴(발표 14번) 데이터 생성. 연속 주행 영상이 아니라 test 프레임을 영상처럼 넘기는 것이다.
- 후보: test 분할 AI Hub 이미지 중 light_state 문항과 go_straight/turn_left 문항이 함께 있는 것 (72장)
- 선정: (group, 경로) 정렬 후 등간격 16장. 결과를 보고 고르지 않는다. 짝수 번째는 직진, 홀수 번째는 좌회전 문항 우선
- 자막: outputs/eval_v2test_{zeroshot,lora_v3}.json에 저장된 실제 생성(temperature 0)
사용: python3 scripts/make_reel.py → outputs/reel/{reel.json, img/, reel.html 데이터 갱신}
녹화: Playwright로 reel.html을 1600x900 녹화 → ffmpeg로 docs/presentation/video/reel.mp4
"""
import collections, json, re, shutil, os
T = [json.loads(l) for l in open("data/train_ds_v2/test.jsonl")]
Z = json.load(open("outputs/eval_v2test_zeroshot.json"))["rows"]
V = json.load(open("outputs/eval_v2test_lora_v3.json"))["rows"]
by = collections.defaultdict(dict)
for i, r in enumerate(T):
    m = r["meta"]
    if m["source"] == "aihub" and m["qtype"] in ("light_state", "go_straight", "turn_left"):
        by[r["images"][0]][m["qtype"]] = i
imgs = sorted([k for k, d in by.items() if "light_state" in d and ("go_straight" in d or "turn_left" in d)],
              key=lambda k: (T[by[k]["light_state"]]["meta"]["group"], k))
N = 16; pick = [imgs[int(j * len(imgs) / N)] for j in range(N)]


def cut(s, n=56):
    s = " ".join(s.split())
    if len(s) <= n: return s
    k = s.rfind(". ", 0, n)
    return s[:k + 1] if k >= 24 else s[:n - 1].rstrip() + "…"


os.makedirs("outputs/reel/img", exist_ok=True); full, items = [], []
for j, img in enumerate(pick):
    d = by[img]; pref = "go_straight" if j % 2 == 0 else "turn_left"
    qt = pref if pref in d else ("turn_left" if pref == "go_straight" else "go_straight"); i = d[qt]
    name = f"img/{j:02d}.jpg"; shutil.copy(img, "outputs/reel/" + name)
    o = {"img": name, "q": T[i]["messages"][1]["content"], "qtype": qt, "key": T[i]["meta"]["key"],
         "light": T[d["light_state"]]["meta"]["key"], "base": Z[i]["pred"].strip(), "base_ok": Z[i]["ok"],
         "v3": V[i]["pred"].strip(), "v3_ok": V[i]["ok"], "row": i, "group": T[i]["meta"]["group"]}
    full.append(o)
    items.append({"img": name, "q": o["q"], "light": o["light"], "gt": o["key"], "b": cut(o["base"]), "bo": o["base_ok"],
                  "v": cut(o["v3"]), "vo": o["v3_ok"], "g": o["group"]})
json.dump({"n_pool": len(imgs), "items": full}, open("outputs/reel/reel.json", "w"), ensure_ascii=False, indent=1)
h = "outputs/reel/reel.html"; s = open(h).read()
s = re.sub(r"const IT=\[.*?\], D=", lambda _: "const IT=" + json.dumps(items, ensure_ascii=False) + ", D=", s, count=1, flags=re.S)
open(h, "w").write(s)
print(f"후보 {len(imgs)}장 → {len(set(pick))}장 | Base {sum(o['base_ok'] for o in full)}/16 · v3 {sum(o['v3_ok'] for o in full)}/16")
