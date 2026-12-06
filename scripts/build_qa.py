"""라벨 → 판단형 한국어 VQA(JSONL) 생성.

AI Hub 신호등/표지판 라벨(정확한 GT)과 Mapillary 표지 클래스(검출 검증된 약한 라벨)를
한국 도로교통법 규칙 템플릿으로 변환한다. 답은 항상 '판정 키워드. 근거' 형식이라 엄격 채점이 가능하다.

출력 행: {"images":[path], "messages":[user, assistant], "meta":{source, qtype, key, group}}
split: AI Hub는 100프레임 블록(group), Mapillary는 sequence 단위 → 같은 주행 장면이 train/test에 섞이지 않음.

사용: python scripts/build_qa.py --out data/processed
"""
import argparse, hashlib, json, os, random
from collections import Counter
from pathlib import Path

# (라벨 폴더, 이미지 폴더, 블록×상태별 최대 이미지 수[None=무제한]) — 연속 프레임 중복 억제
AIHUB_SRC = [
    ("data/raw/aihub/sample/라벨링데이터/라벨링데이터_1026/1280_720/daylight",
     "data/raw/aihub/sample/원천데이터/1280_720/daylight", None),
    ("data/raw/aihub/val3/label", "data/raw/aihub/val3/image", 6),
]
MAPI = "data/raw/mapillary"
TEST_FRAC = 0.2                      # AI Hub 100프레임 블록 해시 기준 20% test
TEST_MAPI_FRAC = 0.15                # sequence 해시 기준 15% test

R = random.Random(0)
pick = lambda xs: R.choice(xs)


def is_test(group, frac):
    return int(hashlib.md5(group.encode()).hexdigest(), 16) % 100 < frac * 100


# ---------- 신호등 ----------
def light_state(at):
    on = {k for k, v in at.items() if v == "on"}
    if on & {"x_light", "others_arrow"} or not on: return None   # 모호한 상태는 제외
    if on == {"green"}: return "green"
    if on == {"red"}: return "red"
    if on == {"yellow"}: return "yellow"
    if on == {"red", "left_arrow"}: return "red+left"
    if on == {"green", "left_arrow"}: return "green+left"
    return None


def color_ok(img_path, box, st, W=1280, H=720):
    """라벨 색이 실제 박스 픽셀에 보이는지 HSV로 검증(과노출·가림·잘림 라벨 제거)."""
    import colorsys
    from PIL import Image
    x0, y0, x1, y1 = box
    if x0 <= 2 or y0 <= 2 or x1 >= W - 2 or y1 >= H - 2: return False        # 가장자리에서 잘린 신호등
    im = Image.open(img_path).convert("RGB").crop(box).resize((48, 16))
    cnt = {"red": 0, "yellow": 0, "green": 0}
    for r, g, b in im.get_flattened_data() if hasattr(im, 'get_flattened_data') else im.getdata():
        h, s_, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        if s_ < 0.35 or v < 0.45: continue
        if h < 0.05 or h > 0.92: cnt["red"] += 1
        elif h < 0.17: cnt["yellow"] += 1
        elif 0.33 < h < 0.56: cnt["green"] += 1
    tot = sum(cnt.values()) or 1
    need = {"green": ["green"], "red": ["red"], "yellow": ["yellow"], "red+left": ["red", "green"], "green+left": ["green"]}[st]
    return all(cnt[c] >= 12 and cnt[c] / tot >= 0.3 for c in need)


def main_light(anns, min_w, img=None):
    cars = [a for a in anns if a["class"] == "traffic_light" and a.get("type") == "car"]
    if not cars: return None
    w = lambda a: a["box"][2] - a["box"][0]
    big = max(cars, key=w)
    if w(big) < min_w: return None
    peers = [a for a in cars if w(a) >= 0.5 * w(big)]
    states = {light_state(a["attribute"][0]) for a in peers}
    st = states.pop() if len(states) == 1 and None not in states else None
    if st and img and not color_ok(img, big["box"], st): return None
    return st


STATE_KO = {"green": "녹색", "red": "적색", "yellow": "황색", "red+left": "적색과 좌회전 화살표", "green+left": "녹색과 좌회전 화살표"}


def light_qas(st):
    qs = []
    desc = STATE_KO[st]
    qs.append(("light_state", pick(["전방 차량 신호등은 지금 어떤 신호인가요?", "앞쪽 신호등에 무슨 불이 켜져 있나요?"]),
               desc, f"{desc} 신호입니다."))
    q = pick(["지금 정지선을 지나 직진해도 되나요?", "이 신호에서 바로 직진해도 될까요?", "전방 신호를 보고, 지금 교차로를 직진 통과해도 되나요?"])
    if st.startswith("green"):
        qs.append(("go_straight", q, "가능", "가능합니다. 차량 신호가 녹색이므로 주변을 살피며 직진할 수 있습니다."))
    elif st == "yellow":
        qs.append(("go_straight", q, "불가", "불가합니다. 황색 신호이므로 정지선 앞에 정지해야 하며, 이미 교차로에 진입한 경우에만 신속히 빠져나갑니다."))
    else:
        extra = " 좌회전 화살표는 좌회전 차로 차량에만 해당합니다." if st == "red+left" else ""
        qs.append(("go_straight", q, "불가", "불가합니다. 차량 신호가 적색이므로 정지선 앞에서 정지해야 합니다." + extra))
    q = pick(["지금 좌회전해도 되나요? (비보호 표지는 없습니다)", "비보호 표지가 없는 교차로입니다. 지금 좌회전할 수 있나요?"])
    if "left" in st:
        qs.append(("turn_left", q, "가능", "가능합니다. 좌회전 화살표 신호가 켜져 있으므로 좌회전 차로에서 좌회전할 수 있습니다."))
    else:
        why = {"green": "녹색 신호지만 좌회전 화살표가 없어", "red": "적색 신호이고 좌회전 화살표가 없어", "yellow": "황색 신호이고 좌회전 화살표가 없어"}[st]
        qs.append(("turn_left", q, "불가", f"불가합니다. {why} 좌회전할 수 없습니다."))
    q = pick(["지금 우회전하려면 어떻게 해야 하나요?", "이 신호에서 우회전해도 되나요?"])
    if st.startswith("red"):
        qs.append(("turn_right", q, "일시정지", "일시정지 후 가능합니다. 차량 신호가 적색이면 정지선 앞에서 반드시 일시정지한 뒤 보행자가 없을 때 서행하며 우회전합니다."))
    elif st.startswith("green"):
        qs.append(("turn_right", q, "가능", "가능합니다. 녹색 신호이므로 횡단보도 보행자에 주의하며 서행으로 우회전할 수 있습니다."))
    return qs


# ---------- 속도/높이 ----------
def num(t):
    try: return float(t)
    except (TypeError, ValueError): return None


def speed_qas(limit, src_hint):
    lim = int(limit)
    qs = [("speed_limit", pick(["이 도로의 제한속도는 몇 km/h인가요?", "표지판에 따르면 여기서 최고 속도는 얼마인가요?"]),
           str(lim), f"제한속도는 {lim}km/h입니다.")]
    v = lim + pick([-20, -10, 0, 10, 20])
    v = max(v, 10)
    q = f"지금 시속 {v}km로 달리고 있습니다. 속도를 줄여야 하나요?"
    if v > lim:
        qs.append(("speed_judge", q, "예", f"예, 줄여야 합니다. 제한속도 {lim}km/h 표지가 있어 {v}km/h는 {v - lim}km/h 초과입니다."))
    else:
        qs.append(("speed_judge", q, "아니오", f"아니오, 제한속도 {lim}km/h 이내이므로 줄이지 않아도 됩니다."))
    return qs


def height_qas(h):
    t = round(h + pick([-0.4, -0.2, 0.2, 0.4]), 1)
    q = f"높이 {t}m인 화물차입니다. 이 앞을 지나가도 되나요?"
    if t > h:
        return [("height_judge", q, "불가", f"불가합니다. 높이제한 {h}m 표지가 있어 {t}m 차량은 통과할 수 없습니다.")]
    return [("height_judge", q, "가능", f"가능합니다. 높이제한이 {h}m이므로 {t}m 차량은 통과할 수 있습니다.")]


def aihub_rows(min_light_w, min_sign_w, allow_height):
    rows = []
    for lbl_dir, img_dir, cap in AIHUB_SRC:
        if os.path.isdir(lbl_dir): rows += _aihub_src(lbl_dir, img_dir, cap, min_light_w, min_sign_w, allow_height)
    return rows


def _aihub_src(lbl_dir, img_dir, cap, min_light_w, min_sign_w, allow_height):
    rows, used, last = [], Counter(), {}
    def take(grp, k, idx):  # 블록×키별 상한 + 최소 5프레임 간격(연속 프레임 중복 억제)
        if cap is None: return True
        if used[grp, k] >= cap or idx - last.get((grp, k), -99) < 5: return False
        used[grp, k] += 1; last[grp, k] = idx; return True
    for f in sorted(os.listdir(lbl_dir)):
        j = json.load(open(os.path.join(lbl_dir, f)))
        img = os.path.join(img_dir, j["image"]["filename"])
        if not os.path.exists(img): continue
        anns = j["annotation"]; qas = []
        grp, idx = f[:7], int(f[1:9])
        st = main_light(anns, min_light_w, img)
        if st and take(grp, st, idx): qas += light_qas(st)
        signs = [a for a in anns if a["class"] == "traffic_sign" and a.get("type") == "restriction"
                 and a["box"][2] - a["box"][0] >= min_sign_w]
        speeds = {num(a.get("text")) for a in signs if num(a.get("text")) and 20 <= num(a.get("text")) <= 110 and num(a.get("text")) % 10 == 0}
        if len(speeds) == 1:
            sp = speeds.pop()
            if take(grp, sp, idx): qas += speed_qas(sp, "aihub")
        heights = {num(a.get("text")) for a in signs if num(a.get("text")) and 2.0 <= num(a.get("text")) <= 5.0 and num(a.get("text")) % 1}
        if allow_height and len(heights) == 1: qas += height_qas(heights.pop())
        for qt, q, key, ans in qas:
            rows.append(dict(img=img, q=q, a=ans, meta=dict(source="aihub", qtype=qt, key=key, group=grp,
                                                          split="test" if is_test(grp, TEST_FRAC) else "train")))
    return rows


# ---------- Mapillary (표지 클래스 템플릿) ----------
MAPI_T = {
    "regulatory--no-left-turn": [("sign_rule", "여기서 좌회전할 수 있나요?", "불가", "불가합니다. 좌회전 금지 표지가 있어 이 지점에서 좌회전할 수 없습니다.")],
    "regulatory--no-right-turn": [("sign_rule", "여기서 우회전할 수 있나요?", "불가", "불가합니다. 우회전 금지 표지가 있어 이 지점에서 우회전할 수 없습니다.")],
    "regulatory--no-u-turn": [("sign_rule", "여기서 유턴해도 되나요?", "불가", "불가합니다. 유턴 금지 표지가 있어 유턴할 수 없습니다.")],
    "regulatory--u-turn": [("sign_rule", "여기서 유턴할 수 있나요?", "가능", "가능합니다. 유턴 표지가 있으므로 보조표지(신호 조건 등)를 지키며 유턴 구역에서 유턴할 수 있습니다.")],
    "regulatory--no-parking": [("sign_rule", "이 도로변에 잠깐 주차해도 되나요?", "불가", "불가합니다. 주차금지 표지가 있어 이 구간에는 주차할 수 없습니다.")],
    "regulatory--no-stopping": [("sign_rule", "여기에 잠시 차를 세워도 되나요?", "불가", "불가합니다. 정차·주차금지 표지가 있어 차를 세울 수 없습니다.")],
    "regulatory--no-entry": [("sign_rule", "이 길로 진입해도 되나요?", "불가", "불가합니다. 진입금지 표지가 있어 들어갈 수 없습니다.")],
    "regulatory--road-closed-to-vehicles": [("sign_rule", "자동차로 이 길에 들어가도 되나요?", "불가", "불가합니다. 차량 통행금지 표지가 있어 진입할 수 없습니다.")],
    "regulatory--yield": [("sign_rule", "이 표지가 있는 곳에서는 어떻게 운전해야 하나요?", "양보", "양보해야 합니다. 양보 표지가 있으므로 교차 도로의 차량에 진로를 양보하고 필요하면 정지합니다.")],
    "regulatory--keep-right": [("sign_rule", "이 표지에 따르면 어느 쪽으로 진행해야 하나요?", "우측", "우측으로 진행해야 합니다. 우측면 통행 표지입니다.")],
    "warning--pedestrians-crossing": [("sign_rule", "이 표지는 무엇을 알려주며 어떻게 운전해야 하나요?", "횡단보도", "전방에 횡단보도가 있음을 알리는 주의 표지입니다. 감속하고 보행자가 있으면 정지해야 합니다.")],
    "warning--traffic-merges-right": [("sign_rule", "이 주의 표지는 무엇을 뜻하나요?", "합류", "우측에서 차량이 합류한다는 주의 표지입니다. 합류 차량에 주의하며 감속합니다.")],
    "warning--road-narrows-right": [("sign_rule", "이 주의 표지는 무엇을 뜻하나요?", "좁아", "전방 도로 우측이 좁아진다는 주의 표지입니다. 감속하고 차로 변경에 대비합니다.")],
    "warning--children": [("sign_rule", "이 표지가 있는 곳에서 주의할 점은?", "어린이", "어린이 보호 표지입니다. 어린이가 갑자기 나올 수 있으니 서행해야 합니다.")],
}


def mapi_rows():
    rows = []
    p = Path(MAPI) / "meta.jsonl"
    if not p.exists(): return rows
    for l in open(p):
        m = json.loads(l)
        v = m["sign_value"].rsplit("--", 1)[0]          # 'regulatory--no-left-turn--g1' → 접미 g1 제거
        qas = list(MAPI_T.get(v, []))
        if v.startswith("regulatory--maximum-speed-limit-"):
            n = num(v.rsplit("-", 1)[-1])
            if n: qas += speed_qas(n, "mapillary")
        if not qas: continue
        seq = m.get("sequence") or m["image_id"]
        test = is_test(seq, TEST_MAPI_FRAC)
        for qt, q, key, ans in qas:
            rows.append(dict(img=os.path.join(MAPI, m["file"]), q=q, a=ans,
                             meta=dict(source="mapillary", qtype=qt, key=key, group=seq, sign=v, split="test" if test else "train")))
    return rows


def stratified_group_split(rows, frac):
    """그룹(주행 블록/시퀀스) 단위를 유지하면서 (qtype,key)별로 약 frac만큼 test에 가도록 탐욕적으로 배정."""
    by_g = {}
    for r in rows: by_g.setdefault(r["meta"]["group"], []).append(r)
    total = Counter((r["meta"]["qtype"], r["meta"]["key"]) for r in rows)
    cur = Counter(); groups = sorted(by_g); R2 = random.Random(42); R2.shuffle(groups)
    for g in groups:
        ks = Counter((r["meta"]["qtype"], r["meta"]["key"]) for r in by_g[g])
        gain = sum(n for k, n in ks.items() if cur[k] + n <= frac * total[k] + 1)
        sp = "test" if gain >= 0.5 * sum(ks.values()) else "train"
        if sp == "test": cur.update(ks)
        for r in by_g[g]: r["meta"]["split"] = sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--min-light-w", type=int, default=24, help="주 신호등 최소 너비(px, 1280 기준)")
    ap.add_argument("--min-sign-w", type=int, default=20)
    ap.add_argument("--height", action="store_true", help="높이제한 문항 포함(표지 의미 육안 확인 후)")
    a = ap.parse_args()
    rows = aihub_rows(a.min_light_w, a.min_sign_w, a.height) + mapi_rows()
    stratified_group_split(rows, 0.2)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "test"):
        sub = [r for r in rows if r["meta"]["split"] == sp]
        R.shuffle(sub)
        with open(out / f"kdrive_{sp}.jsonl", "w") as f:
            for r in sub:
                f.write(json.dumps({"images": [r["img"]],
                                    "messages": [{"role": "user", "content": r["q"]}, {"role": "assistant", "content": r["a"]}],
                                    "meta": r["meta"]}, ensure_ascii=False) + "\n")
        c = Counter((r["meta"]["source"], r["meta"]["qtype"], r["meta"]["key"]) for r in sub)
        print(f"== {sp}: {len(sub)} rows, {len({r['img'] for r in sub})} images")
        for k, n in sorted(c.items()): print("  ", n, *k)


if __name__ == "__main__":
    main()
