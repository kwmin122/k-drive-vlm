"""하이브리드 채점(재추론 없음): VLM은 신호 색, 규칙(scripts/arrow_rule 결과 outputs/arrow_rule.json)은 화살표 유무를 맡는다.
- light_state: VLM 답의 색 + 규칙이 화살표라고 하면 '과 좌회전 화살표'를 붙이고, 아니면 화살표 표현을 뺀다.
- turn_left: 규칙이 화살표라고 하면 '가능', 아니면 '불가'(비보호 표지 없음 전제). 적색+화살표도 좌회전 가능.
규칙 판정이 없는 이미지(라벨 bbox 없음)는 VLM 답을 그대로 쓴다. bbox는 라벨 값(oracle)이다.
화살표 판별기는 --arrow로 고른다: rule(기본) | logreg | cnn0 | cnn1 | cnn2 (outputs/arrow_clf.json) | yolo_cnn0 (outputs/arrow_yolo.json)
사용: python scripts/hybrid_eval.py [--arrow cnn0] outputs/eval_v2test_lora_v3.json [...]
"""
import argparse, json, re, sys
from eval_qa import score, first, COLOR

ap = argparse.ArgumentParser(); ap.add_argument("--arrow", default="rule"); ap.add_argument("evals", nargs="+"); a = ap.parse_args()
if a.arrow == "rule":
    rule = {x["img"]: x["pred"] for x in json.load(open("outputs/arrow_rule.json"))["test"]}
elif a.arrow.startswith("yolo"):
    y = json.load(open("outputs/arrow_yolo.json")); rule = {k: v for k, v in y["pred"][a.arrow].items() if v is not None}
else:
    c = json.load(open("outputs/arrow_clf.json"))
    pred = c["logreg"]["pred"] if a.arrow == "logreg" else c["cnn"][int(a.arrow[-1])]["pred"]
    rule = dict(zip(c["test_img"], pred))
for path in a.evals:
    rows = json.load(open(path))["rows"]; st = {}
    for r in rows:
        m = r["meta"]; q = m["qtype"]
        if q not in ("light_state", "turn_left"): continue
        arrow = rule.get(r["image"]); t = r["pred"]
        if arrow is not None and q == "light_state":
            c = first(t, COLOR)
            t = f"{c} 신호입니다." if c else t
            if c and arrow: t = f"{c}과 좌회전 화살표 신호입니다."
        if arrow is not None and q == "turn_left":
            t = "가능합니다." if arrow else "불가합니다."
        k = q + (" 화살표" if "화살표" in m["key"] or (q == "turn_left" and m["key"] == "가능") else " 기타")
        for kk in (q, k):
            s = st.setdefault(kk, [0, 0, 0]); s[0] += r["ok"]; s[1] += score(m, t); s[2] += 1
    print(path, "| 화살표 판별:", a.arrow)
    for k, (a, h, n) in sorted(st.items()): print(f"  {k:18s} VLM {a}/{n} ({a/n:.0%}) → 하이브리드 {h}/{n} ({h/n:.0%})")
