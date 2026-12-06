"""v2 test 평가 결과 여러 개를 한 표로 비교 (RESULTS.md용 마크다운 출력).
- 깨끗한 부분집합: v1 train/valid 그룹에 속하지 않는 문항만 (#20)
- 화살표 지표: light_state 중 정답에 '화살표'가 있는 문항, turn_left 정답 '가능' 문항
사용: python scripts/compare_evals.py 이름=outputs/eval_a.json 이름=outputs/eval_b.json ...
"""
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
v1_groups = {json.loads(l)["meta"]["group"]
             for sp in ("train", "valid") for l in open(ROOT / f"data/train_ds/{sp}.jsonl")}

cols = [a.split("=", 1) for a in sys.argv[1:]]
stats = []
for _, path in cols:
    s = defaultdict(lambda: [0, 0])
    for r in json.load(open(path))["rows"]:
        m, ok = r["meta"], int(bool(r["ok"]))
        keys = [m["qtype"], "ALL"]
        if m["group"] not in v1_groups: keys.append("깨끗한 부분집합")
        if m["qtype"] == "light_state" and "화살표" in m["key"]: keys.append("신호등: 좌회전 화살표 포함")
        if m["qtype"] == "light_state" and "화살표" not in m["key"]: keys.append("신호등: 화살표 없음")
        if m["qtype"] == "turn_left": keys.append(f"turn_left 정답={m['key']}")
        for k in keys: s[k][0] += ok; s[k][1] += 1
    stats.append(s)

rows = sorted(k for k in stats[0] if k not in ("ALL", "깨끗한 부분집합") and ":" not in k and "=" not in k)
rows += ["ALL", "깨끗한 부분집합"] + sorted(k for k in stats[0] if ":" in k or "=" in k)
print("| 문항 유형 | " + " | ".join(n for n, _ in cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for k in rows:
    cells = [f"{s[k][0]}/{s[k][1]} ({100 * s[k][0] / s[k][1]:.0f}%)" if s[k][1] else "-" for s in stats]
    print(f"| {k} | " + " | ".join(cells) + " |")
