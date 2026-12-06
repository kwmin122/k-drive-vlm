"""K-Drive test셋 엄격 채점 평가 (zero-shot vs LoRA 비교용).
채점: 답변에서 '가장 먼저 등장한 판정 표현'이 정답 키와 일치해야 정답.
  - 가능/불가, 예/아니오, 일시정지(우회전), 제한속도 숫자, 신호 색, 표지 의미 키워드
사용: python scripts/eval_qa.py data/train_ds/test.jsonl outputs/eval_zeroshot.json [--adapter outputs/adapters/xxx]
"""
import argparse, json, re, time
from collections import defaultdict

DEC = {  # 판정 → 표현 패턴
    "가능": [r"가능", r"할 수 있", r"해도 됩", r"해도 괜찮", r"됩니다", r"통과할 수 있"],
    "불가": [r"불가", r"안 ?됩", r"할 수 없", r"하면 안", r"금지", r"정지해야", r"멈춰야", r"통과할 수 없", r"없습니다"],
    "예": [r"^\s*(예|네)\b", r"줄여야", r"초과"],
    "아니오": [r"아니", r"줄이지 않", r"필요(가)? 없", r"이내", r"지키고", r"범위 내", r"유지"],
}
COLOR = {"녹색": [r"녹색", r"초록", r"파란", r"청색"], "적색": [r"적색", r"빨간"], "황색": [r"황색", r"노란"]}


def first(text, table):
    best = None
    for lab, pats in table.items():
        for p in pats:
            m = re.search(p, text, re.M)
            if m and (best is None or m.start() < best[0]): best = (m.start(), lab)
    return best[1] if best else None


def score(meta, text):
    qt, key = meta["qtype"], meta["key"]
    if key in ("가능", "불가") and qt != "turn_right":
        return first(text, {k: DEC[k] for k in ("가능", "불가")}) == key
    if key in ("예", "아니오"):
        return first(text, {k: DEC[k] for k in ("예", "아니오")}) == key
    if qt == "turn_right":
        stop = bool(re.search(r"일시 ?정지|정지한 (뒤|후)|멈춘 (뒤|후)|멈춘 다음", text))
        return stop if key == "일시정지" else (not stop and first(text, {k: DEC[k] for k in ("가능", "불가")}) == "가능")
    if qt == "speed_limit":
        nums = re.findall(r"\d+", text)
        return bool(nums) and nums[0] == key
    if qt == "light_state":
        c = first(text, COLOR)
        ok = c == key[:2]
        return ok and (("화살표" in key) == bool(re.search(r"화살표|좌회전", text)))
    return key in text  # sign_rule 의미 키워드


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test"); ap.add_argument("out")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import mlx.core as mx
    from mlx.utils import tree_map
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = load(a.model, adapter_path=a.adapter) if a.adapter else load(a.model)
    model.update(tree_map(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float16 else x, model.parameters()))  # NaN 방지(#5)
    rows = [json.loads(l) for l in open(a.test)]
    if a.limit: rows = rows[: a.limit]
    res, by = [], defaultdict(lambda: [0, 0])
    for i, r in enumerate(rows):
        msgs = r["messages"][:-1]
        prompt = apply_chat_template(processor, model.config, msgs, num_images=1)
        t = time.time()
        out = generate(model, processor, prompt, r["images"], max_tokens=96, temperature=0.0, verbose=False)
        text = (out.text if hasattr(out, "text") else out).strip()
        ok = score(r["meta"], text)
        k = r["meta"]["qtype"]; by[k][0] += ok; by[k][1] += 1
        res.append({"q": msgs[-1]["content"], "gt": r["messages"][-1]["content"], "pred": text, "ok": ok,
                    "meta": r["meta"], "image": r["images"][0], "sec": round(time.time() - t, 2)})
        print(f"[{i+1}/{len(rows)}] {'O' if ok else 'X'} {k}/{r['meta']['key']} | {text[:70]!r}", flush=True)
    tot = sum(v[0] for v in by.values()), sum(v[1] for v in by.values())
    summary = {k: f"{v[0]}/{v[1]} ({v[0]/v[1]:.0%})" for k, v in sorted(by.items())}
    summary["ALL"] = f"{tot[0]}/{tot[1]} ({tot[0]/tot[1]:.1%})"
    json.dump({"adapter": a.adapter, "summary": summary, "rows": res}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
