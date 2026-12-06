"""kdrive_{train,test}.jsonl → mlx_vlm.train용 폴더(train/valid/test.jsonl + 리사이즈 이미지).
- 이미지: 긴 변 --max-side(px)로 축소해 저장(비전 토큰 수·메모리 절감), 절대 경로 사용
- valid: train 그룹(주행 블록/시퀀스) 중 10%를 떼어 loss 모니터링용
- system 프롬프트를 학습/평가에 동일하게 넣음
사용: python scripts/make_train_ds.py data/processed data/train_ds --max-side 896
"""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
from PIL import Image

SYS = "당신은 한국 도로 환경을 이해하는 운전 보조 AI입니다. 한국어로 간결하게 답하세요."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--max-side", type=int, default=896)
    ap.add_argument("--cap-train", type=int, default=0, help="train의 (qtype,key)별 최대 문항 수(0=무제한), 클래스 균형용")
    ap.add_argument("--cap-test", type=int, default=0, help="test의 (qtype,key)별 최대 문항 수(0=무제한), 평가 시간 절감용")
    a = ap.parse_args()
    dst = Path(a.dst).resolve(); (dst / "images").mkdir(parents=True, exist_ok=True)
    cache = {}

    def img(p):
        if p not in cache:
            out = dst / "images" / (hashlib.md5(p.encode()).hexdigest()[:16] + ".jpg")
            if not out.exists():
                im = Image.open(p).convert("RGB"); im.thumbnail((a.max_side, a.max_side)); im.save(out, quality=92)
            cache[p] = str(out)
        return cache[p]

    def conv(r):
        return {"images": [img(r["images"][0])],
                "messages": [{"role": "system", "content": SYS}] + r["messages"], "meta": r["meta"]}

    tr = [json.loads(l) for l in open(Path(a.src) / "kdrive_train.jsonl")]
    te = [json.loads(l) for l in open(Path(a.src) / "kdrive_test.jsonl")]
    is_val = lambda g: int(hashlib.md5(("v" + g).encode()).hexdigest(), 16) % 10 == 0
    sp = {"train": [r for r in tr if not is_val(r["meta"]["group"])],
          "valid": [r for r in tr if is_val(r["meta"]["group"])], "test": te}

    def cap(rows, n):  # 입력 순서(build_qa에서 seed 셔플됨) 앞에서부터 (qtype,key)별 n개
        if not n: return rows
        c = Counter(); out = []
        for r in rows:
            k = (r["meta"]["qtype"], r["meta"]["key"])
            if c[k] < n: c[k] += 1; out.append(r)
        return out
    sp["train"] = cap(sp["train"], a.cap_train); sp["test"] = cap(sp["test"], a.cap_test)
    for k, rows in sp.items():
        with open(dst / f"{k}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(conv(r), ensure_ascii=False) + "\n")
        print(k, len(rows))


if __name__ == "__main__":
    main()
