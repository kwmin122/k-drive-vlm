"""HuggingFace 공개용 데이터셋 폴더 생성 (업로드는 별도, 사용자 확인 후).
- Mapillary(CC BY-SA 4.0): 이미지 포함 + 출처(image_id, creator, URL) 표기
- AI Hub: 재배포 금지 → 이미지 없이 QA와 원본 파일명·묶음 이름만 공개. 이용자가 AI Hub에서 직접 받아 매칭
사용: python scripts/export_hf.py data/train_ds_v2 dataset
"""
import argparse, hashlib, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ds"); ap.add_argument("out"); a = ap.parse_args()
    ds, out = Path(a.ds), Path(a.out); (out / "images" / "mapillary").mkdir(parents=True, exist_ok=True)
    mapi = {}
    for l in open(ROOT / "data/raw/mapillary/meta.jsonl"):
        m = json.loads(l); mapi[Path(m["file"]).name] = m
    # 리사이즈 이미지 이름 = md5(원본 경로)[:16] (make_train_ds.py) → 정확한 역매핑
    src = {}
    for sp in ("train", "test"):
        for l in open(ROOT / f"data/processed/kdrive_{sp}.jsonl"):
            o = json.loads(l)["images"][0]; src[hashlib.md5(o.encode()).hexdigest()[:16]] = o
    for sp in ("train", "valid", "test"):
        n = 0
        with open(out / f"{sp}.jsonl", "w") as f:
            for l in open(ds / f"{sp}.jsonl"):
                r = json.loads(l); msgs = r["messages"]
                orig = src[Path(r["images"][0]).stem]
                name = Path(orig).name
                row = {"question": msgs[1]["content"], "answer": msgs[2]["content"], **r["meta"]}
                if r["meta"]["source"] == "mapillary":
                    shutil.copy(r["images"][0], out / "images" / "mapillary" / name)
                    m = mapi[name]
                    row |= {"image": f"images/mapillary/{name}", "license": m["license"], "credit": m["creator"],
                            "source_url": m["source"]}
                else:
                    pack = "sample" if "/sample/" in orig else "c_validation_1280_720_daylight_3"
                    row |= {"image": None, "aihub_file": name, "aihub_pack": pack,
                            "license": "AI Hub 이용약관(재배포 불가) — https://aihub.or.kr dataSetSn=188"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); n += 1
        print(sp, n)


if __name__ == "__main__":
    main()
