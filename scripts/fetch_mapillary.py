"""Mapillary API v4로 서울 주요 도로의 '교통표지가 찍힌' 거리 이미지 수집.
- map_features(layers=trafficsigns)로 표지판 위치와 클래스(object_value, 약한 라벨)를 얻고
- 그 표지판이 보이는 이미지를 1024px 썸네일로 저장.
- sequence id를 함께 저장 → train/test를 시퀀스 단위로 분할해 누수 방지.
라이선스: CC BY-SA 4.0 (creator를 meta에 기록해 출처 표기)

사용: MAPILLARY_TOKEN=MLY|... python scripts/fetch_mapillary.py data/raw/mapillary --max 1500
"""
import argparse, base64, json, os, time
from pathlib import Path
import requests
import mapbox_vector_tile as mvt

API = "https://graph.mapillary.com"
# 서울 주요 간선도로 중심 좌표 (lat, lon) — 버스전용차로/스쿨존/표지판 밀집 지역 위주
CENTERS = {
    "gangnam-daero": (37.4979, 127.0276), "jongno": (37.5704, 126.9920), "yeouido": (37.5219, 126.9245),
    "yeongdeungpo": (37.5157, 126.9073), "sinchon": (37.5551, 126.9369), "jamsil": (37.5133, 127.1001),
    "mapo": (37.5440, 126.9516), "seongsu": (37.5446, 127.0559), "nowon": (37.6551, 127.0613),
    "guro": (37.4954, 126.8875),
}
SIGN_PREFIX = ("regulatory--", "warning--", "information--", "complementary--")
STEP = 0.009  # API 제한: bbox < 0.01도


def tiles(lat, lon, n=2):
    for i in range(-n, n):
        for j in range(-n, n):
            y, x = lat + i * STEP, lon + j * STEP
            yield f"{x:.5f},{y:.5f},{x + STEP:.5f},{y + STEP:.5f}"


def sign_boxes(get, image_id, value):
    """해당 이미지의 detections 중 sign_value와 같은 것의 정규화 bbox [x0,y0,x1,y1] 목록.
    geometry는 base64 vector tile(extent 4096). mapbox_vector_tile가 y를 위쪽 기준으로 뒤집으므로 1-y로 되돌림."""
    out = []
    for d in get(f"{image_id}/detections", fields="value,geometry").get("data", []):
        if d.get("value") != value: continue
        for layer in mvt.decode(base64.b64decode(d["geometry"])).values():
            ext = layer.get("extent", 4096)
            for f in layer["features"]:
                pts = f["geometry"]["coordinates"][0]
                xs = [q[0] / ext for q in pts]; ys = [1 - q[1] / ext for q in pts]
                out.append([round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--max", type=int, default=1500)
    ap.add_argument("--per-feature", type=int, default=2, help="표지판 1개당 최대 이미지 수(중복 억제)")
    ap.add_argument("--min-w", type=float, default=0.02, help="표지판 bbox 최소 너비(이미지 너비 비율). 너무 작아 안 보이는 사진 제외")
    ap.add_argument("--per-class", type=int, default=120, help="sign_value당 최대 이미지 수(클래스 불균형 억제)")
    a = ap.parse_args()
    tok = os.environ.get("MAPILLARY_TOKEN")
    if not tok and Path(".env").exists():  # 프로젝트 루트 .env의 MAPILLARY_TOKEN=... 사용
        tok = next((l.split("=", 1)[1].strip() for l in open(".env") if l.startswith("MAPILLARY_TOKEN=")), None)
    assert tok, "MAPILLARY_TOKEN 이 없습니다 (.env 또는 환경변수)"
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    S = requests.Session(); S.headers["Authorization"] = f"OAuth {tok}"

    def get(path, **params):
        for i in range(5):
            r = S.get(f"{API}/{path}", params=params, timeout=30)
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** i); continue
            r.raise_for_status(); return r.json()
        r.raise_for_status()

    meta_path = out / "meta.jsonl"
    old = [json.loads(l) for l in open(meta_path)] if meta_path.exists() else []
    seen = {m["image_id"] for m in old}
    from collections import Counter
    per_cls = Counter(m["sign_value"] for m in old)
    mf = open(meta_path, "a")
    for area, (lat, lon) in CENTERS.items():
        for bbox in tiles(lat, lon):
            if len(seen) >= a.max: break
            feats = get("map_features", fields="id,object_value", bbox=bbox, layers="trafficsigns", limit=200).get("data", [])
            # layers 파라미터가 무시되고 노면 객체(construction--flat--driveway 등)도 섞여 옴 → 표지판 클래스만 필터
            feats = [f for f in feats if f.get("object_value", "").startswith(SIGN_PREFIX)]
            for f in feats:
                if len(seen) >= a.max: break
                if per_cls[f["object_value"]] >= a.per_class: continue
                imgs = get(f["id"], fields="images").get("images", {}).get("data", [])[:8]
                kept = 0
                for im in imgs:
                    if im["id"] in seen or len(seen) >= a.max or kept >= a.per_feature: continue
                    # 약한 라벨 검증: 그 표지판이 이 사진에서 실제로 검출됐고 충분히 큰지
                    boxes = [b for b in sign_boxes(get, im["id"], f["object_value"]) if b[2] - b[0] >= a.min_w]
                    if not boxes: continue
                    info = get(im["id"], fields="id,thumb_1024_url,sequence,creator,captured_at,computed_geometry")
                    if "thumb_1024_url" not in info: continue
                    dst = out / "images" / f"{im['id']}.jpg"
                    dst.write_bytes(requests.get(info["thumb_1024_url"], timeout=60).content)
                    seen.add(im["id"]); kept += 1; per_cls[f["object_value"]] += 1
                    mf.write(json.dumps(dict(image_id=im["id"], file=f"images/{dst.name}", area=area,
                                             sign_value=f["object_value"], sign_boxes=boxes, sequence=info.get("sequence"),
                                             creator=info.get("creator", {}).get("username"),
                                             captured_at=info.get("captured_at"),
                                             source=f"https://www.mapillary.com/app/?pKey={im['id']}",
                                             license="CC BY-SA 4.0"), ensure_ascii=False) + "\n")
                    mf.flush()
            print(area, bbox, "total", len(seen), flush=True)
    print("done", len(seen))


if __name__ == "__main__":
    main()
