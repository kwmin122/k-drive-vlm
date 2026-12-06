"""Wikimedia Commons에서 한국 도로 사진(zero-shot 탐색용) 수집. 라이선스/작성자 메타데이터 함께 저장."""
import json, sys, time, io, re
from pathlib import Path
import requests
from PIL import Image

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/commons"); OUT.mkdir(parents=True, exist_ok=True)
CATS = ["Road signs in South Korea", "Bus lanes in South Korea", "Speed limit road signs in South Korea",
        "Overhead road signs in South Korea", "Traffic signals in South Korea", "Mandatory road signs in South Korea",
        "Pedestrian-related road signs in South Korea"]
PER_CAT = 8
API = "https://commons.wikimedia.org/w/api.php"
S = requests.Session(); S.headers["User-Agent"] = "course-project-research/0.1"

def get(url, **kw):
    """429(rate limit) 시 Retry-After만큼 기다렸다가 재시도"""
    for i in range(6):
        r = S.get(url, **kw)
        if r.status_code != 429:
            r.raise_for_status(); return r
        time.sleep(max(int(r.headers.get("retry-after", 1)), 2 ** i))
    r.raise_for_status()

meta = []
for cat in CATS:
    r = get(API, params=dict(action="query", generator="categorymembers", gcmtitle="Category:" + cat, gcmtype="file",
                               gcmlimit=200, prop="imageinfo", iiprop="url|extmetadata|mime", iiurlwidth=1024, format="json")).json()
    pages = sorted(r.get("query", {}).get("pages", {}).values(), key=lambda p: p["title"])
    n = 0
    for p in pages:
        ii = p["imageinfo"][0]
        if ii["mime"] not in ("image/jpeg", "image/png"):  # SVG 도식 제외 → 실사진만
            continue
        em = ii.get("extmetadata", {})
        fn = re.sub(r"[^\w.-]", "_", p["title"][5:])[:80]
        dst = OUT / (Path(fn).stem + ".jpg")
        if not dst.exists():
            img = Image.open(io.BytesIO(get(ii.get("thumburl", ii["url"])).content)).convert("RGB")
            img.save(dst, quality=90); time.sleep(1.0)
        meta.append(dict(file=dst.name, category=cat, source=ii["descriptionurl"],
                         license=em.get("LicenseShortName", {}).get("value"),
                         author=re.sub("<[^>]+>", "", em.get("Artist", {}).get("value", ""))))
        n += 1
        if n >= PER_CAT: break
    print(cat, n); time.sleep(2)
json.dump(meta, open(OUT / "meta.json", "w"), ensure_ascii=False, indent=1)
print("total", len(meta))
