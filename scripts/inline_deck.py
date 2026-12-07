"""발표 덱을 HTML 파일 하나로 묶는다: 사진·글꼴·영상을 data URI로 넣어 폴더 없이도 열리게 한다.
AI Hub 사진이 들어가므로 결과물은 git에 올리지 않는다(zip·제출용).
사용: python scripts/inline_deck.py  → docs/presentation/K-Drive_slides.html
"""
import base64, mimetypes, os, re

D = "docs/presentation"
html = open(f"{D}/index.html", encoding="utf-8").read()
MIME = {".woff": "font/woff", ".mp4": "video/mp4"}


def uri(path):
    ext = os.path.splitext(path)[1]
    mt = MIME.get(ext) or mimetypes.guess_type(path)[0]
    return f"data:{mt};base64," + base64.b64encode(open(f"{D}/{path}", "rb").read()).decode()


out = re.sub(r'(src|poster)="((?:img|video|fonts)/[^"]+)"', lambda m: f'{m[1]}="{uri(m[2])}"', html)
out = re.sub(r'url\(((?:fonts)/[^)]+)\)', lambda m: f'url({uri(m[1])})', out)
left = re.findall(r'(?:src|poster)="(?!data:)[^"]+"|url\((?!data:)[^)]+\)', out)
assert not left, left
open(f"{D}/K-Drive_slides.html", "w", encoding="utf-8").write(out)
print(f"{D}/K-Drive_slides.html", round(len(out) / 1e6, 1), "MB")
