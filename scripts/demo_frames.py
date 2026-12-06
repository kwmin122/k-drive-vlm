"""데모 영상용 프레임 생성: 저장된 평가 결과(eval_qa.py 출력)로 이미지 + 질문 + 모델별 답 + 정답을 그린다(재추론 없음).
사용: python scripts/demo_frames.py outputs/demo_frames 기본=outputs/eval_v2test_zeroshot.json LoRA=outputs/eval_v2test_lora_v2.json \
        [--per-type 2] [--fail 4] [--seconds 6]
- 유형별로 '기본 모델 오답 → 마지막 모델 정답' 사례 per-type개, 마지막 모델도 틀린 사례 fail개(한계 분석용)를 고른다.
- 프레임 PNG와 ffmpeg 슬라이드쇼 mp4(demo.mp4)를 만든다. AI Hub 이미지는 하단에 출처를 표기한다.
"""
import argparse, json, subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W, H, IMG_H = 1920, 1080, 620
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
f_q, f_a, f_s = (ImageFont.truetype(FONT, s) for s in (38, 31, 24))
GREEN, RED, GRAY = (40, 170, 80), (210, 50, 50), (150, 150, 150)


def wrap(draw, text, font, width):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) > width:
            lines.append(cur); cur = ch
        else:
            cur += ch
    return lines + [cur]


def frame(row_by_model, out, tag):
    first = next(iter(row_by_model.values()))
    im = Image.new("RGB", (W, H), (18, 18, 22)); d = ImageDraw.Draw(im)
    pic = Image.open(first["image"]).convert("RGB")
    sc = min(W / pic.width, IMG_H / pic.height); pic = pic.resize((round(pic.width * sc), round(pic.height * sc)), Image.LANCZOS)
    im.paste(pic, ((W - pic.width) // 2, 0))
    d.rectangle((0, 0, d.textlength(tag, font=f_a) + 40, 56), fill=(0, 0, 0)); d.text((20, 10), tag, font=f_a, fill=(255, 220, 80))
    y = IMG_H + 16
    d.text((40, y), "Q. " + first["q"], font=f_q, fill=(255, 255, 255)); y += 58
    for name, r in row_by_model.items():
        mark, col = ("O", GREEN) if r["ok"] else ("X", RED)
        lines = wrap(d, f"{name}: {r['pred']}", f_a, W - 140)
        if len(lines) > 2: lines = [lines[0], lines[1][:-1] + "…"]
        d.text((40, y), mark, font=f_a, fill=col)
        for ln in lines: d.text((90, y), ln, font=f_a, fill=col); y += 42
        y += 6
    d.text((90, y), "정답: " + first["gt"], font=f_a, fill=(230, 230, 230))
    src = "출처: 한국지능정보사회진흥원(NIA) AI Hub 「신호등-도로표지판 인지 영상(수도권)」" if first["meta"]["source"] == "aihub" \
        else "Mapillary (CC BY-SA 4.0)"
    d.text((W - 40 - d.textlength(src, font=f_s), H - 40), src, font=f_s, fill=GRAY)
    im.save(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("evals", nargs="+")
    ap.add_argument("--per-type", type=int, default=2); ap.add_argument("--fail", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=6); a = ap.parse_args()
    models = [e.split("=", 1) for e in a.evals]
    rows = {n: json.load(open(p))["rows"] for n, p in models}
    names = [n for n, _ in models]; base, last = names[0], names[-1]
    n_rows = len(rows[base])
    good, bad, seen = [], [], {}
    for i in range(n_rows):
        q = rows[base][i]["meta"]["qtype"]
        if not rows[base][i]["ok"] and rows[last][i]["ok"] and seen.get(q, 0) < a.per_type:
            good.append(i); seen[q] = seen.get(q, 0) + 1
    # 한계 사례: 화살표 관련(신호등 화살표, 좌회전 '가능') 오답 우선, qtype당 1개
    arrow = lambda m: "화살표" in m["key"] or (m["qtype"] == "turn_left" and m["key"] == "가능")
    cand = sorted((i for i in range(n_rows) if not rows[last][i]["ok"]), key=lambda i: not arrow(rows[last][i]["meta"]))
    used = set()
    for i in cand:
        m = rows[last][i]["meta"]; k = (m["qtype"], arrow(m))
        if k not in used and len(bad) < a.fail: bad.append(i); used.add(k)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.png"): f.unlink()
    for k, i in enumerate(good + bad):
        frame({n: rows[n][i] for n in names}, out / f"{k:03d}.png", "개선 사례" if i in good else "한계 사례")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"1/{a.seconds}", "-i", str(out / "%03d.png"),
                    "-c:v", "libx264", "-r", "30", "-pix_fmt", "yuv420p", str(out / "demo.mp4")], check=True)
    print(f"성공 사례 {len(good)} + 한계 사례 {len(bad)} → {out / 'demo.mp4'}")


if __name__ == "__main__":
    main()
