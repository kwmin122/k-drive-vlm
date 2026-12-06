"""규칙 기반 좌회전 화살표 판별 실험(VLM 없음, CPU만 사용).
라벨 bbox로 가장 큰 차량 신호등을 원본 해상도로 잘라 HSV로 켜진 녹색·적색 픽셀을 찾는다.
  적색과 녹색이 함께 켜짐 → 화살표(적색+화살표)
  녹색이 신호등 가로폭의 lo~hi 비율을 차지 → 화살표(녹색 원 + 화살표가 나란히 켜짐)
처음 시도한 '녹색 덩어리 2개' 규칙은 두 불빛이 붙어 한 덩어리가 되는 경우가 많아 train F1 0.57에 그쳤다(#25).
임계값은 train 이미지로 고르고, test 이미지에서만 성능을 보고한다.
bbox는 라벨 값(oracle)이다. 실제 주행에서는 신호등 검출기가 따로 필요하다.
사용: python scripts/arrow_rule.py
"""
import colorsys, hashlib, json, os, sys
from collections import Counter
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import build_qa as b

src = {}
for sp in ("train", "test"):
    for l in open(f"data/processed/kdrive_{sp}.jsonl"):
        o = json.loads(l)["images"][0]; src[hashlib.md5(o.encode()).hexdigest()[:16]] = o
lbl = {}
for ld, idir, _ in b.AIHUB_SRC:
    for f in os.listdir(ld): lbl[os.path.join(idir, f[:-5] + ".jpg")] = os.path.join(ld, f)


def light_of(img):
    orig = src.get(os.path.basename(img)[:-4])
    if not orig or orig not in lbl: return None
    anns = json.load(open(lbl[orig]))["annotation"]
    cars = [x for x in anns if x["class"] == "traffic_light" and x.get("type") == "car"]
    if not cars: return None
    big = max(cars, key=lambda x: x["box"][2] - x["box"][0])
    st = b.light_state(big["attribute"][0])
    return (orig, big["box"], st) if st else None


def feat(orig, box):
    x0,y0,x1,y1 = box
    a = np.asarray(Image.open(orig).convert("RGB").crop((x0,y0,x1,y1)), dtype=np.float32)/255
    mx, mn = a.max(2), a.min(2); s = np.where(mx>0,(mx-mn)/np.maximum(mx,1e-6),0)
    h = np.vectorize(lambda r,g,b: colorsys.rgb_to_hsv(r,g,b)[0])(a[...,0],a[...,1],a[...,2])
    lit=(s>0.3)&(mx>0.45)
    green = lit&(h>0.33)&(h<0.56); red = lit&((h<0.05)|(h>0.92))
    col = green.mean(0); on = np.where(col > 0.08)[0]
    span = (on.max()-on.min()+1)/green.shape[1] if len(on) else 0
    return dict(span=span, red=red.mean(), green=green.mean(), asp=(x1-x0)/(y1-y0))
def coll(p):
    out,seen=[],set()
    for l in open(p):
        r=json.loads(l)
        if r["meta"]["source"]!="aihub" or r["meta"]["qtype"] not in ("light_state","turn_left"): continue
        img=r["images"][0]
        if img in seen: continue
        seen.add(img); li=light_of(img)
        if li: out.append(dict(img=img, state=li[2], arrow="left" in li[2], **feat(li[0],li[1])))
    return out
def pred(x, lo, hi, asp, rmin):
    return (x["red"]>=rmin and x["green"]>=0.01) or (lo<=x["span"]<=hi and x["asp"]>=asp and x["red"]<rmin)
if __name__ == "__main__":
    tr=coll("data/train_ds_v2/train.jsonl"); te=coll("data/train_ds_v2/test.jsonl")
    def metr(d, *p):
        P=[pred(x,*p) for x in d]; tp=sum(a and x["arrow"] for a,x in zip(P,d)); fp=sum(a and not x["arrow"] for a,x in zip(P,d)); pos=sum(x["arrow"] for x in d)
        return tp,fp,pos,len(d)
    best=None
    for lo in np.arange(0.2,0.45,0.03):
      for hi in (0.55,0.65,0.75,0.85):
        for asp in (0,3.0,3.3):
          for rmin in (0.01,0.02,0.04):
            tp,fp,pos,n=metr(tr,lo,hi,asp,rmin); f1=2*tp/(2*tp+fp+(pos-tp))
            if not best or f1>best[0]: best=(f1,lo,hi,asp,rmin)
    print("train 최적", [round(float(v),3) for v in best])
    tp,fp,pos,n=metr(te,*best[1:])
    print(f"test: 재현율 {tp}/{pos}={tp/pos:.0%}, 정밀도 {tp}/{tp+fp}={tp/max(1,tp+fp):.0%}, 오탐 {fp}/{n-pos}")
    for k in ("green+left","red+left","green","red","yellow"):
        g=[x for x in te if x["state"]==k]; print(" ",k,len(g),"→ 화살표",sum(pred(x,*best[1:]) for x in g))
    json.dump(dict(params=[float(v) for v in best[1:]], test=[dict(x, pred=pred(x,*best[1:])) for x in te]), open("outputs/arrow_rule.json","w"), ensure_ascii=False, indent=1, default=float)
