"""신호등 크롭 → 좌회전 화살표 유무 분류기 (CPU, 별도 venv: ~/.cache/kdrive-cv).
① HSV 열 프로파일 + 로지스틱 회귀, ② 작은 CNN(증강, 시드 3개).
epoch·임계값은 valid로만 고르고 test(이미지 145장, arrow_rule.py와 같은 신호등)에서 보고한다.
입력: outputs/light_crops.npz (scripts/light_crops.py) / 출력: outputs/arrow_clf.json, outputs/arrow_cnn.pt
사용: ~/.cache/kdrive-cv/bin/python scripts/arrow_clf.py
"""
import json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import rgb_to_hsv
from arrow_clf_net import Net

torch.set_num_threads(4)
d = np.load("outputs/light_crops.npz")
X, Y, S = d["x"], d["arrow"].astype(int), d["split"]
tr, va, te = S == "train", S == "valid", S == "test"


def report(name, p, thr):
    y = Y[te]; pr = p >= thr
    tp, fp = int((pr & (y == 1)).sum()), int((pr & (y == 0)).sum()); pos, neg = int(y.sum()), int((y == 0).sum())
    print(f"{name}: 재현율 {tp}/{pos} ({tp/pos:.0%}), 정밀도 {tp}/{tp+fp} ({tp/max(1,tp+fp):.0%}), 오탐 {fp}/{neg}")
    return dict(recall=tp / pos, precision=tp / max(1, tp + fp), tp=tp, fp=fp, pos=pos, neg=neg)


def pick_thr(p, y):  # valid F1 최대 임계값
    best = (0, 0.5)
    for t in np.linspace(0.05, 0.95, 19):
        pr = p >= t; tp = (pr & (y == 1)).sum(); f1 = 2 * tp / max(1, pr.sum() + y.sum())
        if f1 > best[0]: best = (f1, t)
    return best[1]


# ① HSV 열 프로파일 + 로지스틱 회귀
def prof(x):
    hsv = rgb_to_hsv(x / 255.0); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (s > 0.3) & (v > 0.45)
    g = (lit & (h > 0.33) & (h < 0.56)).mean(1); r = (lit & ((h < 0.05) | (h > 0.92))).mean(1)
    y_ = (lit & (h >= 0.05) & (h < 0.17)).mean(1)
    return np.concatenate([g, r, y_, v.mean(1)], 1)  # (N, 4*96)


P = prof(X); sc = StandardScaler().fit(P[tr])
lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit(sc.transform(P[tr]), Y[tr])
p_va, p_te = lr.predict_proba(sc.transform(P[va]))[:, 1], lr.predict_proba(sc.transform(P[te]))[:, 1]
res = {"logreg": report("① HSV 프로파일 + 로지스틱", p_te, t := pick_thr(p_va, Y[va])) | {"thr": float(t)}}
res["logreg"]["pred"] = (p_te >= t).tolist()


# ② 작은 CNN
def aug(x):  # 밝기·대비, 좌우 이동(수평 뒤집기는 화살표 방향을 바꾸므로 쓰지 않음)
    b = x.shape[0]
    x = x * (0.6 + 0.8 * torch.rand(b, 1, 1, 1)) + 0.15 * (torch.rand(b, 1, 1, 1) - 0.5)
    sh = int(torch.randint(-6, 7, (1,))); x = torch.roll(x, sh, 3)
    return x.clamp(0, 1)


T = torch.tensor(X).permute(0, 3, 1, 2).float() / 255; Yt = torch.tensor(Y).float()
cnn_runs = []
for seed in (0, 1, 2):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    idx = np.where(tr)[0]; w = torch.tensor((Y[tr] == 0).sum() / Y[tr].sum())
    best = (-1, None, None)
    for ep in range(30):
        net.train(); np.random.shuffle(idx)
        for k in range(0, len(idx), 64):
            bi = idx[k:k + 64]; loss = F.binary_cross_entropy_with_logits(net(aug(T[bi])), Yt[bi], pos_weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): pv = torch.sigmoid(net(T[va])).numpy()
        thr = pick_thr(pv, Y[va]); pr = pv >= thr; tp = (pr & (Y[va] == 1)).sum(); f1 = 2 * tp / max(1, pr.sum() + Y[va].sum())
        if f1 > best[0]: best = (f1, {k_: v.clone() for k_, v in net.state_dict().items()}, thr, ep)
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad(): pt = torch.sigmoid(net(T[te])).numpy()
    r = report(f"② CNN seed{seed} (valid F1 {best[0]:.2f}, epoch {best[3]})", pt, best[2]); r["thr"] = float(best[2]); r["pred"] = (pt >= best[2]).tolist()
    cnn_runs.append(r)
    if seed == 0: torch.save(best[1], "outputs/arrow_cnn.pt")
print(f"CNN 3시드 평균: 재현율 {np.mean([r['recall'] for r in cnn_runs]):.0%}, 정밀도 {np.mean([r['precision'] for r in cnn_runs]):.0%}")
res["cnn"] = cnn_runs
res["test_img"] = d["img"][te].tolist(); res["test_state"] = d["state"][te].tolist()
json.dump(res, open("outputs/arrow_clf.json", "w"), ensure_ascii=False, indent=1)
for name, pred in [("logreg", res["logreg"]["pred"]), ("cnn seed0", cnn_runs[0]["pred"])]:
    st = np.array(res["test_state"]); pr = np.array(pred)
    print(name, {k: f"{int(pr[st == k].sum())}/{int((st == k).sum())}" for k in ("green+left", "red+left", "green", "red", "yellow")})
