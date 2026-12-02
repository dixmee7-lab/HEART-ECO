# 2026-11-14 재심사 대응 (저장된 예측값만 사용, 재학습 없음). 결과: _results/v7_review4.json
#  1) 30개 분할에서 실제로 고른 컷오프 λ*의 분포  2) 평가 예측값의 보정 기울기·절편(분할별 로지스틱 보정 회귀의 평균)
#  3) 1인당 순절감액의 구성(조영술 수가 회피 + 위해비용 회피 − 위음성 손실)
import os, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from v7_common import load, choose_cutoff, evaluate, MODELS7, load_cache, L, W, C_HIGH, RES

X, y, low, names, clean = load()
lg = lambda p: (lambda q: np.log(q / (1 - q)))(np.clip(p, 1e-6, 1 - 1e-6))
out = {"손익분기_이론값": (C_HIGH + W) / L, "모형": {}}
for m in MODELS7:
    oof, test, itr, ite = load_cache(m); cuts, slopes, ints, avoid_c, avoid_w, loss = [], [], [], [], [], []
    for s in range(30):
        t = choose_cutoff(oof[s], y[itr[s]]); cuts.append(t); yt = y[ite[s]]; p = test[s]
        cal = LogisticRegression(C=1e6).fit(lg(p)[:, None], yt); slopes.append(cal.coef_[0, 0]); ints.append(cal.intercept_[0])
        e = evaluate(p, yt, t); n = len(yt)
        avoid_c.append(e["n_ro"] * C_HIGH / n); avoid_w.append(e["n_ro"] * W / n); loss.append(e["fn"] * L / n)
    c = np.array(cuts)
    out["모형"][m] = {"컷오프_중앙값": float(np.median(c)), "컷오프_최소": float(c.min()), "컷오프_최대": float(c.max()),
                     "보정기울기_평균": float(np.mean(slopes)), "보정절편_평균": float(np.mean(ints)),
                     "수가회피": float(np.mean(avoid_c)), "위해비용회피": float(np.mean(avoid_w)), "위음성손실": float(np.mean(loss))}
json.dump(out, open(os.path.join(RES, "v7_review4.json"), "w"), ensure_ascii=False, indent=1)
print(f"이론값 {out['손익분기_이론값']:.4f}")
for m, v in out["모형"].items():
    print(m, {k: round(x, 3) for k, x in v.items()})
