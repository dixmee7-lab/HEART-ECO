# ver10 재심사 대응(2026-12-03). 재학습 없음. 결과: _results/v7_review7.json
#  (1) RF 손익분기 판정: 보정 전 원확률·Platt·isotonic, 7개 왜곡 조건의 판정 비교 (부록 A2)
#  (2) 임상규칙 점수를 반올림한 후보가 만들지 못하는 내부 경계 수 (IV 한계)
#  (3) 완전사례 선택 전후의 질환자 수 (II-1)
import os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from v7_common import load, load_cache, evaluate, low_cost_completeness_mask, C_HIGH, W, L, RES, ROOT
from v7_review6 import rules

X, y, low, names, clean = load()
O, T, I, E = load_cache("RF"); T_BE = (C_HIGH + W) / L
lg = lambda p: (lambda q: np.log(q / (1 - q)))(np.clip(p, 1e-6, 1 - 1e-6))
conds = {"원본": (1, 0), "s=-1": (1, -1), "s=-0.5": (1, -.5), "s=+0.5": (1, .5), "s=+1": (1, 1), "a=2": (2, 0), "a=0.5": (.5, 0)}
dec, net = {}, {}
for k, (a, s) in conds.items():
    f = lambda p: 1 / (1 + np.exp(-(a * lg(p) + s)))
    for m in ("보정 전", "Platt", "isotonic"):
        d, n = [], []
        for i in range(30):
            o, t, yt = f(O[i]), f(T[i]), y[I[i]]
            if m == "Platt":
                t = LogisticRegression(C=1e6).fit(lg(o)[:, None], yt).predict_proba(lg(t)[:, None])[:, 1]
            elif m == "isotonic":
                t = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(o, yt).predict(t)
            d.append(t < T_BE); n.append(evaluate(t, y[E[i]], T_BE)["net"])
        dec[k, m], net[k, m] = np.concatenate(d), float(np.mean(n))
out = {"재보정_판정비교": {m: {"순절감_원본": net["원본", m], "보정전_원확률과_다른_판정": int((dec["원본", m] != dec["원본", "보정 전"]).sum()),
                            "같은_보정법_원본조건과_다른_판정": {k: int((dec[k, m] != dec["원본", m]).sum()) for k in conds}}
                       for m in ("보정 전", "Platt", "isotonic")}, "판정수": len(dec["원본", "보정 전"])}
out["반올림_빠진_내부경계"] = {}
for rn, sc in rules.items():
    u = np.unique(sc); got = {int((u < t).sum()) for t in np.unique(np.round(sc, 4))}
    out["반올림_빠진_내부경계"][rn] = {"고유점수": len(u), "올림된_값": int((np.round(u, 4) > u).sum()), "빠진_경계": len(set(range(1, len(u))) - got)}
df = pd.read_csv(os.path.join(ROOT, "data/heart_disease_uci.csv")); mask = low_cost_completeness_mask(df); d = df["num"] > 0
out["대상자흐름"] = {k: {"n": len(v), "질환자": int(v.sum())} for k, v in (("전체", d), ("포함", d[mask]), ("제외", d[~mask]))}
json.dump(out, open(os.path.join(RES, "v7_review7.json"), "w"), ensure_ascii=False, indent=1, allow_nan=False)
print(json.dumps(out, ensure_ascii=False))
assert all(v == 0 for m in ("Platt", "isotonic") for v in out["재보정_판정비교"][m]["같은_보정법_원본조건과_다른_판정"].values())
