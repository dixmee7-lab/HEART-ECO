# 2026-11-03 리뷰 대응 점검. 캐시만 사용(재학습 없음). 결과: _results/v7_review2.json
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from v7_common import load, choose_cutoff, evaluate, CACHE, RES, L, W, C_HIGH, MIN_N

X, y, low, names, clean = load()
MODELS = ["LR", "XGBoost", "CatBoost", "RF", "EBM", "TabPFN", "TabICL"]
def cache(m, shuffle=False):
    d = np.load(os.path.join(CACHE, f"{m}{'_shuffle' if shuffle else ''}.npz"), allow_pickle=True)
    return [[np.array(a, dtype=float if k < 2 else int) for a in d[n]] for k, n in enumerate(("oof", "test", "itr", "ite"))]

def exact_cutoff(p, yy, L_=L, w=W, c=C_HIGH, min_n=MIN_N):
    """모든 고유 확률 경계와 전원 배제를 후보로 하는 정확한 최소화."""
    o = np.argsort(p, kind="stable"); ps, cum, n = p[o], np.cumsum(yy[o]), len(p)
    best_t, best_c = -np.inf, (c + w) * n
    firsts = np.r_[0, np.flatnonzero(np.diff(ps) > 0) + 1]
    for t, k in [(ps[k], k) for k in firsts] + [(np.inf, n)]:
        if k >= min_n:
            cost = L_ * (cum[k - 1] if k else 0) + (c + w) * (n - k)
            if cost < best_c:
                best_c, best_t = cost, t
    return best_t

out = {"정확컷오프": {}}
mean = lambda rows, k: float(np.mean([r[k] for r in rows if r[k] is not None]))
for m in MODELS:
    O, T, I, E = cache(m); a, b = [], []
    for s in range(30):
        a.append(evaluate(T[s], y[E[s]], choose_cutoff(O[s], y[I[s]])))
        b.append(evaluate(T[s], y[E[s]], exact_cutoff(O[s], y[I[s]])))
    out["정확컷오프"][m] = {"바뀐분할": sum(x["n_ro"] != z["n_ro"] for x, z in zip(a, b)),
                       "순절감": [mean(a, "net"), mean(b, "net")], "NPV": [100 * mean(a, "npv"), 100 * mean(b, "npv")]}

# RF 위음성: 반복 건수와 고유 환자
O, T, I, E = cache("RF"); fn = []
for s in range(30):
    t = choose_cutoff(O[s], y[I[s]]); fn += list(E[s][(T[s] < t) & (y[E[s]] == 1)])
out["RF_위음성"] = {"건수": len(fn), "고유환자": len(set(fn))}

# 왜곡한 확률의 재보정 (RF)
T_BE = (C_HIGH + W) / L
lg = lambda p: (lambda q: np.log(q / (1 - q)))(np.clip(p, 1e-6, 1 - 1e-6))
mk = lambda a, s: (lambda p: 1 / (1 + np.exp(-(a * lg(p) + s))))
out["왜곡후_재보정"] = {}
for k, (a, s) in {"원본": (1, 0), "s=-1": (1, -1), "s=-0.5": (1, -.5), "s=+0.5": (1, .5), "s=+1": (1, 1), "a=2": (2, 0), "a=0.5": (.5, 0)}.items():
    f, pl, iso = mk(a, s), [], []
    for i in range(30):
        o, t, yt, ye = f(O[i]), f(T[i]), y[I[i]], y[E[i]]
        pl.append(evaluate(LogisticRegression(C=1e6).fit(lg(o)[:, None], yt).predict_proba(lg(t)[:, None])[:, 1], ye, T_BE))
        iso.append(evaluate(IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(o, yt).predict(t), ye, T_BE))
    out["왜곡후_재보정"][k] = {"Platt": mean(pl, "net"), "isotonic": mean(iso, "net")}

# 컷오프 라벨까지 섞은 셔플
out["셔플_컷오프포함"] = {}
for m in ("LR", "RF"):
    O, T, I, E = cache(m, True); z = 0
    for s in range(30):
        z += evaluate(T[s], y[E[s]], choose_cutoff(O[s], np.random.RandomState(s).permutation(y[I[s]])))["n_ro"] == 0
    out["셔플_컷오프포함"][m] = int(z)

json.dump(out, open(os.path.join(RES, "v7_review2.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
