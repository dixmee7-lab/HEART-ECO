# 심사 대응 추가 분석 (2026-10-14). 결과: _results/v7_review.json
#  1) Nadeau-Bengio 보정 95% CI: 모델별 순절감액·NPV, RF 대비 차이        (캐시 사용, 7개 모델)
#  2) 놓친 환자의 질환 정도(num 1~4) 분포                                  (캐시 사용, 7개 모델)
#  3) 재보정(Platt·isotonic) 후 손익분기 임계값                            (캐시 사용, 7개 모델)
#  4) 결측 민감도 A~D                                                      (표준 5개 모델 재학습)
#  5) 기관별 외부 검증: 3개 기관으로 컷오프 선택 → 나머지 1개 기관에 적용   (표준 5개 모델 재학습)
# 실행: python3 v7_review.py
import os, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from v7_common import (load, split, make_models, choose_cutoff, evaluate, summarize, load_cache, MODELS7,
                       C_HIGH, W, L, N_SEEDS, KFOLD, RES, ROOT, TEST_SIZE)
from src.preprocessing import clean_medical_noise, build_features

T_BE = (C_HIGH + W) / L
X, y, low_cols, names, clean = load()
cache = {m: load_cache(m) for m in MODELS7}
out = {}


# ---------- 1) Nadeau-Bengio 보정 CI ----------
def nb_ci(v, n_tr, n_te):
    v = np.asarray(v, float); J = len(v)
    se = np.sqrt((1 / J + n_te / n_tr) * v.var(ddof=1))
    h = stats.t.ppf(0.975, J - 1) * se
    return [round(v.mean(), 2), round(v.mean() - h, 2), round(v.mean() + h, 2)]


rows = {}
for m in MODELS7:
    oof, test, itr, ite = cache[m]
    rows[m] = [evaluate(test[s], y[ite[s]], choose_cutoff(oof[s], y[itr[s]])) for s in range(N_SEEDS)]
n_tr, n_te = len(cache["LR"][2][0]), len(cache["LR"][3][0])
out["CI"] = {m: {"순절감액": nb_ci([r["net"] for r in rows[m]], n_tr, n_te),
                 "NPV(%)": nb_ci([100 * r["npv"] for r in rows[m]], n_tr, n_te),
                 "배제율(%)": nb_ci([100 * r["rr"] for r in rows[m]], n_tr, n_te)} for m in MODELS7}
out["CI_RF대비차이"] = {m: nb_ci([a["net"] - b["net"] for a, b in zip(rows[m], rows["RF"])], n_tr, n_te) for m in MODELS7 if m != "RF"}
rows_L = {m: [evaluate(cache[m][1][s], y[cache[m][3][s]], choose_cutoff(cache[m][0][s], y[cache[m][2][s]], L, 0.0)) for s in range(N_SEEDS)] for m in MODELS7}
out["CI_w효과"] = {m: nb_ci([a["net"] - b["net"] for a, b in zip(rows[m], rows_L[m])], n_tr, n_te) for m in MODELS7}  # L+w 대비 L만
out["CI_보정배율"] = round(float(np.sqrt((1 / N_SEEDS + n_te / n_tr) / (1 / N_SEEDS))), 2)

# ---------- 2) 놓친 환자의 질환 정도 ----------
num = clean["num"].values
sev = {}
for m in MODELS7:
    oof, test, itr, ite = cache[m]
    fn_num, dis_num = [], []
    for s in range(N_SEEDS):
        t = choose_cutoff(oof[s], y[itr[s]]); nn = num[ite[s]]
        fn_num += list(nn[(test[s] < t) & (nn > 0)]); dis_num += list(nn[nn > 0])
    sev[m] = {"놓친환자_num분포(%)": {k: round(100 * np.mean(np.array(fn_num) == k), 1) for k in (1, 2, 3, 4)},
              "놓친환자_수(30분할합)": len(fn_num)}
    sev["전체환자_num분포(%)"] = {k: round(100 * np.mean(np.array(dis_num) == k), 1) for k in (1, 2, 3, 4)}
out["중증도"] = sev

# ---------- 3) 재보정 후 손익분기 임계값 ----------
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
recal = {}
for m in MODELS7:
    oof, test, itr, ite = cache[m]; pl, iso = [], []
    for s in range(N_SEEDS):
        yt = y[itr[s]]
        lr = LogisticRegression(C=1e6).fit(logit(oof[s])[:, None], yt)
        pl.append(evaluate(lr.predict_proba(logit(test[s])[:, None])[:, 1], y[ite[s]], T_BE))
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof[s], yt)
        iso.append(evaluate(ir.predict(test[s]), y[ite[s]], T_BE))
    recal[m] = {"Platt": summarize(pl), "isotonic": summarize(iso)}
out["재보정_손익분기"] = recal
print("1~3 done", flush=True)
import sys
if "--cache-only" in sys.argv:
    old = json.load(open(os.path.join(RES, "v7_review.json")))
    old.update(out); json.dump(old, open(os.path.join(RES, "v7_review.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print("DONE cache-only"); sys.exit()

# ---------- 공통: 표준 5개 모델 재학습 파이프라인 ----------
raw = pd.read_csv(os.path.join(ROOT, "data/heart_disease_uci.csv"))
MODELS5 = make_models("classic")


def prep(cols, sites=None):
    d = raw[raw[cols].notna().all(axis=1)]
    if sites is not None:
        d = d[d["dataset"].isin(sites)]
    d = d.reset_index(drop=True)
    site = d["dataset"].values
    c = clean_medical_noise(d)
    Xa, ya = build_features(c)
    keep = [k for k in Xa.columns if any(k == v or k.startswith(v + "_") for v in cols)]
    return Xa[keep].astype(float), ya.values, site, c


def fit_predict(ctor, seed, Xtr, ytr, Xte):
    sc = MinMaxScaler().fit(Xtr); A, B = sc.transform(Xtr), sc.transform(Xte)
    oof = np.zeros(len(ytr))
    for tr, va in StratifiedKFold(n_splits=KFOLD, shuffle=True, random_state=seed).split(A, ytr):
        oof[va] = ctor(seed).fit(A[tr], ytr[tr]).predict_proba(A[va])[:, 1]
    return oof, ctor(seed).fit(A, ytr).predict_proba(B)[:, 1]


# ---------- 4) 결측 민감도 ----------
BASE = ["age", "sex", "cp", "trestbps", "fbs", "restecg"]
NO_FBS = [c for c in BASE if c != "fbs"]
NO_FBS_BP = [c for c in NO_FBS if c != "trestbps"]
NOSW = ["Cleveland", "Hungary", "VA Long Beach"]
designs = {"A: 기존 771명, 공복혈당 제외": (NO_FBS, BASE, None),
           "A2: 기존 대상에서 스위스 제외, 공복혈당 제외": (NO_FBS, BASE, NOSW),
           "B: 공복혈당 제외로 늘린 대상, 스위스 제외": (NO_FBS, NO_FBS, NOSW),
           "C: 공복혈당 제외로 늘린 대상, 전체": (NO_FBS, NO_FBS, None),
           "D: 공복혈당·혈압 제외로 늘린 대상, 스위스 제외": (NO_FBS_BP, NO_FBS_BP, NOSW)}
miss = {}
for dn, (feat, comp, sites) in designs.items():
    Xa, ya, site, _ = prep(comp, sites)
    Xa = Xa[[k for k in Xa.columns if any(k == v or k.startswith(v + "_") for v in feat)]]
    miss[dn] = {"n": int(len(ya)), "유병률(%)": round(100 * ya.mean(), 1), "결과": {}}
    for mn, ctor in MODELS5.items():
        rs = []
        for s in range(N_SEEDS):
            itr, ite = split(ya, s)
            oof, pt = fit_predict(ctor, s, Xa.iloc[itr].values, ya[itr], Xa.iloc[ite].values)
            rs.append(evaluate(pt, ya[ite], choose_cutoff(oof, ya[itr])))
        miss[dn]["결과"][mn] = summarize(rs)
    print(dn, "done", flush=True)
out["결측민감도"] = miss

# ---------- 5) 기관별 외부 검증 ----------
Xa, ya, site, _ = prep(BASE)
loso = {}
for hold in NOSW:
    tr, te = site != hold, site == hold
    loso[hold] = {"n": int(te.sum()), "유병률(%)": round(100 * ya[te].mean(), 1),
                  "학습_유병률(%)": round(100 * ya[tr].mean(), 1), "결과": {}}
    for mn, ctor in MODELS5.items():
        oof, pt = fit_predict(ctor, 0, Xa[tr].values, ya[tr], Xa[te].values)
        t = choose_cutoff(oof, ya[tr])
        yt = ya[te]; rng_ = np.random.RandomState(0); bnet, bnpv = [], []
        for _ in range(2000):  # 시험 기관 환자 부트스트랩 (컷오프는 고정)
            ix = rng_.randint(0, len(yt), len(yt)); e = evaluate(pt[ix], yt[ix], t)
            bnet.append(e["net"])
            if e["npv"] is not None: bnpv.append(e["npv"])
        loso[hold]["결과"][mn] = {"컷오프": round(float(t), 4), "AUC": round(roc_auc_score(yt, pt), 3),
                                 "비용기반": evaluate(pt, yt, t), "손익분기": evaluate(pt, yt, T_BE),
                                 "비용기반_순절감_CI": [round(float(np.percentile(bnet, q)), 1) for q in (2.5, 97.5)],
                                 "비용기반_NPV_CI": [round(100 * float(np.percentile(bnpv, q)), 1) for q in (2.5, 97.5)] if len(bnpv) > 100 else None,
                                 "부트스트랩_배제0명(%)": round(100 * (1 - len(bnpv) / 2000), 1)}
    print(hold, "done", flush=True)
out["기관별외부검증"] = loso

json.dump(out, open(os.path.join(RES, "v7_review.json"), "w"), ensure_ascii=False, indent=1, default=float)
print("DONE")
