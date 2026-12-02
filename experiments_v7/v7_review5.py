# 투고 전 심사 대응(2026-11-24). 저장된 예측값만 사용, 재학습 없음. 결과: _results/v7_review5.json
#  0) 비용 해석: L 구성값 재계산, L=$2,220·$4,870에서 전원 생략 비교값(평가 분할 분모, 전체 771명 분모)
#  1) 같은 30개 분할에서 "학습 컷오프 순절감 − 손익분기 임계값 순절감" 평균과 Nadeau-Bengio 보정 95% CI (7개 모형)
#  2) 임상규칙(Genders 순위 점수, DF·CASS 결합표, 위험인자 개수)을 전체 771명 / 유증상 30~69세 354명 / 무증상 403명에서 평가
#     ① 전체에서 고른 컷오프를 하위집단 평가 환자에 적용  ② 하위집단 안에서 30회 층화분할 후 컷오프 재선택
# 실행: python v7_review5.py
import os, sys, json
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from v7_common import (load, choose_cutoff, evaluate, summarize, load_cache, MODELS7, C_HIGH, W, L,
                       N_SEEDS, TEST_SIZE, RES, ROOT, NPV_TARGET)

sys.path.insert(0, os.path.join(ROOT, "experiments"))
from BASELINE_diamond_forrester import diamond_forrester_prob, age_to_bin
from BASELINE_risk_factor_count import risk_points

X, y, low, names, clean = load()
cache = {m: load_cache(m) for m in MODELS7}
T_BE = (C_HIGH + W) / L
out = {}


def nb_ci(v, n_tr, n_te):  # v7_review.py와 같은 식
    v = np.asarray(v, float); J = len(v)
    se = np.sqrt((1 / J + n_te / n_tr) * v.var(ddof=1))
    h = stats.t.ppf(0.975, J - 1) * se
    return [round(v.mean(), 2), round(v.mean() - h, 2), round(v.mean() + h, 2)]


# ---------- 0) 비용 해석 ----------
q = 1 - (1 - 0.0118) ** 5
cpi = 333.2 / 232.957
n_te = len(cache["LR"][3][0]); n_tr = len(cache["LR"][2][0])
d_te = sorted({int(y[cache["LR"][3][s]].sum()) for s in range(N_SEEDS)})
out["비용해석"] = {
    "5년_사건확률": round(q, 6),
    "L_기본(사건후5년,1986추정)": round(L, 2),
    "L_사건후1년(최근비용)": round(q * (18931 + 8037) * cpi, 2),
    "L_사건후5년(1년비용 반복 가정)": round(q * (18931 + 5 * 8037) * cpi, 2),
    "평가분할_n": n_te, "평가분할_질환자": d_te, "전체_n": len(y), "전체_질환자": int(y.sum()),
    "전원생략_비교값": {str(Lv): {"평가분할분모": round(C_HIGH + W - Lv * d_te[0] / n_te, 2),
                                "전체771명분모": round(C_HIGH + W - Lv * y.sum() / len(y), 2)} for Lv in (2220, 4870)},
}

# ---------- 1) 학습 컷오프 − 손익분기 임계값 (같은 분할 짝 비교) ----------
out["짝비교_학습컷오프-손익분기"] = {"손익분기_t": round(T_BE, 4), "n_tr": n_tr, "n_te": n_te}
for m in MODELS7:
    oof, test, itr, ite = cache[m]
    d = [evaluate(test[s], y[ite[s]], choose_cutoff(oof[s], y[itr[s]]))["net"] - evaluate(test[s], y[ite[s]], T_BE)["net"]
         for s in range(N_SEEDS)]
    out["짝비교_학습컷오프-손익분기"][m] = dict(zip(["평균차", "CI하한", "CI상한"], nb_ci(d, n_tr, n_te)))


# ---------- 2) 임상규칙 하위집단 ----------
def genders_basic(r):  # v7_analyze.py와 같은 순위 점수
    cp = {"typical angina": np.log(7.21), "atypical angina": np.log(1.93)}.get(r["cp"], 0.0)
    return np.log(1.89) * r["age"] / 10 + np.log(3.89) * (r["sex"] == "Male") + cp


rules = {"Genders 순위 점수": clean.apply(genders_basic, axis=1).values.astype(float),
         "DF·CASS 결합표": clean.apply(diamond_forrester_prob, axis=1).values.astype(float),
         "위험인자 개수": clean.apply(risk_points, axis=1).values.astype(float)}
asym = (clean["cp"] == "asymptomatic").values
groups = {"전체 771명": np.ones(len(y), bool),
          "유증상 30~69세": (~asym) & clean["age"].between(30, 69).values,
          "무증상": asym}
_, _, itr0, ite0 = cache["LR"]  # v7_analyze.py 임상규칙과 같은 분할


def summ(rows):
    s = summarize(rows)
    s["평균_평가분모"] = round(float(np.mean([r["n"] for r in rows])), 2)
    s["평균_평가질환자"] = round(float(np.mean([r["dis"] for r in rows])), 2)
    s["생략있는분할"] = N_SEEDS - s["배제0명_시드"]
    return s


def ev(sc, idx, t):
    r = evaluate(sc[idx], y[idx], t); r["n"], r["dis"] = len(idx), int(y[idx].sum()); return r


out["임상규칙_하위집단"] = {"설명": {"①": "전체 771명의 학습 분할에서 고른 컷오프를 평가 분할 중 해당 하위집단 환자에 적용(분모=평가 분할 내 하위집단 인원)",
                                   "②": "하위집단 안에서 train_test_split(test_size=0.3, stratify, random_state=0~29)로 다시 나누고 컷오프 재선택(최소 생략 25명 유지)",
                                   "NPV": "생략이 있는 분할의 NPV 평균"},
                            "연령범위밖": {"30세미만": int((clean.age < 30).sum()), "70세이상": int((clean.age >= 70).sum()),
                                      "30세미만_bin": age_to_bin(29), "70세이상_bin": age_to_bin(70)}}
for gname, mask in groups.items():
    g = {"n": int(mask.sum()), "질환자": int(y[mask].sum()), "질환자비율(%)": round(100 * y[mask].mean(), 2)}
    gidx = np.where(mask)[0]
    for rn, sc in rules.items():
        r1 = [ev(sc, ite0[s][mask[ite0[s]]], choose_cutoff(sc[itr0[s]], y[itr0[s]])) for s in range(N_SEEDS)]
        r2 = []
        for s in range(N_SEEDS):
            tr, te = train_test_split(gidx, test_size=TEST_SIZE, random_state=s, stratify=y[gidx])
            r2.append(ev(sc, te, choose_cutoff(sc[tr], y[tr])))
        g[rn] = {"①전체컷오프": summ(r1), "②하위집단재분할": summ(r2)}
    if gname != "전체 771명":  # 참고: 7개 ML 모형의 ① (전체 학습 컷오프를 하위집단 평가 환자에 적용)
        g["ML①"] = {}
        for m in MODELS7:
            oof, test, itr, ite = cache[m]
            rows = []
            for s in range(N_SEEDS):
                k = mask[ite[s]]; t = choose_cutoff(oof[s], y[itr[s]])
                r = evaluate(test[s][k], y[ite[s]][k], t); r["n"], r["dis"] = int(k.sum()), int(y[ite[s]][k].sum()); rows.append(r)
            g["ML①"][m] = summ(rows)
    out["임상규칙_하위집단"][gname] = g

# ---------- 3) 표주 확인: 콜레스테롤 점수 처리, 심전도 2×3 검정 ----------
import pandas as pd
from scipy.stats import chi2_contingency
from src.preprocessing import low_cost_completeness_mask
raw = pd.read_csv(os.path.join(ROOT, "data/heart_disease_uci.csv"))
raw = raw[low_cost_completeness_mask(raw)].reset_index(drop=True)
na, zero = raw["chol"].isna().values, (raw["chol"] == 0).values
ecg = [[int(((clean.restecg == v) & (y == k)).sum()) for v in ("normal", "st-t abnormality", "lv hypertrophy")] for k in (0, 1)]
out["표주확인"] = {"chol_0값": int(zero.sum()), "chol_결측": int(na.sum()),
                  "결측_대체값": sorted({round(float(v), 4) for v in clean.loc[na, "chol"]}),
                  "0값_chol240점수합": int((clean.loc[zero, "chol"] >= 240).sum()), "결측_chol240점수합": int((clean.loc[na, "chol"] >= 240).sum()),
                  "심전도_2x3표(음성;양성)": ecg, "심전도_Pearson_p": float(chi2_contingency(ecg)[1])}

json.dump(out, open(os.path.join(RES, "v7_review5.json"), "w"), ensure_ascii=False, indent=1, default=float)
print(out["표주확인"])
print(json.dumps(out["비용해석"], ensure_ascii=False))
for m in MODELS7:
    print(m, out["짝비교_학습컷오프-손익분기"][m])
for gname in groups:
    g = out["임상규칙_하위집단"][gname]
    print(f"\n== {gname} n={g['n']} 질환 {g['질환자']} ({g['질환자비율(%)']}%)")
    for rn in rules:
        for k, s in g[rn].items():
            print(f"  {rn:12s} {k:10s} 분모 {s['평균_평가분모']} 질환 {s['평균_평가질환자']} 생략 {s['배제율(%)']}% NPV {s['NPV(%)']} ({s['목표달성']}/{s['생략있는분할']}) 순절감 {s['순절감액']}")
    for m, s in g.get("ML①", {}).items():
        print(f"  {m:12s} ML①        분모 {s['평균_평가분모']} 생략 {s['배제율(%)']}% NPV {s['NPV(%)']} ({s['목표달성']}/{s['생략있는분할']}) 순절감 {s['순절감액']}")
