# 저장된 예측확률(_cache)로 ver7의 모든 표·민감도 분석을 계산한다. 모델 재학습 없음.
# 실행: python v7_analyze.py            (결과: _results/v7_results.json)
#       python v7_analyze.py --check    (ver6 비용(c_high=$1,476.99)으로 표 5 재현 여부 확인)
import os, sys, json
import numpy as np
from v7_common import (load, choose_cutoff, evaluate, summarize, load_cache, MODELS7, C_HIGH, W, L,
                       N_SEEDS, RES, CACHE, MIN_N)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from BASELINE_diamond_forrester import diamond_forrester_prob
from BASELINE_risk_factor_count import risk_points

X, y, low_cols, names, clean = load()
avail = [mn for mn in MODELS7 if os.path.exists(os.path.join(CACHE, f"{mn}.npz"))]
cache = {mn: load_cache(mn) for mn in avail}


def policy(mn, L_sel=L, w_sel=W, c=C_HIGH, min_n=MIN_N, fixed_t=None, distort=None, L_eval=L, w_eval=W):
    """모델 mn에 대해 30개 시드: 학습 분할 OOF 확률로 컷오프 선택(또는 fixed_t) → 테스트 분할 평가."""
    oof, test, itr, ite = cache[mn]
    rows = []
    for s in range(N_SEEDS):
        po, pt = oof[s].astype(float), test[s].astype(float)
        if distort:
            po, pt = distort(po), distort(pt)
        t = fixed_t if fixed_t is not None else choose_cutoff(po, y[itr[s]], L_sel, w_sel, c, min_n)
        rows.append(evaluate(pt, y[ite[s]], t, L_eval, w_eval, c))
    return rows


if "--check" in sys.argv:  # ver6 표 5(LR 배제율 30.3%, NPV 87.8%, 순절감 $419.58 / 평균식)와 비교
    for mn in avail:
        print(mn, summarize(policy(mn, c=1476.99)))
    sys.exit()

out = {"설정": {"대표모델": "RF", "c_high": C_HIGH, "w": W, "L": round(L, 2), "단순공식_t": round((C_HIGH + W) / L, 4), "모델": avail}}

# 표 A. 주 결과: 순수 비용최소화 (L·w 모두 반영)
out["주결과"] = {mn: summarize(policy(mn)) for mn in avail}

# 표 B. 요인별 비교: 컷오프 선택에 무엇을 넣었나 (평가는 항상 L·w 모두 반영한 실제 기준)
abl = {"검사비만": (0.0, 0.0), "w만": (0.0, W), "L만": (L, 0.0), "L+w": (L, W)}
out["요인별"] = {mn: {k: summarize(policy(mn, L_sel=a, w_sel=b)) for k, (a, b) in abl.items()} for mn in avail}

# 표 C. 단순 비용비 임계값 t=(c_high+w)/L (탐색 없음)
out["단순공식"] = {mn: summarize(policy(mn, fixed_t=(C_HIGH + W) / L)) for mn in avail}

# 표 C'. 기존 임상규칙: 같은 비용함수로 학습 분할에서 컷오프 선택 → 테스트 평가
def genders_basic(r):
    # Genders 등(BMJ 2012;344:e3485) 표 2 기본 모델 승산비: 연령 10세당 1.89, 남성 3.89, 흉통(비특이 기준) 비정형 1.93·전형 7.21.
    # 절편·병원 환경 항은 표에 없어 선형예측값(순위 점수)만 쓴다 — 컷오프는 학습 분할에서 비용으로 고르므로 순위만 필요.
    # UCI 흉통 매핑: typical→전형, atypical→비정형, non-anginal·asymptomatic→비특이(근사).
    cp = {"typical angina": np.log(7.21), "atypical angina": np.log(1.93)}.get(r["cp"], 0.0)
    return np.log(1.89) * r["age"] / 10 + np.log(3.89) * (r["sex"] == "Male") + cp


rules = {"Genders 기본모델": clean.apply(genders_basic, axis=1).values.astype(float),
         "Diamond-Forrester": clean.apply(diamond_forrester_prob, axis=1).values.astype(float),
         "위험인자 개수": clean.apply(risk_points, axis=1).values.astype(float)}
REP = "RF"  # 대표 모델: 주 결과 순절감 1위
_, _, itr0, ite0 = cache[avail[0]]
out["임상규칙"] = {}
for rn, sc in rules.items():
    rows = [evaluate(sc[ite0[s]], y[ite0[s]], choose_cutoff(sc[itr0[s]], y[itr0[s]])) for s in range(N_SEEDS)]
    out["임상규칙"][rn] = summarize(rows)
out["임상규칙"]["Diamond-Forrester (단순공식)"] = summarize(
    [evaluate(rules["Diamond-Forrester"][ite0[s]], y[ite0[s]], (C_HIGH + W) / L) for s in range(N_SEEDS)])

# 민감도: L, w 단일 스윕 (모든 모델) + L×w 격자 (대표 모델)
Ls = [500, 1000, 2000, 3000, 5000, 8971, 12000, 17125, 25000, 40000, 60000, 100000, 155681]
Ws = [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 5000]
out["L스윕"] = {mn: {str(v): summarize(policy(mn, L_sel=v, L_eval=v)) for v in Ls} for mn in avail}
out["w스윕"] = {mn: {str(v): summarize(policy(mn, w_sel=v, w_eval=v)) for v in Ws} for mn in avail}
Lg = [3000, 5000, 8971, 12000, 17125, 25000]
Wg = [250, 500, 1000, 1500, 2000, 3000]
out["Lw격자"] = {f"{a}|{b}": summarize(policy(REP, L_sel=a, w_sel=b, L_eval=a, w_eval=b)) for a in Lg for b in Wg}

# 최소 배제 인원 조건 민감도
out["최소배제인원"] = {mn: {str(k): summarize(policy(mn, min_n=k)) for k in (1, 15, 20, 25, 30)} for mn in avail}

# 확률 왜곡 스트레스 테스트 (대표 모델): p' = sigmoid(a·logit(p)+s)
def mk(a, s):
    return lambda p: 1 / (1 + np.exp(-(a * np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) + s)))
dist = {"과소평가 -1.0": (1, -1.0), "과소평가 -0.5": (1, -0.5), "원본": (1, 0.0), "과대평가 +0.5": (1, 0.5),
        "과대평가 +1.0": (1, 1.0), "과신 a=2": (2, 0.0), "둔화 a=0.5": (0.5, 0.0)}
out["확률왜곡"] = {k: {"단순공식": summarize(policy(REP, fixed_t=(C_HIGH + W) / L, distort=mk(a, s))),
                        "비용최소화": summarize(policy(REP, distort=mk(a, s)))} for k, (a, s) in dist.items()}

# DCA: 원 예측확률의 위험임계값별 순이익 (테스트 분할, 30개 시드 평균)
pts = [0.1, 0.2, 0.3, 0.4, 0.5]
def nb(p, yy, pt):
    pos = p >= pt; n = len(yy)
    return (yy[pos].sum() - (pos & (yy == 0)).sum() * pt / (1 - pt)) / n
_, test0, _, ite0 = cache[avail[0]]
out["DCA"] = {mn: {str(pt): round(float(np.mean([nb(cache[mn][1][s].astype(float), y[cache[mn][3][s]], pt) for s in range(N_SEEDS)])), 4) for pt in pts} for mn in avail}
out["DCA"]["전원 조영술"] = {str(pt): round(float(np.mean([nb(np.ones(len(ite0[s])), y[ite0[s]], pt) for s in range(N_SEEDS)])), 4) for pt in pts}

# AUC (테스트 분할, 30개 시드 평균·SD) — 순위 성능 참고용
from sklearn.metrics import roc_auc_score
out["AUC"] = {mn: [round(float(f(a)), 3) for f in (np.mean, np.std)] for mn in avail
              for a in [[roc_auc_score(y[cache[mn][3][s]], cache[mn][1][s].astype(float)) for s in range(N_SEEDS)]]}

# 라벨 셔플
out["라벨셔플"] = {}
for mn in avail:
    f = os.path.join(CACHE, f"{mn}_shuffle.npz")
    if os.path.exists(f):
        o, t_, it, ie = load_cache(mn, shuffle=True)
        out["라벨셔플"][mn] = summarize([evaluate(t_[s].astype(float), y[ie[s]], choose_cutoff(o[s].astype(float), y[it[s]])) for s in range(N_SEEDS)])

json.dump(out, open(os.path.join(RES, "v7_results.json"), "w"), ensure_ascii=False, indent=1, default=float)

# 콘솔 요약
print("설정", out["설정"])
for sec in ("주결과", "단순공식", "임상규칙", "라벨셔플"):
    print(f"\n== {sec}")
    for k, v in out[sec].items():
        print(f"  {k:<28} 배제 {v['배제율(%)']:>6}%  NPV {v['NPV(%)']}  달성 {v['목표달성']}/30  배제0 {v['배제0명_시드']}  순절감 ${v['순절감액']} (SD {v['순절감액_SD']})  놓침/100 {v['100명당_놓친환자']}")
print("\n== 요인별 (순절감액 / NPV / 배제율)")
for mn, d in out["요인별"].items():
    print(f"  {mn:<9}" + "  ".join(f"{k}: ${v['순절감액']} / {v['NPV(%)']} / {v['배제율(%)']}%" for k, v in d.items()))
print("\n== L 스윕 (RF): 배제율 / 달성")
print("  " + "  ".join(f"{k}:{v['배제율(%)']}%/{v['목표달성']}" for k, v in out["L스윕"]["RF"].items()))
print("== w 스윕 (RF)")
print("  " + "  ".join(f"{k}:{v['배제율(%)']}%/{v['목표달성']}" for k, v in out["w스윕"]["RF"].items()))
print("== 최소배제인원 (RF 순절감)", {k: v["순절감액"] for k, v in out["최소배제인원"]["RF"].items()})
print("== 확률왜곡 (RF) 단순 vs 비용최소화: NPV/달성/순절감")
for k, v in out["확률왜곡"].items():
    print(f"  {k:<12} 단순 {v['단순공식']['NPV(%)']}/{v['단순공식']['목표달성']}/${v['단순공식']['순절감액']}   비용최소화 {v['비용최소화']['NPV(%)']}/{v['비용최소화']['목표달성']}/${v['비용최소화']['순절감액']}")
print("== AUC", out["AUC"])
print("== DCA", json.dumps(out["DCA"], ensure_ascii=False))
