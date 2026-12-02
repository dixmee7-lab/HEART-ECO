# 2026-11-09 리뷰 대응 B (저장된 예측값만 사용, 재학습 없음). 결과: _results/v7_review3.json
#  1) 100명당 위음성·민감도(7개 모델, 기본 비용)  2) L=$2,220·$4,870 직접의료비 끝점  3) w를 선택에서만 뺀 경우와 선택·평가 모두 뺀 경우
import os, json
import numpy as np
from v7_common import load, choose_cutoff, evaluate, MODELS7, load_cache, L, W, C_HIGH, RES

X, y, low, names, clean = load()
cache = {m: load_cache(m) for m in MODELS7}
mean = lambda v: float(np.mean(v))

def run(m, L_sel=L, w_sel=W, L_eval=L, w_eval=W):
    oof, test, itr, ite = cache[m]; R = []
    for s in range(30):
        t = choose_cutoff(oof[s].astype(float), y[itr[s]], L_=L_sel, w=w_sel)
        yt = y[ite[s]]; e = evaluate(test[s].astype(float), yt, t, L_=L_eval, w=w_eval)
        e["sens"] = 1 - e["fn"] / yt.sum(); R.append(e)
    npv = [r["npv"] for r in R if r["npv"] is not None]
    return {"생략률(%)": 100 * mean([r["rr"] for r in R]), "NPV(%)": 100 * mean(npv) if npv else None,
            "NPV80이상분할": sum(v >= .8 for v in npv), "생략있는분할": len(npv),
            "100명당_생략": 100 * mean([r["rr"] for r in R]), "100명당_위음성": mean([r["fn_per100"] for r in R]),
            "민감도(%)": 100 * mean([r["sens"] for r in R]), "순절감": mean([r["net"] for r in R])}

out = {"기본": {m: run(m) for m in MODELS7},
       "L2220": {m: run(m, 2220, W, 2220, W) for m in MODELS7},
       "L4870": {m: run(m, 4870, W, 4870, W) for m in MODELS7},
       "w선택만제외": {m: run(m, L, 0.0, L, W) for m in MODELS7},
       "w선택평가제외": {m: run(m, L, 0.0, L, 0.0) for m in MODELS7}}
json.dump(out, open(os.path.join(RES, "v7_review3.json"), "w"), ensure_ascii=False, indent=1)
for k, v in out.items():
    print(k)
    for m, r in v.items():
        print(f"  {m:9s} 생략 {r['생략률(%)']:.1f}%  NPV {r['NPV(%)'] if r['NPV(%)'] is None else round(r['NPV(%)'],2)}  충족 {r['NPV80이상분할']}/{r['생략있는분할']}  100명당 위음성 {r['100명당_위음성']:.2f}  민감도 {r['민감도(%)']:.1f}  순절감 {r['순절감']:.1f}")
