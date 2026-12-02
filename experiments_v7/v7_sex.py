# 2026-11-09 리뷰 대응: 성별 결과(저장된 예측값, 재학습 없음). 30개 분할의 평가 판정을 합산한 기술통계이며 같은 환자가 반복된다.
# 2026-11-14: 질환 판정 중 생략 비율과 고유 환자 수(한 번 이상 위음성) 추가. 결과: _results/v7_sex.json
import os, json
import numpy as np
from v7_common import load, choose_cutoff, MODELS7, load_cache, RES

X, y, low, names, clean = load()
female = (X["sex_Female"].values == 1)
out = {}
for m in MODELS7:
    oof, test, itr, ite = load_cache(m); c = {g: dict(판정=0, 질환=0, 생략=0, 위음성=0, 생략중비질환=0) for g in ("여성", "남성")}; fn_ids = set()
    for s in range(30):
        t = choose_cutoff(oof[s], y[itr[s]]); ro = test[s] < t; ie = ite[s]; fn_ids |= set(ie[ro & (y[ie] == 1)].tolist())
        for g, msk in (("여성", female[ie]), ("남성", ~female[ie])):
            yy = y[ie][msk]; rr = ro[msk]
            c[g]["판정"] += int(msk.sum()); c[g]["질환"] += int(yy.sum()); c[g]["생략"] += int(rr.sum())
            c[g]["위음성"] += int((rr & (yy == 1)).sum()); c[g]["생략중비질환"] += int((rr & (yy == 0)).sum())
    for g in c:
        v = c[g]; v["NPV(%)"] = round(100 * v["생략중비질환"] / v["생략"], 2) if v["생략"] else None
        v["민감도(%)"] = round(100 * (1 - v["위음성"] / v["질환"]), 2); v["고유환자"] = int(female.sum() if g == "여성" else (~female).sum())
        v["질환판정중_생략비율(%)"] = round(100 * v["위음성"] / v["질환"], 2)
        gm = female if g == "여성" else ~female
        v["고유질환자"] = int((gm & (y == 1)).sum()); v["한번이상_위음성_고유환자"] = int(sum(1 for i in fn_ids if gm[i]))
    out[m] = c
json.dump(out, open(os.path.join(RES, "v7_sex.json"), "w"), ensure_ascii=False, indent=1)
for m, c in out.items():
    print(m, {g: (v["판정"], v["질환"], v["생략"], v["위음성"], v["NPV(%)"], v["민감도(%)"]) for g, v in c.items()})
