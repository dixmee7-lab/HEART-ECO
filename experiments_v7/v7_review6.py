# 투고 전 재심사 대응(2026-12-02). 재학습 없음. 결과: _results/v7_review6.json
#  임상규칙 3종의 컷오프 후보를 (a) 현행: 학습 점수를 소수 넷째 자리로 반올림한 고유값, (b) 원점수: 학습 점수의 고유값 그대로
#  로 만들어 비교한다. 생략 판정은 두 방식 모두 원점수 p < t. 비용·최소 생략 25명·동률 시 작은 t는 v7_common.choose_cutoff와 같다.
#  집단: 전체 771명 / 유증상 30~69세 / 무증상 / 유증상 연령 범위 밖(참고). 방식: ① 전체 컷오프 적용 ② 집단 내 재분할.
#  분할 평균은 원정밀도로 저장하고(반올림 없음), 표시할 때 한 번만 반올림한다.
import os, sys, json
import numpy as np
from sklearn.model_selection import train_test_split
from v7_common import load, evaluate, load_cache, C_HIGH, W, L, N_SEEDS, TEST_SIZE, RES, ROOT, NPV_TARGET, MIN_N

sys.path.insert(0, os.path.join(ROOT, "experiments"))
from BASELINE_diamond_forrester import diamond_forrester_prob
from BASELINE_risk_factor_count import risk_points

X, y, low, names, clean = load()


def choose(p, yy, raw):
    """v7_common.choose_cutoff와 같고, 후보만 raw=True면 반올림하지 않는다."""
    best_t, best_c = -np.inf, (C_HIGH + W) * len(yy)
    for t in (np.unique(p) if raw else np.unique(np.round(p, 4))):
        neg = p < t
        if int(neg.sum()) < MIN_N:
            continue
        cost = (L * yy[neg]).sum() + (C_HIGH + W) * int((~neg).sum())
        if cost < best_c:
            best_c, best_t = cost, t
    return best_t


def genders_basic(r):  # v7_analyze.py와 같은 순위 점수
    cp = {"typical angina": np.log(7.21), "atypical angina": np.log(1.93)}.get(r["cp"], 0.0)
    return np.log(1.89) * r["age"] / 10 + np.log(3.89) * (r["sex"] == "Male") + cp


rules = {"Genders 순위 점수": clean.apply(genders_basic, axis=1).values.astype(float),
         "DF·CASS 결합표": clean.apply(diamond_forrester_prob, axis=1).values.astype(float),
         "위험인자 개수": clean.apply(risk_points, axis=1).values.astype(float)}
asym = (clean["cp"] == "asymptomatic").values
inage = clean["age"].between(30, 69).values
groups = {"전체 771명": np.ones(len(y), bool), "유증상 30~69세": (~asym) & inage, "무증상": asym,
          "유증상 연령 범위 밖": (~asym) & ~inage}
_, _, itr0, ite0 = load_cache("LR")  # v7_analyze.py·v7_review5.py와 같은 분할


def summ(rows):
    has = [r for r in rows if r["n_ro"] > 0]
    return {"생략률(%)": float(np.mean([100 * r["rr"] for r in rows])),
            "NPV(%)": float(np.mean([100 * r["npv"] for r in has])) if has else None,
            "목표달성": int(sum(r["npv"] >= NPV_TARGET for r in has)), "생략있는분할": len(has),
            "순절감액": float(np.mean([r["net"] for r in rows])),
            "100명당_위음성": float(np.mean([r["fn_per100"] for r in rows])),
            "평균_평가분모": float(np.mean([r["n"] for r in rows])), "평균_평가질환자": float(np.mean([r["dis"] for r in rows])),
            "고른_컷오프": [round(t, 6) if np.isfinite(t) else "전원 조영술" for t in sorted({float(r["t"]) for r in rows})]}


def ev(sc, idx, t):
    r = evaluate(sc[idx], y[idx], t); r["n"], r["dis"], r["t"] = len(idx), int(y[idx].sum()), t; return r


out = {"설명": {"반올림": "후보 = 학습 점수를 소수 넷째 자리로 반올림한 고유값(현행)", "원점수": "후보 = 학습 점수의 고유값(반올림 없음)",
              "①": "전체 771명 학습 분할에서 고른 컷오프를 평가 분할 중 해당 집단에 적용", "②": "해당 집단 안에서 30회 층화 재분할 후 컷오프 재선택"}}
for gname, mask in groups.items():
    gidx = np.where(mask)[0]
    g = {"n": int(mask.sum()), "질환자": int(y[mask].sum()), "질환자비율(%)": float(100 * y[mask].mean())}
    for rn, sc in rules.items():
        g[rn] = {}
        for bname, raw in (("반올림", False), ("원점수", True)):
            r1 = [ev(sc, ite0[s][mask[ite0[s]]], choose(sc[itr0[s]], y[itr0[s]], raw)) for s in range(N_SEEDS)]
            g[rn][bname] = {"①전체컷오프": summ(r1)}
            if gname not in ("전체 771명", "유증상 연령 범위 밖"):
                r2 = []
                for s in range(N_SEEDS):
                    tr, te = train_test_split(gidx, test_size=TEST_SIZE, random_state=s, stratify=y[gidx])
                    r2.append(ev(sc, te, choose(sc[tr], y[tr], raw)))
                g[rn][bname]["②하위집단재분할"] = summ(r2)
    out[gname] = g

# 점수 고유값 가운데 반올림하면 값이 커지는 값(그 값 자체가 생략 쪽으로 넘어가 '그 값 미만만 생략'을 만들 수 없음)
out["반올림으로_커지는_점수값"] = {rn: [round(float(v), 6) for v in np.unique(sc) if np.round(v, 4) > v] for rn, sc in rules.items()}

json.dump(out, open(os.path.join(RES, "v7_review6.json"), "w"), ensure_ascii=False, indent=1, allow_nan=False)
for gname in groups:
    g = out[gname]; print(f"\n== {gname} n={g['n']} 질환 {g['질환자']} ({g['질환자비율(%)']:.2f}%)")
    for rn in rules:
        for b in ("반올림", "원점수"):
            for k, s in g[rn][b].items():
                npv = "—" if s["NPV(%)"] is None else f"{s['NPV(%)']:.4f}"
                print(f"  {rn:12s} {b} {k:8s} 생략 {s['생략률(%)']:.4f}% NPV {npv} ({s['목표달성']}/{s['생략있는분할']}) 순절감 {s['순절감액']:.4f}")
print({k: len(v) for k, v in out["반올림으로_커지는_점수값"].items()})
