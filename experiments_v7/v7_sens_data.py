# 투고 전 심사 대응(2026-11-24): 자료 처리 민감도 재학습. 기존 캐시·결과는 건드리지 않는다.
#  - 제외: 동일 기록 두 쌍(id 405·406, 860·908)에서 각 한 행(406, 908) + 혈압 0 행(754)
#  - 척도화: 내부 5-fold의 각 학습 폴드 안에서 MinMaxScaler 적합 (최종 모형은 외부 학습 자료 전체로 적합)
#  - 외부 분할(split(y, seed))과 내부 폴드(StratifiedKFold(seed)) 배정은 원래 것을 쓰고 제외 행만 뺀다
# 실행: OMP_NUM_THREADS=1 python v7_sens_data.py   (결과: _results/v7_sens_data.json, 예측: _cache/sens_data_*.npz)
#       python v7_sens_data.py pre   (TabPFN·TabICL, 별도 프로세스: torch와 xgboost OpenMP 충돌. 기존 JSON에 덧붙임)
import sys
PRE = len(sys.argv) > 1 and sys.argv[1] == "pre"
if PRE:
    import tabpfn, tabicl  # noqa: F401  torch 먼저 로드
import os, json, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from v7_common import load, split, make_models, choose_cutoff, evaluate, summarize, N_SEEDS, KFOLD, CACHE, RES

X, y, low_cols, names, clean = load()
ids = clean["id"].values
DROP_IDS = [406, 908, 754]
drop_idx = np.array([int(np.where(ids == i)[0][0]) for i in DROP_IDS])
# 확인: 두 쌍은 id 외 모든 열이 같고, 754는 혈압 0
same = lambda a, b: clean[clean.id == a].drop(columns="id").reset_index(drop=True).equals(clean[clean.id == b].drop(columns="id").reset_index(drop=True))
assert same(405, 406) and same(860, 908) and clean.loc[ids == 754, "trestbps"].item() == 0

models = make_models("pre" if PRE else "classic")
XL = X[low_cols]


def run(name, drop, fold_scale):
    ctor = models[name]
    oofs, tests, itrs, ites, rows = [], [], [], [], []
    for seed in range(N_SEEDS):
        itr, ite = split(y, seed)
        folds = list(StratifiedKFold(n_splits=KFOLD, shuffle=True, random_state=seed).split(itr, y[itr]))
        keep = (lambda a: a[~np.isin(a, drop_idx)]) if drop else (lambda a: a)
        itr_k, ite_k = keep(itr), keep(ite)
        pos = {g: k for k, g in enumerate(itr_k)}  # 원래 행 번호 → 줄어든 학습 자료 안 위치
        oof = np.full(len(itr_k), np.nan)
        sc_all = MinMaxScaler().fit(XL.iloc[itr_k])  # 원래 방식: 외부 학습 자료 전체로 척도화
        for tr, va in folds:
            tr_a, va_a = keep(itr[tr]), keep(itr[va])
            sc = MinMaxScaler().fit(XL.iloc[tr_a]) if fold_scale else sc_all
            f = lambda a: pd.DataFrame(sc.transform(XL.iloc[a]), columns=low_cols)
            oof[[pos[g] for g in va_a]] = ctor(seed).fit(f(tr_a), y[tr_a]).predict_proba(f(va_a))[:, 1]
        assert not np.isnan(oof).any()
        g = lambda a: pd.DataFrame(sc_all.transform(XL.iloc[a]), columns=low_cols)
        test = ctor(seed).fit(g(itr_k), y[itr_k]).predict_proba(g(ite_k))[:, 1]
        rows.append(evaluate(test, y[ite_k], choose_cutoff(oof, y[itr_k])))
        oofs.append(oof); tests.append(test); itrs.append(itr_k); ites.append(ite_k)
    return rows, (oofs, tests, itrs, ites)


main = json.load(open(os.path.join(RES, "v7_results.json")))["주결과"]
KEYS = ["배제율(%)", "NPV(%)", "100명당_놓친환자", "순절감액"]
conds = {"LR 원래 방식 재현(점검용)": (False, False, ["LR"]),
         "LR 스케일링만 변경": (False, True, ["LR"]),
         "LR 세 행 제외만": (True, False, ["LR"]),
         "결합(세 행 제외+폴드별 척도화)": (True, True, ["LR", "XGBoost", "CatBoost", "RF", "EBM"])}
if PRE:
    conds = {"사전학습 원래 방식 재현(점검용)": (False, False, ["TabPFN", "TabICL"]),
             "결합(세 행 제외+폴드별 척도화)": (True, True, ["TabPFN", "TabICL"])}
out = {"설정": {"제외_id": DROP_IDS, "제외_행번호(771명 기준)": drop_idx.tolist(), "n_after": int(len(y) - len(drop_idx)),
                "질환자_after": int(y.sum() - y[drop_idx].sum()),
                "설명": "외부 분할·내부 폴드 배정은 원래 split(y,seed), StratifiedKFold(5,shuffle,seed)에서 제외 행만 제거. 최종 모형 척도화는 외부 학습 자료 전체."}}
if PRE:
    out = json.load(open(os.path.join(RES, "v7_sens_data.json")))
for cname, (drop, fs, mlist) in conds.items():
    out.setdefault(cname, {})
    for mn in mlist:
        t0 = time.time()
        rows, pred = run(mn, drop, fs)
        s = summarize(rows)
        s["목표달성/생략있는분할"] = f"{s['목표달성']}/{N_SEEDS - s['배제0명_시드']}"
        s["주결과와_차이"] = {k: (round(s[k] - main[mn][k], 2) if s[k] is not None and main[mn][k] is not None else None) for k in KEYS}
        s["평가분할_n"] = sorted({len(r) for r in pred[3]})
        out[cname][mn] = s
        tag = {"결합(세 행 제외+폴드별 척도화)": "both", "LR 스케일링만 변경": "scale", "LR 세 행 제외만": "drop", "LR 원래 방식 재현(점검용)": "orig", "사전학습 원래 방식 재현(점검용)": "orig"}[cname]
        np.savez(os.path.join(CACHE, f"sens_data_{tag}_{mn}.npz"), oof=np.array(pred[0], dtype=object), test=np.array(pred[1], dtype=object),
                 itr=np.array(pred[2], dtype=object), ite=np.array(pred[3], dtype=object))
        print(cname, mn, f"{time.time() - t0:.0f}s", {k: s[k] for k in KEYS}, s["주결과와_차이"], flush=True)

json.dump(out, open(os.path.join(RES, "v7_sens_data.json"), "w"), ensure_ascii=False, indent=1, default=float)
print("DONE")
