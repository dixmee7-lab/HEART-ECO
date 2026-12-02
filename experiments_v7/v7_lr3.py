# 2026-11-09 리뷰 대응: 연령·성별·흉통만 쓴 LR(3변수)과 6변수 LR을 같은 30개 분할·전처리·비용 기준으로 비교. 결과: _results/v7_lr3.json
# 전처리는 주 분석과 같다(학습 자료 전체로 MinMaxScaler 적합 후 5-fold 교차적합). 짝지은 차이는 Nadeau-Bengio 보정 95% CI.
import os, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from v7_common import load, split, make_models, choose_cutoff, evaluate, summarize, N_SEEDS, KFOLD, RES

X, y, low, names, clean = load()
LR = make_models("classic")["LR"]
C3 = [c for c in low if c == "age" or c.startswith("sex_") or c.startswith("cp_")]

def run(cols):
    rows, aucs = [], []
    for s in range(N_SEEDS):
        itr, ite = split(y, s)
        sc = MinMaxScaler().fit(X.iloc[itr])
        Xtr = pd.DataFrame(sc.transform(X.iloc[itr]), columns=names)[cols].values
        Xte = pd.DataFrame(sc.transform(X.iloc[ite]), columns=names)[cols].values
        ytr = y[itr]; oof = np.zeros(len(ytr))
        for tr, va in StratifiedKFold(n_splits=KFOLD, shuffle=True, random_state=s).split(Xtr, ytr):
            oof[va] = LR(s).fit(Xtr[tr], ytr[tr]).predict_proba(Xtr[va])[:, 1]
        p = LR(s).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        rows.append(evaluate(p, y[ite], choose_cutoff(oof, ytr))); aucs.append(roc_auc_score(y[ite], p))
    return rows, aucs

def nb_ci(v, n_tr, n_te):
    v = np.asarray(v, float); J = len(v); se = np.sqrt((1 / J + n_te / n_tr) * v.var(ddof=1))
    h = stats.t.ppf(0.975, J - 1) * se
    return [round(v.mean(), 2), round(v.mean() - h, 2), round(v.mean() + h, 2)]

r3, a3 = run(C3); r6, a6 = run(low)
itr, ite = split(y, 0)
out = {"3변수": summarize(r3) | {"AUC": round(float(np.mean(a3)), 3), "열": C3},
       "6변수": summarize(r6) | {"AUC": round(float(np.mean(a6)), 3)},
       "6변수-3변수_순절감_CI": nb_ci([b["net"] - a["net"] for a, b in zip(r3, r6)], len(itr), len(ite))}
json.dump(out, open(os.path.join(RES, "v7_lr3.json"), "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, default=float))
