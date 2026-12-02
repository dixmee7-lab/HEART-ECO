# 2026-11-09 리뷰 대응 A: id=304 기관 정정(data/heart_disease_uci.csv, 정정 전 원본은 heart_disease_uci_orig_before_id304fix.csv) 후 기관 제외 교차검증 재계산.
# 시험 기관: Cleveland, Hungary, VA Long Beach + 스위스(원건수 보고용, 분모가 작아 해석 제한). 표준 5개 모델 재학습.
# 결과: _results/v7_loso_v2.json, 기관별 예측값 _cache/loso_v2_preds.npz (기존 v7_review.json은 수정하지 않음). 실행: OMP_NUM_THREADS=1 python3 -u v7_loso_v2.py
# 2026-11-14 재심사 대응: NPV는 정확 이항(Clopper-Pearson) 구간을 여기서 계산(생략 0명이면 None), 순절감액은 시험 기관 환자 부트스트랩.
#   RF는 학습·평가 환자와 최종 예측값을 고정하고 컷오프를 고르는 내부 5-fold 분할의 시드만 0~9로 바꾼 민감도를 함께 저장한다.
import os, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import beta
from v7_common import make_models, choose_cutoff, evaluate, C_HIGH, W, L, KFOLD, RES, ROOT, CACHE
from src.preprocessing import clean_medical_noise, build_features

T_BE = (C_HIGH + W) / L
raw = pd.read_csv(os.path.join(ROOT, "data/heart_disease_uci.csv"))
BASE = ["age", "sex", "cp", "trestbps", "fbs", "restecg"]
MODELS5 = make_models("classic")
d = raw[raw[BASE].notna().all(axis=1)].reset_index(drop=True)
site = d["dataset"].values
Xa, ya = build_features(clean_medical_noise(d))
Xa = Xa[[k for k in Xa.columns if any(k == v or k.startswith(v + "_") for v in BASE)]].astype(float); ya = ya.values
print("완전사례", len(ya), pd.Series(site).value_counts().to_dict(), flush=True)

def oof_pred(ctor, seed, A, ytr, split_seed):
    oof = np.zeros(len(ytr))
    for tr, va in StratifiedKFold(n_splits=KFOLD, shuffle=True, random_state=split_seed).split(A, ytr):
        oof[va] = ctor(seed).fit(A[tr], ytr[tr]).predict_proba(A[va])[:, 1]
    return oof


def fit_predict(ctor, seed, Xtr, ytr, Xte, split_seed=None):
    sc = MinMaxScaler().fit(Xtr); A, B = sc.transform(Xtr), sc.transform(Xte)
    oof = oof_pred(ctor, seed, A, ytr, seed if split_seed is None else split_seed)
    return oof, ctor(seed).fit(A, ytr).predict_proba(B)[:, 1], A


def cp_ci(e):  # 생략군 NPV의 정확 이항 95% 구간 (생략 0명이면 None)
    n_, k = e["n_ro"], e["n_ro"] - e["fn"]
    if n_ == 0:
        return None
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n_ - k + 1); hi = 1.0 if k == n_ else beta.ppf(0.975, k + 1, n_ - k)
    return [round(100 * float(lo), 1), round(100 * float(hi), 1)]

out = {"분석대상": {k: int(v) for k, v in pd.Series(site).value_counts().items()}, "결과": {}, "RF_내부분할시드": {}}
preds = {}
for hold in ["Cleveland", "Hungary", "VA Long Beach", "Switzerland"]:
    tr, te = site != hold, site == hold
    yt = ya[te]
    out["결과"][hold] = {"n": int(te.sum()), "질환자": int(yt.sum()), "유병률(%)": round(100 * yt.mean(), 1),
                       "학습_유병률(%)": round(100 * ya[tr].mean(), 1), "모델": {}}
    for mn, ctor in MODELS5.items():
        oof, pt, A = fit_predict(ctor, 0, Xa[tr].values, ya[tr], Xa[te].values)
        t = choose_cutoff(oof, ya[tr]); rng_ = np.random.RandomState(0); bnet, bnpv = [], []
        preds[f"{hold}|{mn}"] = dict(train_idx=np.flatnonzero(tr), test_idx=np.flatnonzero(te), oof=oof, test_prob=pt, cutoff=float(t))
        if mn == "RF":  # 내부 분할 시드 민감도 (평가 예측값 pt 고정)
            out["RF_내부분할시드"][hold] = []
            for ss in range(10):
                t2 = choose_cutoff(oof_pred(ctor, 0, A, ya[tr], ss), ya[tr]); e2 = evaluate(pt, yt, t2)
                out["RF_내부분할시드"][hold].append({"시드": ss, "컷오프": round(float(t2), 4), "n_ro": e2["n_ro"], "fn": e2["fn"], "npv": e2["npv"], "net": e2["net"]})
        for _ in range(2000):
            ix = rng_.randint(0, len(yt), len(yt)); e = evaluate(pt[ix], yt[ix], t); bnet.append(e["net"])
            if e["npv"] is not None: bnpv.append(e["npv"])
        auc = round(roc_auc_score(yt, pt), 3) if 0 < yt.sum() < len(yt) else None
        out["결과"][hold]["모델"][mn] = {"컷오프": round(float(t), 4), "AUC": auc, "비용기반": evaluate(pt, yt, t), "손익분기": evaluate(pt, yt, T_BE),
            "비용기반_순절감_CI": [round(float(np.percentile(bnet, q)), 1) for q in (2.5, 97.5)],
            "비용기반_NPV_CI": cp_ci(evaluate(pt, yt, t)), "비용기반_NPV_CI_방법": "Clopper-Pearson 정확 이항"}
    print(hold, "done", flush=True)
json.dump(out, open(os.path.join(RES, "v7_loso_v2.json"), "w"), ensure_ascii=False, indent=1, default=float)
np.savez(os.path.join(CACHE, "loso_v2_preds.npz"), **{k + "|" + kk: vv for k, v in preds.items() for kk, vv in v.items()})
print("DONE")
