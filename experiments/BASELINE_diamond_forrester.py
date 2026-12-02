# 남은 계획 최우선 항목: 기존 임상 규칙(Diamond-Forrester 흉통 사전확률 모델, 1979) baseline과
# 비교. HEART score는 트로포닌이 필요해 UCI로 계산 불가하지만, Diamond-Forrester는 age/sex/cp만
# 쓰는 실제 임상 모델(현재도 ACC/AHA 가이드라인에 인용)이라 UCI 변수만으로 그대로 재현 가능하다.
#
# 원 논문(Diamond & Forrester, 1979)은 typical/atypical/non-anginal 3개 흉통 유형만 정의하고
# asymptomatic은 다루지 않는다(원 코호트에 무증상자가 없었기 때문). 이 스크립트에서는 asymptomatic을
# non-anginal과 같은 확률로 근사한다 — 이는 원 논문의 외삽(extrapolation)이며, 정식 임상 진단
# 도구가 아니라 "ML 없이 기존 규칙만으로 사전 확률을 매긴다면"이라는 baseline 비교 목적에 한정한다.
#
# 설계: Stage1을 "학습된 비용가중 모델"이 아니라 "Diamond-Forrester 사전확률 lookup table"로
# 대체하고, 나머지(임계값 탐색, Stage2 표준모델, 비용 계산)는 H-A/H-B와 완전히 동일하게 유지해
# "같은 캐스케이드 틀에서 Stage1만 다르면 어떻게 되는가"를 비교한다.

import sys, os, json
sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("."))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier

from src.preprocessing import clean_medical_noise, build_features
from src.efficiency_index import REFINED_COSTS

NPV_FLOOR, PPV_FLOOR = 0.90, 0.85
HIGH_COST_TEST_PRICE = 739353
N_SEEDS = 20
N_RANDOM_DRAWS = 200

# Diamond & Forrester (1979) 흉통 사전확률(%) 표. 출처: 원 논문 기반 재구성 표
# (timeofcare.com 임상참고자료 교차확인, 2026-07-22). asymptomatic은 non-anginal로 근사(외삽).
DF_TABLE = {
    # (age_bin, sex, cp) -> 확률(%)
    (30, "Male", "typical angina"): 76, (30, "Female", "typical angina"): 26,
    (30, "Male", "atypical angina"): 34, (30, "Female", "atypical angina"): 12,
    (30, "Male", "non-anginal"): 4,     (30, "Female", "non-anginal"): 2,
    (40, "Male", "typical angina"): 87, (40, "Female", "typical angina"): 55,
    (40, "Male", "atypical angina"): 51, (40, "Female", "atypical angina"): 22,
    (40, "Male", "non-anginal"): 13,    (40, "Female", "non-anginal"): 3,
    (50, "Male", "typical angina"): 93, (50, "Female", "typical angina"): 73,
    (50, "Male", "atypical angina"): 65, (50, "Female", "atypical angina"): 31,
    (50, "Male", "non-anginal"): 20,    (50, "Female", "non-anginal"): 7,
    (60, "Male", "typical angina"): 94, (60, "Female", "typical angina"): 86,
    (60, "Male", "atypical angina"): 72, (60, "Female", "atypical angina"): 51,
    (60, "Male", "non-anginal"): 27,    (60, "Female", "non-anginal"): 14,
}


def age_to_bin(age):
    if age < 40:
        return 30
    elif age < 50:
        return 40
    elif age < 60:
        return 50
    else:
        return 60  # 60-69 구간 값을 70대에도 그대로 사용(외삽, 보수적 근사)


def diamond_forrester_prob(row):
    cp = row["cp"] if row["cp"] != "asymptomatic" else "non-anginal"  # asymptomatic 근사
    key = (age_to_bin(row["age"]), row["sex"], cp)
    return DF_TABLE[key] / 100.0


def find_thresholds(oof_probs, y_arr):
    candidates = np.unique(np.round(oof_probs, 4))
    bl = None
    for t in sorted(candidates):
        seg = y_arr[oof_probs < t]
        if len(seg) < 10:
            continue
        if 1 - seg.mean() >= NPV_FLOOR:
            bl = t
    bu = None
    for t in sorted(candidates, reverse=True):
        seg = y_arr[oof_probs >= t]
        if len(seg) < 10:
            continue
        if seg.mean() >= PPV_FLOOR:
            bu = t
    if bl is None:
        bl = 0.05
    if bu is None:
        bu = 0.95
    if bl >= bu:
        bl, bu = 0.3, 0.7
    return bl, bu


if __name__ == "__main__":
    df = pd.read_csv("../data/heart_disease_uci.csv")
    df_clean = clean_medical_noise(df)
    X, y = build_features(df_clean)
    feature_names = list(X.columns)

    df_pt = df_clean.reset_index(drop=True)
    df_pt["target"] = df_pt["num"].apply(lambda v: 1 if v > 0 else 0)
    df_pt["df_prob"] = df_pt.apply(diamond_forrester_prob, axis=1)

    XGB_PARAMS = dict(n_estimators=164, learning_rate=0.1445, max_depth=3, random_state=42, eval_metric="logloss", n_jobs=1)
    STAGE2_MODELS = ["Logistic Regression", "XGBoost"]
    metrics = {m: {"f1s": [], "escalate_rates": [], "saved_pcts": [], "auto_accs": [], "escalate_accs": [], "cascade_vs_random": []} for m in STAGE2_MODELS}

    for seed in range(N_SEEDS):
        idx_all = np.arange(len(df_pt))
        idx_train, idx_test = train_test_split(idx_all, test_size=0.3, random_state=seed, stratify=df_pt["target"])
        train_df, test_df = df_pt.iloc[idx_train].reset_index(drop=True), df_pt.iloc[idx_test].reset_index(drop=True)
        X_train, X_test = X.iloc[idx_train].reset_index(drop=True), X.iloc[idx_test].reset_index(drop=True)
        y_train_arr, y_test_arr = train_df["target"].values, test_df["target"].values
        n_test = len(y_test_arr)

        # Diamond-Forrester는 학습이 필요 없는 고정 lookup table -> Stage1 확률은 그대로 사용,
        # Stage2 모델 종류와 무관하게 escalate 여부는 동일하다.
        idx_tr_i, idx_val_i = train_test_split(np.arange(len(train_df)), test_size=0.2, random_state=seed, stratify=train_df["target"])
        val_probs = train_df.iloc[idx_val_i]["df_prob"].values
        val_y = train_df.iloc[idx_val_i]["target"].values
        lo, hi = find_thresholds(val_probs, val_y)

        stage1_probs = test_df["df_prob"].values
        stage1_hard = (stage1_probs >= 0.5).astype(int)

        scaler = MinMaxScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
        X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_names)

        auto_neg = stage1_probs < lo
        auto_pos = stage1_probs >= hi
        escalate = ~(auto_neg | auto_pos)
        cost_baseline = n_test * HIGH_COST_TEST_PRICE
        cost_cascade = int(escalate.sum()) * HIGH_COST_TEST_PRICE
        saved_pct = (cost_baseline - cost_cascade) / cost_baseline * 100

        for model_name in STAGE2_MODELS:
            if model_name == "Logistic Regression":
                stage2_model = LogisticRegression(C=0.0746, max_iter=1000, random_state=seed + 1000)
                stage2_model.fit(X_train_scaled, y_train_arr)
            else:
                stage2_model = XGBClassifier(**{**XGB_PARAMS, "random_state": seed + 1000})
                stage2_model.fit(X_train_scaled, y_train_arr)
            stage2_preds = stage2_model.predict(X_test_scaled)
            final_preds = np.where(auto_neg, 0, np.where(auto_pos, 1, stage2_preds))

            m = metrics[model_name]
            m["f1s"].append(f1_score(y_test_arr, final_preds))
            m["escalate_rates"].append(escalate.mean() * 100)
            m["saved_pcts"].append(saved_pct)
            if (~escalate).sum() > 0:
                m["auto_accs"].append(accuracy_score(y_test_arr[~escalate], stage1_hard[~escalate]))
            if escalate.sum() > 0:
                m["escalate_accs"].append(accuracy_score(y_test_arr[escalate], stage1_hard[escalate]))

            rng = np.random.default_rng(seed)
            k = int(escalate.sum())
            random_f1s = []
            for _ in range(N_RANDOM_DRAWS):
                rand_escalate = np.zeros(n_test, dtype=bool)
                idx = rng.choice(n_test, size=k, replace=False)
                rand_escalate[idx] = True
                rand_preds = np.where(rand_escalate, stage2_preds, stage1_hard)
                random_f1s.append(f1_score(y_test_arr, rand_preds))
            m["cascade_vs_random"].append(m["f1s"][-1] - float(np.mean(random_f1s)))

        print(f"seed={seed} escalate={escalate.mean()*100:.1f}% " + " ".join(f"{mn}_F1={metrics[mn]['f1s'][-1]:.4f}" for mn in STAGE2_MODELS))

    results = {}
    for model_name in STAGE2_MODELS:
        m = metrics[model_name]
        cvr = np.array(m["cascade_vs_random"])
        ci_lo, ci_hi = np.percentile(cvr, [2.5, 97.5])
        results[model_name] = {
            "F1_평균": round(float(np.mean(m["f1s"])), 4),
            "절감률_평균(%)": round(float(np.mean(m["saved_pcts"])), 1),
            "절감률_범위(%)": [round(float(np.min(m["saved_pcts"])), 1), round(float(np.max(m["saved_pcts"])), 1)],
            "2차검사_비율_평균(%)": round(float(np.mean(m["escalate_rates"])), 1),
            "자동확정_정확도": round(float(np.mean(m["auto_accs"])), 4),
            "escalate_정확도": round(float(np.mean(m["escalate_accs"])), 4),
            "정확도_차이": round(float(np.mean(m["auto_accs"]) - np.mean(m["escalate_accs"])), 4),
            "vs_무작위_F1차이_평균": round(float(cvr.mean()), 4),
            "vs_무작위_95%CI": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
            "n_seeds": N_SEEDS,
        }
    print("\n=== Diamond-Forrester baseline (age/sex/cp만 사용, 학습 없음) — Stage2 모델별 ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))

    os.makedirs("_results", exist_ok=True)
    with open("_results/BASELINE_diamond_forrester.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("DONE")
