# 두 번째 baseline: "전통적 위험인자 개수" 규칙 (학습 없음, 저비용 7개 변수 전부 사용)
#
# HEART score(트로포닌 필요)와 Framingham(HDL·흡연 여부 필요)은 둘 다 UCI에 없는 변수가
# 필요해 그대로 재현하면 실제 공식과 다른 것을 그 이름으로 부르는 오류가 생긴다. 대신 특정
# 명명된 척도를 자처하지 않는, "전통적 위험인자가 몇 개 있는가"를 세는 단순 점수 규칙을 만든다
# — 임상에서 비공식적으로 흔히 쓰이는 방식이며, 학습 없이 저비용 7개 변수를 전부 활용한다는 점에서
# Diamond-Forrester(3개 변수만 사용)보다 더 정보량이 많은 non-ML 비교 대상이다.
#
# 위험인자 정의(각 1점, 최대 7점):
#   age>=55, 남성, 공복혈당 이상(fbs), 고혈압(trestbps>=140), 고콜레스테롤(chol>=240),
#   협심증형 흉통(cp가 typical/atypical angina), 심전도 이상(restecg != normal)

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

NPV_FLOOR, PPV_FLOOR = 0.90, 0.85
HIGH_COST_TEST_PRICE = 739353
N_SEEDS = 20
N_RANDOM_DRAWS = 200
MAX_POINTS = 7


def risk_points(row):
    p = 0
    p += int(row["age"] >= 55)
    p += int(row["sex"] == "Male")
    p += int(row["fbs"] == True)
    p += int(row["trestbps"] >= 140)
    p += int(row["chol"] >= 240)
    p += int(row["cp"] in ("typical angina", "atypical angina"))
    p += int(row["restecg"] != "normal")
    return p / MAX_POINTS  # 0~1로 정규화해 확률처럼 취급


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
    df_pt["risk_prob"] = df_pt.apply(risk_points, axis=1)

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

        idx_tr_i, idx_val_i = train_test_split(np.arange(len(train_df)), test_size=0.2, random_state=seed, stratify=train_df["target"])
        val_probs = train_df.iloc[idx_val_i]["risk_prob"].values
        val_y = train_df.iloc[idx_val_i]["target"].values
        lo, hi = find_thresholds(val_probs, val_y)

        stage1_probs = test_df["risk_prob"].values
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
    print("\n=== 전통적 위험인자 개수 baseline (저비용 7개 변수, 학습 없음) — Stage2 모델별 ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))

    os.makedirs("_results", exist_ok=True)
    with open("_results/BASELINE_risk_factor_count.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("DONE")
