# Stage1(저비용 7개 변수) 기준 6개 모델 하이퍼파라미터 튜닝. 5-fold CV, AUROC 기준
# (F1 대신 AUROC를 쓰는 이유: 게이트는 확률의 순위/양극단 품질에 의존하므로 하드 임계값 기반
# F1보다 AUROC가 다운스트림 목적과 더 잘 맞음. 2026-07-23 논의).
import sys, os, json
sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("."))
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier

from src.preprocessing import clean_medical_noise, build_features, low_cost_columns_present

df = pd.read_csv("../data/heart_disease_uci.csv")
has_both = (~df["ca"].isna()) & (~df["thal"].isna())
df = df[has_both].reset_index(drop=True)
X, y = build_features(clean_medical_noise(df))
feature_names = list(X.columns)
low_cols = low_cost_columns_present(feature_names)
scaler = MinMaxScaler()
X_low = pd.DataFrame(scaler.fit_transform(X[low_cols]), columns=low_cols)
y_arr = y.values
print(f"Track B n={len(df)}, 저비용 변수={low_cols}")

results = {}

grid_lr = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42),
                        {"C": np.logspace(-3, 2, 15)}, cv=5, scoring="roc_auc", n_jobs=1)
grid_lr.fit(X_low, y_arr)
results["Logistic Regression"] = {"best_params": grid_lr.best_params_, "best_auroc": round(grid_lr.best_score_, 4)}

grid_xgb = GridSearchCV(XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
                         {"learning_rate": [0.01, 0.05, 0.1, 0.2], "max_depth": [2, 3, 4],
                          "n_estimators": [100, 150, 200, 300]}, cv=5, scoring="roc_auc", n_jobs=1)
grid_xgb.fit(X_low, y_arr)
results["XGBoost"] = {"best_params": grid_xgb.best_params_, "best_auroc": round(grid_xgb.best_score_, 4)}

grid_cat = GridSearchCV(CatBoostClassifier(random_state=42, verbose=False),
                         {"depth": [3, 4, 5], "learning_rate": [0.02, 0.05, 0.1], "iterations": [200, 300, 400]},
                         cv=5, scoring="roc_auc", n_jobs=1)
grid_cat.fit(X_low, y_arr)
results["CatBoost"] = {"best_params": grid_cat.best_params_, "best_auroc": round(grid_cat.best_score_, 4)}

grid_rf = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=1),
                        {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [3, 5, 10], "n_estimators": [200, 300]},
                        cv=5, scoring="roc_auc", n_jobs=1)
grid_rf.fit(X_low, y_arr)
results["Random Forest"] = {"best_params": grid_rf.best_params_, "best_auroc": round(grid_rf.best_score_, 4)}

grid_ebm = GridSearchCV(ExplainableBoostingClassifier(random_state=42),
                         {"learning_rate": [0.01, 0.02, 0.05], "max_bins": [128, 256]},
                         cv=5, scoring="roc_auc", n_jobs=1)
grid_ebm.fit(X_low, y_arr)
results["EBM"] = {"best_params": grid_ebm.best_params_, "best_auroc": round(grid_ebm.best_score_, 4)}

print(json.dumps(results, indent=2, ensure_ascii=False))
with open("_results/SCI_hpo_tuning.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("DONE")
