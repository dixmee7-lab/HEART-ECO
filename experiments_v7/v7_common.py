# ver7 공통 모듈: 데이터, 모델, 비용 기반 컷오프 선택, 평가.
# ver6 대비 변경: (1) 고비용 검사비 = 관상동맥조영술(CPT 93458)만, (2) 컷오프 후보에 '전원 조영술(배제 0명)' 포함,
# (3) 통계적 인증·이란 코호트 제외, (4) 순절감액을 시드별 실제 FN 수로 계산.
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocessing import low_cost_completeness_mask, clean_medical_noise, build_features, low_cost_columns_present

C_HIGH = 1010.04                       # 관상동맥조영술 CPT 93458 (CMS 2026 전국 평균)
W = 1000.0                             # 침습 위해비용
L = (1 - (1 - 0.0118) ** 5) * (51211 * 3.04)  # 위음성 손실 $8,971 (5.76% x $155,681)
N_SEEDS, TEST_SIZE, KFOLD, MIN_N = 30, 0.3, 5, 25
NPV_TARGET = 0.80
CACHE = os.path.join(HERE, "_cache")
RES = os.path.join(HERE, "_results")
os.makedirs(CACHE, exist_ok=True); os.makedirs(RES, exist_ok=True)


def load():
    df = pd.read_csv(os.path.join(ROOT, "data/heart_disease_uci.csv"))
    df = df[low_cost_completeness_mask(df)].reset_index(drop=True)
    clean = clean_medical_noise(df)
    X, y = build_features(clean)
    names = list(X.columns)
    return X, y.values, low_cost_columns_present(names), names, clean


def split(y, seed):
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=TEST_SIZE, random_state=seed, stratify=y)


def choose_cutoff(p, y, L_=L, w=W, c=C_HIGH, min_n=MIN_N):
    """기대비용 Cost(t) = Σ_{p<t} L·y + (c+w)·#{p≥t} 최소인 컷오프. 배제 0명(전원 조영술, t=-inf)도 후보.
    배제를 하는 후보는 배제 인원 min_n 이상만 허용."""
    best_t, best_c = -np.inf, (c + w) * len(y)
    for t in np.unique(np.round(p, 4)):
        neg = p < t
        if int(neg.sum()) < min_n:
            continue
        cost = (L_ * y[neg]).sum() + (c + w) * int((~neg).sum())
        if cost < best_c:
            best_c, best_t = cost, t
    return best_t


def evaluate(p, y, t, L_=L, w=W, c=C_HIGH):
    neg = p < t
    n, n_ro, fn = len(y), int(neg.sum()), int(y[neg].sum())
    return {"rr": n_ro / n, "n_ro": n_ro, "fn": fn,
            "npv": (1 - fn / n_ro) if n_ro else None,
            "gross": n_ro * (c + w) / n, "net": (n_ro * (c + w) - fn * L_) / n,
            "fn_per100": 100 * fn / n}


def summarize(rows):
    """시드별 evaluate 결과 리스트 → 표 한 줄. NPV는 배제가 있는 시드만 평균, 배제 0명 시드는 따로 셈."""
    npvs = [r["npv"] for r in rows if r["npv"] is not None]
    return {"배제율(%)": round(100 * np.mean([r["rr"] for r in rows]), 2),
            "NPV(%)": round(100 * np.mean(npvs), 2) if npvs else None,
            "목표달성": sum(v >= NPV_TARGET for v in npvs),
            "배제0명_시드": sum(r["npv"] is None for r in rows),
            "총절감액": round(np.mean([r["gross"] for r in rows]), 2),
            "순절감액": round(np.mean([r["net"] for r in rows]), 2),
            "순절감액_SD": round(np.std([r["net"] for r in rows], ddof=1), 2),
            "100명당_놓친환자": round(np.mean([r["fn_per100"] for r in rows]), 2)}


def make_models(group):
    import SCI_stage1_lowcost as m
    if group == "classic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        from catboost import CatBoostClassifier
        from interpret.glassbox import ExplainableBoostingClassifier
        return {
            "LR": lambda s: LogisticRegression(**m.LR_PARAMS),
            "XGBoost": lambda s: XGBClassifier(**m.XGB_PARAMS),
            "CatBoost": lambda s: CatBoostClassifier(iterations=200, depth=3, learning_rate=0.01, random_state=42, verbose=False, allow_writing_files=False),
            "RF": lambda s: RandomForestClassifier(n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=42, n_jobs=1),
            "EBM": lambda s: ExplainableBoostingClassifier(random_state=42, learning_rate=0.01),
        }
    from tabpfn import TabPFNClassifier
    from tabicl import TabICLClassifier
    from sklearn.feature_selection import SelectKBest, f_classif

    # 2026-10-14: SMOTE 제거 — 양성 비율이 이미 약 51%이고, 원핫 칸에 일반 SMOTE를 쓰면 존재할 수 없는 값(성별 0.4 등)이 생김.
    # 이전 결과는 _cache/{TabPFN,TabICL}_smote.npz 에 보관.
    class Pretrained:  # 입력 12칸 중 F-검정 상위 7칸 선택 + 앙상블 32개 (학습 fold 안에서만)
        def __init__(self, ctor, seed): self.ctor, self.seed = ctor, seed
        def fit(self, X_, y_):
            X_ = np.asarray(X_, dtype=np.float32)
            self.sel = SelectKBest(f_classif, k=7).fit(X_, y_)
            self.m = self.ctor().fit(self.sel.transform(X_), y_); return self
        def predict_proba(self, X_):
            return self.m.predict_proba(self.sel.transform(np.asarray(X_, dtype=np.float32)))

    return {
        "TabPFN": lambda s: Pretrained(lambda: TabPFNClassifier(device="cpu", random_state=s, n_estimators=32), s),
        "TabICL": lambda s: Pretrained(lambda: TabICLClassifier(device="cpu", n_estimators=32), s),
    }


MODELS7 = ["LR", "XGBoost", "CatBoost", "RF", "EBM", "TabPFN", "TabICL"]


def load_cache(model, shuffle=False):
    d = np.load(os.path.join(CACHE, f"{model}{'_shuffle' if shuffle else ''}.npz"), allow_pickle=True)
    cv = lambda a, t: [np.asarray(x, dtype=t) for x in a]
    return cv(d["oof"], float), cv(d["test"], float), cv(d["itr"], int), cv(d["ite"], int)
