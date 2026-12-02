# Design Ref: dev-code-organization.design.md §3.2 — shared preprocessing module
# Extracted from heart_disease.ipynb (= heart_screening_analysis_5.ipynb) to remove
# duplication across experiments/*.ipynb (Plan FR: dev-code-organization CR-01).

import pandas as pd

# Plan Ref: heart-eco-model-upgrade.plan.md FR-04 — low-cost vs high-cost column split,
# used to build the low-cost-only model that directly tests the core hypothesis.
# Threshold: 28,000원 = WHO catastrophic-expenditure fraction (40%) applied literally to
# the domestic 1st-income-quintile monthly medical budget (~70,000원) — see docx cost
# methodology note. Re-derived 2026-07-18 after review found the previous 50,000원 line
# was not actually the output of this formula (0.4 * 70,000 = 28,000, not 50,000) and
# happened to sit just above the treadmill test's 48,873원, which is not defensible.
# Confirmed consistent with src/efficiency_index.py REFINED_COSTS: LOW_COST_COLS max is
# 21,416원, HIGH_COST_COLS min is 48,873원 — wide gap, no variable near the 28,000원 line.
#
# 2026-09-02: chol(콜레스테롤)을 LOW_COST_COLS에서 제거. Switzerland 코호트 123/123(100%),
# VA Long Beach 49/200(24.5%)이 chol=0으로 기록되어 있는데, 이는 실측값이 아니라 "미측정을
# 0으로 코딩"한 것으로 확인됨(해당 두 기관에서만 발생, Cleveland/Hungary는 0건). 결측(NaN)이
# 아니라 sentinel value라서 기존 skew-impute 로직이 걸러내지 못하고 그대로 학습에 들어가
# 모델을 오염시킴. 대체 임퓨테이션도 Switzerland 123명 전원에게 동일 값을 채우는 것과 다름없어
# 사실상 정보가 없는 것과 같으므로, 변수를 아예 제외하는 쪽이 더 정직한 선택.
LOW_COST_COLS = [
    "age", "sex", "cp", "trestbps", "fbs", "restecg",
]
HIGH_COST_COLS = ["chol", "thalch", "exang", "oldpeak", "slope", "ca", "thal"]


def low_cost_completeness_mask(df: pd.DataFrame) -> pd.Series:
    """저비용변수 6개(chol 제외)가 전부 결측 없는 환자만 True.

    2026-09-02: 기존 has_both(ca/thal 결측 없음) 필터는 헤드라인 캐스케이드 파이프라인이
    전혀 쓰지 않는 변수(ca/thal) 기준으로 921명 중 621명을 불필요하게 버리고 있었음
    (Stage1은 LOW_COST_COLS만 쓰고, Stage2는 ML 모델이 아니라 실제 라벨 num을 그대로
    드러내는 것뿐이라 ca/thal이 필요 없음 - num 결측은 920명 중 0건). 이 필터로 교체하면
    299명 -> 771명으로 표본이 늘어난다. ca/thal이 실제로 입력 피처로 쓰이는 5.1절
    사전검증(저비용 vs 전체변수 비교)만은 여전히 has_both 필터를 그대로 써야 한다
    (그 비교는 ca/thal 실측값이 있는 환자로만 가능한, 구조상 못 늘어나는 비교).
    """
    return df[LOW_COST_COLS].notna().all(axis=1)

NUM_COLS_SKEW_IMPUTE = ["trestbps", "chol", "thalch", "oldpeak"]
CAT_COLS_MODE_IMPUTE = ["fbs", "restecg", "exang", "slope"]


def clean_medical_noise(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduces the noise-removal logic from heart_disease.ipynb exactly.

    ca/thal missingness is preserved as its own category ('Missing') rather than
    imputed — this is the "information acquisition cost barrier" interpretation
    central to the Efficiency Index (see heart-eco-model-upgrade.plan.md Background).
    """
    df = df.copy()

    for col in ["ca", "thal"]:
        df[col] = df[col].astype(object)
        df[col] = df[col].fillna("Missing")

    for col in NUM_COLS_SKEW_IMPUTE:
        if df[col].skew() > 1:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mean())

    for col in CAT_COLS_MODE_IMPUTE:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def build_features(df: pd.DataFrame):
    """One-hot encodes cleaned data and splits into X (features) / y (binary target).

    Drops 'id' (patient identifier) and 'dataset' (site/institution confounder) —
    see the 2026-07-09 data-dictionary audit note in heart-eco-model-upgrade.plan.md.
    """
    df_final = pd.get_dummies(df.drop(["id", "dataset"], axis=1))
    X = df_final.drop("num", axis=1)
    y = df_final["num"].apply(lambda x: 1 if x > 0 else 0)
    return X, y


def low_cost_columns_present(df_final_columns) -> list[str]:
    """Returns the subset of one-hot-encoded columns that originate from LOW_COST_COLS.

    Used by experiments/03_low_cost_only.ipynb (FR-04) to select a low-cost-only
    feature matrix without hardcoding one-hot column names in every notebook.
    """
    return [
        c for c in df_final_columns
        if any(c == low or c.startswith(low + "_") for low in LOW_COST_COLS)
    ]
