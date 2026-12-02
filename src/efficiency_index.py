# 비용표 v2 (2026-07-14): 실제 2026년 HIRA 요양급여비용 고시(보건복지부 고시 제2025-208호)
# 원문 PDF(https://www.hira.or.kr/ebooksc/2026/02/BZ202602273023260.pdf)에서 직접 조회한
# 행위코드·상대가치점수를 근거로 재산정. 환산계수는 Z-Alizadeh Sani 비용표와 동일하게
# 종합병원 92.18원/점(83.8원 × 종별가산율 10%) 적용.
#
# 기존 v1(REFINED_COSTS)은 근거 문서 없이 추정한 값이었고, 실제 고시 대비 오차가 컸다:
#   - chol: 기존 15,000원 → 실제 1,776원 (약 8배 과대평가, 누-261가 총콜레스테롤 19.27점)
#   - ca: 기존 200,000원 → 실제 520,868원 (2.6배 과소평가, 다-267 관상동맥조영술 5650.55점)
#   - thal: 기존 100,000원 → 실제 169,612원 (1.7배 과소평가, 다-329나(2) 심근SPECT 운동부하 1840.01점)
#   - thalch/exang/oldpeak/slope: 기존엔 각각 따로 15,000~30,000원을 매겼으나, 실제로는
#     전부 동일한 운동부하심전도(Treadmill, 나-725나(2), 530.19점=48,873원) 검사 하나에서 파생됨
#   - age/sex/cp/trestbps: 전부 동일한 초진 진찰료(가-1, 232.33점=21,416원)에 포함되며 단독 수가 없음
#   - fbs: 실제 누-302나 당검사 16.26점=1,499원, restecg: 나-725가 12유도ECG 104.17점=9,602원

_RATE = 92.18  # 원/점 (종합병원, 종별가산율 10% 적용)

REFINED_COSTS = {
    # 초진 진찰료(가-1, AA156, 232.33점=21,416원)에 포함 — 단독 수가 없음
    "age": 21416, "sex_Male": 21416, "sex_Female": 21416,
    "cp_asymptomatic": 21416, "cp_atypical angina": 21416, "cp_non-anginal": 21416, "cp_typical angina": 21416,
    "trestbps": 21416,

    # 당검사(누-302나, D3022, 16.26점=1,499원)
    "fbs": 1499,

    # 총콜레스테롤(누-261가, D2611, 19.27점=1,776원)
    "chol": 1776,

    # 표준 12유도 심전도(나-725가, E6541, 104.17점=9,602원)
    "restecg_lv hypertrophy": 9602, "restecg_normal": 9602, "restecg_st-t abnormality": 9602,

    # 운동부하심전도 Treadmill(나-725나(2), E6543, 530.19점=48,873원) — thalch/exang/oldpeak/slope 공유
    "thalch": 48873, "oldpeak": 48873, "exang": 48873,
    "slope_downsloping": 48873, "slope_flat": 48873, "slope_upsloping": 48873,

    # 심근 단일광자전산화단층촬영 운동부하(다-329나(2), 1840.01점=169,612원) — thal(탈륨 스트레스)
    "thal_fixed defect": 169612, "thal_normal": 169612, "thal_reversable defect": 169612, "thal_Missing": 1,

    # 관상동맥조영술(다-267, HA670, 5650.55점=520,868원)
    "ca_0.0": 520868, "ca_1.0": 520868, "ca_2.0": 520868, "ca_3.0": 520868, "ca_Missing": 1,
}

# 캐스케이드 비용절감 계산용: 2차 정밀검사(ca+thal) 1세트 실제 비용
HIGH_COST_TEST_PRICE_V2 = REFINED_COSTS["ca_0.0"] + REFINED_COSTS["thal_normal"]  # 690,480원

DEFAULT_COST_FOR_UNDEFINED = 21416  # 미정의 변수는 기본 진찰료 수준으로 설정


def compute_efficiency(raw_importances, features):
    """Returns a DataFrame with Feature / Raw_Importance / Efficiency_Index columns.

    raw_importances: array-like aligned with `features` (e.g. np.mean(np.abs(model.coefs_[0]), axis=1)
                      for an MLP, or permutation_importance(...).importances_mean for other models).
    features: iterable of column names aligned with raw_importances.
    """
    import pandas as pd

    rows = []
    for imp, name in zip(raw_importances, features):
        cost = REFINED_COSTS.get(name, DEFAULT_COST_FOR_UNDEFINED)
        rows.append({
            "Feature": name,
            "Raw_Importance": imp,
            "Efficiency_Index": imp / cost,
        })
    return pd.DataFrame(rows)
