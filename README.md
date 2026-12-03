# HEART-ECO ver11 분석 코드

논문 "저비용 임상정보 기반 관상동맥조영술 선별로 절감 가능한 비용 평가 — 위음성 손실과 침습 위해를 반영한 비용 기반 생략 기준"의 분석 코드입니다. (2026-12-03 판)

## 자료

| 경로 | 내용 |
|---|---|
| `data/heart_disease_uci.csv` | UCI Heart Disease 4개 기관 920명 (doi:10.24432/C52P4X). 기관 라벨 1건 정정본 |
| `data/v6_tables_3_4.json` | 논문 부록 표 A1(저비용 대 전체 변수)의 값. 이전 단계에서 만든 값이며 생성 스크립트는 들어 있지 않음 |

- **기관 라벨 정정:** id=304는 이전 CSV에서 Cleveland로 표기돼 있었으나, UCI 공식 처리 파일(`processed.hungarian.data`)의 첫 행과 같은 환자라 Hungary로 정정했습니다. 정정 후 기관별 인원은 클리블랜드 303, 헝가리 294, 스위스 123, VA 200명입니다.
- **정정의 영향:** 모형 입력에는 기관이 들어가지 않아 주 분석의 입력과 결과는 바뀌지 않습니다. 바뀌는 것은 기관 제외 교차검증뿐입니다.
- **확인 방법:** `experiments_v7/v7_uci_check.py`로 UCI 공식 파일과 행별로 대조할 수 있습니다. 정정 전 CSV는 920명 × 11개 임상 필드가 모두 일치하고 기관 라벨만 1건(id=304) 달랐습니다. 이 저장소의 정정본을 대조하면 기관 라벨까지 불일치 0건입니다.
- **CSV SHA-256:** `67550074bf045e43d450ed25bc7a8e2dc35ccdf5321c0f506cbef4e01cb39bba`

## 폴더 구성

| 경로 | 내용 | 논문 위치 |
|---|---|---|
| `src/preprocessing.py` | 저비용 6개 변수 완전사례 선택, 결측 처리, 원핫 인코딩 | II-1 |
| `experiments/` | 모형 설정(`SCI_stage1_lowcost.py`), 이전 탐색 스크립트(`SCI_hpo_tuning.py`), Diamond-Forrester·위험인자 개수 | 표 3, 부록 A3 |
| `experiments_v7/v7_common.py` | 비용 상수(L, w, c_high), 분할, 컷오프 선택(식 3), 평가 함수, 모형 정의 | II-2~5 |
| `experiments_v7/v7_cache.py` | 7개 모형 × 30개 분할의 예측확률 → `_cache/*.npz` | |
| `experiments_v7/v7_analyze.py` | 주 결과, 요인별 비교, 손익분기 임계값, 임상규칙, L·w 민감도, 확률 왜곡, DCA, 라벨 셔플 → `v7_results.json` | 표 5, III-2, 부록 A2~A5 |
| `experiments_v7/v7_review.py` | 보정 신뢰구간, 진단 코드 분포, 재보정, 결측 민감도, (정정 전) 기관 제외 교차검증 → `v7_review.json` | 표 5, III-3, 부록 A6·A7 |
| `experiments_v7/v7_review2.py` | 정확한 컷오프 비교, 위음성 고유 환자, 왜곡 확률의 재보정, 컷오프 라벨까지 섞은 셔플 → `v7_review2.json` | III-1, 부록 A2·A5 |
| `experiments_v7/v7_review3.py` | 100명당 위음성·민감도, 직접의료비 L($2,220·$4,870), w 분석 두 가지 → `v7_review3.json` | 표 5, 표 6, III-2 |
| `experiments_v7/v7_loso_v2.py` | 기관 라벨 정정 후 기관 제외 교차검증(스위스 포함, 표준 5개 모형 재학습). NPV 정확 이항 구간, 순절감 부트스트랩 구간, RF 내부 분할 시드 0~9 민감도 → `v7_loso_v2.json`, 기관별 교차적합·평가 예측값과 컷오프 → `_cache/loso_v2_preds.npz` | 표 7, 표 A9-1, 표 A9-2 |
| `experiments_v7/v7_review4.py` | 30개 분할에서 고른 컷오프 분포, 보정 기울기·절편, 순절감 구성(수가 회피·위해비용 회피·위음성 손실) → `v7_review4.json` | 표 5 각주, 표 A10 |
| `experiments_v7/v7_lr3.py` | 연령·성별·흉통 3변수 LR과 6변수 LR 비교 → `v7_lr3.json` | 표 A3-1 |
| `experiments_v7/v7_table4.py` | 관측값 기준 대상자 특성(콜레스테롤·혈압 0은 이 표에서만 결측 처리, 안정시 심전도 포함) → `table4_observed.json` | 표 4 |
| `experiments_v7/v7_sex.py` | 성별 결과(반복 판정 합산, 질환 판정 중 생략 비율, 고유 환자 수) → `v7_sex.json` | 표 A8 |
| `experiments_v7/v7_review5.py` | 같은 분할에서 비용 기반 컷오프와 손익분기 임계값의 순절감액 짝 차이(보정 CI), 임상규칙의 환자군별 평가(유증상 30~69세·무증상), 직접의료비 L의 기간 구분과 전원 생략 비교값, 표 A3-1·표 4 주석 확인값 → `v7_review5.json` (`_cache`만 사용). 이 JSON은 값을 소수 둘째 자리로 반올림해 저장하므로 표시용으로만 씁니다. 임상규칙 환자군별 값은 `v7_review6.json`으로 대체되었습니다 | 표 6 주석, III-3, 표 A11 |
| `experiments_v7/v7_review6.py` | 임상규칙 3종의 컷오프 후보를 반올림한 경우와 반올림하지 않은 원점수 경계로 비교(전체·유증상 30~69세·무증상·유증상 연령 범위 밖, 전체 컷오프 적용과 집단 내 재분할). 평균은 원정밀도로 저장 → `v7_review6.json` (`_cache`의 분할만 사용, 재학습 없음) | 표 A3-1, 표 A3-2, IV 한계 |
| `experiments_v7/v7_review7.py` | RF 손익분기 판정의 재보정 전후·왜곡 조건별 비교, 반올림으로 빠진 점수 경계 수, 완전사례 선택 전후 질환자 수 → `v7_review7.json` (재학습 없음) | II-1, III-3, 부록 A2, IV 한계 |
| `experiments_v7/v7_sens_data.py` | 동일 기록 2쌍의 한 행(id 406, 908)과 혈압 0 기록(id 754)을 빼고 내부 학습 폴드별로 척도화해 7개 모형 재학습, 원래 방식 재현 점검 포함 → `v7_sens_data.json`, 예측값 → `_cache/sens_data_*.npz` | 표 A12, IV 한계 |
| `experiments_v7/v7_uci_check.py` | 정정 CSV와 UCI 공식 처리 파일의 행별 대조 | II-1 |
| `experiments_v7/v7_figs.py`, `v7_fig1_pipeline.py` | 그림 1~5, 그림 A4 | |

## 실행 순서

`experiments_v7` 폴더에서 실행합니다.

```bash
pip install -r ../requirements.txt

# 1) 예측확률 (이미 _cache에 있으므로 다시 돌릴 필요는 없음)
python3 v7_cache.py classic            # LR, XGBoost, CatBoost, RF, EBM
python3 v7_cache.py pre                # TabPFN, TabICL (수십 분)
python3 v7_cache.py classic_shuffle    # 라벨 셔플용

# 2) _cache만 쓰는 분석 (몇 분)
python3 v7_analyze.py
OMP_NUM_THREADS=1 python3 v7_review.py --cache-only
OMP_NUM_THREADS=1 python3 v7_review2.py
OMP_NUM_THREADS=1 python3 v7_review3.py
python3 v7_table4.py
python3 v7_sex.py
OMP_NUM_THREADS=1 python3 v7_review4.py
OMP_NUM_THREADS=1 python3 v7_lr3.py    # LR만 다시 학습 (몇 초)
OMP_NUM_THREADS=1 python3 v7_review5.py
python3 v7_review6.py
python3 v7_review7.py

# 3) 재학습이 필요한 분석 (표준 5개 모형, 수십 분)
OMP_NUM_THREADS=1 python3 v7_review.py      # 결측 민감도
OMP_NUM_THREADS=1 python3 v7_loso_v2.py     # 기관 제외 교차검증
OMP_NUM_THREADS=1 python3 v7_sens_data.py   # 자료 처리 민감도, 표준 5개 모형 + LR 분해
OMP_NUM_THREADS=1 python3 v7_sens_data.py pre   # 같은 분석의 TabPFN·TabICL (약 1시간, 결과를 JSON에 덧붙임)

# 4) 그림
python3 v7_figs.py --results
python3 v7_fig1_pipeline.py

# (선택) UCI 공식 파일 대조: https://archive.ics.uci.edu/dataset/45/heart+disease 를 받아 푼 폴더를 지정
python3 v7_uci_check.py <UCI 폴더> ../data/heart_disease_uci.csv
```

xgboost와 torch를 한 프로세스에서 함께 불러오면 macOS에서 OpenMP 충돌이 날 수 있어 `classic`과 `pre`를 나눠 실행합니다. Windows에서는 JSON을 열 때 UTF-8을 지정해야 할 수 있습니다.

## 표별 재현 경로

| 논문 위치 | 저장 결과 | 저장 예측값으로 다시 집계 | 원자료에서 재학습 |
|---|---|---|---|
| 표 5, III-1, 부록 A2·A4·A5 | `v7_results.json`, `v7_review*.json` | `v7_analyze.py`, `v7_review2~4.py` (`_cache/*.npz`) | `v7_cache.py classic`/`pre` |
| 표 6, III-2 | `v7_review3.json`, `v7_review5.json` | `v7_review3.py`, `v7_review5.py` | `v7_cache.py` |
| 표 7, 표 A9-1 | `v7_loso_v2.json` | `_cache/loso_v2_preds.npz`의 기관별 예측값과 컷오프 (저장값만 있고, 스크립트는 다시 학습) | `v7_loso_v2.py` |
| 표 A9-2 | `v7_loso_v2.json`의 `RF_내부분할시드` | (내부 분할 시드별 교차적합 예측값은 저장하지 않음) | `v7_loso_v2.py` |
| 표 A3-1, 표 A3-2 | `v7_review6.json`, `v7_lr3.json` | `v7_review6.py` (규칙 점수는 원자료에서 바로 계산) | LR 3변수·6변수만 `v7_lr3.py` |
| 표 A1 | `data/v6_tables_3_4.json` | (불가) | (생성 스크립트 없음) |
| 부록 A2 재보정 판정 비교 | `v7_review7.json` | `v7_review7.py` | `v7_cache.py classic` |
| 표 A6 | `v7_review.json` | (불가) | `v7_review.py` |
| 표 A8 | `v7_sex.json` | `v7_sex.py` | `v7_cache.py` |
| 표 A10 | `v7_review4.json` | `v7_review4.py` | `v7_cache.py` |
| 표 A11 | `v7_review5.json` | `v7_review5.py` | `v7_cache.py` |
| 표 A12 | `v7_sens_data.json` | `_cache/sens_data_*.npz` (저장값만 있고, 스크립트는 다시 학습) | `v7_sens_data.py`, `v7_sens_data.py pre` |

## 주요 설정

- 비용: c_high = $1,010.04 (CPT 93458, 2026년 1월 Medicare 비시설 기준), w = $1,000, L = 5.76% × $155,681 = $8,971. 물가 환산 배수 3.04는 CPI-U 1986년 연평균 109.6에 대한 2026년 추정치 333.2의 비입니다.
- 분할: 30개 무작위 분할(시드 0~29), 학습 70% / 평가 30%, 라벨 층화
- 컷오프: 학습 자료의 5-fold 교차적합 확률로 기대비용 Cost(λ)가 최소인 λ를 선택합니다. 후보는 교차적합 확률을 소수 넷째 자리로 반올림한 고유값과 '전원 조영술'이고, 생략 인원 25명 이상만 허용하며, 비용이 같으면 작은 λ를 고릅니다. 임상규칙(부록 A3)은 점수 값이 몇 개뿐이어서 반올림하지 않은 점수 고유값을 후보로 씁니다(`v7_review6.py`).
- 사전학습 모형: F-검정으로 예측변수 12개 중 7개를 선택하고, 앙상블 32개, 오버샘플링 없음

## 알려진 제한

- 기계학습 7개 모형은 컷오프 후보를 반올림해, 모든 확률 경계를 쓴 경우와 모형별 3~9개 분할에서 판정이 다릅니다. 순절감액 차이는 최대 $3.3이고, 영향은 `v7_review2.json`의 `정확컷오프`에 있습니다.
- `v7_analyze.py`의 임상규칙 결과(`v7_results.json`의 `임상규칙`)와 `v7_review5.py`의 환자군별 결과는 반올림 후보로 계산한 이전 값입니다. 반올림 때문에 일부 점수 경계가 후보에서 빠졌습니다(771명 전체 기준 Genders 내부 경계 169개 중 58개, 위험인자 개수 7개 중 3개, `v7_review7.json`). 논문의 표 A3-1·A3-2는 `v7_review6.json`의 원점수 값을 쓰며, 반올림 값은 비교 열에 남겼습니다.
- 주 분석의 스케일러는 교차적합 전에 학습 자료 전체로 적합합니다. 내부 학습 폴드별로 적합한 민감도는 `v7_sens_data.py`(표 A12)에 있습니다.
- 하이퍼파라미터는 고정값이며, 그 값을 정한 이전 탐색의 기록은 없습니다(`SCI_hpo_tuning.py`의 결과는 다른 대상 299명의 탐색이라 최종 설정과 다름).
- 자료에 id 외 모든 변수가 같은 기록 2쌍(id 405/406, 860/908)과 안정 시 혈압 0 기록 1건(id 754)이 남아 있습니다. 같은 환자인지는 확인할 수 없습니다. 세 행을 뺀 민감도는 표 A12에 있습니다.
- 기관 제외 교차검증은 기관마다 시드 0으로 한 번 학습한 결과입니다. 컷오프를 고르는 내부 분할 시드에 따라 결과가 달라지며(표 A9-2), 특히 VA는 순절감액의 부호가 바뀝니다.
- 다른 운영체제나 라이브러리 버전에서 다시 학습하면 일부 모형(CatBoost, RF 등)의 분할별 생략 인원이 달라질 수 있습니다. 논문 수치는 동봉한 `_cache`와 `requirements.txt`의 버전을 기준으로 재현됩니다.

## 확인 사항

- 동봉한 `_cache`로 2)의 스크립트를 다시 실행하면 `_results`의 JSON과 정확히 같게 나오는 것을 확인했습니다(2026-11-14).
- 사전학습 모형(TabPFN, TabICL)은 실행 환경에 따라 예측값이 미세하게 다를 수 있습니다. 이 환경에서는 `v7_sens_data.py pre`의 원래 방식 재현 점검이 주 결과와 같았습니다(2026-11-24).
- `v7_cache.py`는 `_cache`의 기존 예측값을 덮어쓰므로, 다시 학습할 때는 별도 복제본에서 실행하십시오.
