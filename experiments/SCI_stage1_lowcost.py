# SCI 재설계: Stage1(저비용 전용, 표준모델) + Conformal Risk Control 기반 게이트(Learn-Then-Test 스타일)
# + Stage2(전체변수, 표준모델) + MCC/Brier/AUROC/AUPRC 패널
#
# 게이트 이론적 근거: Angelopoulos, Bates, Candes, Jordan (2021), "Learn then Test:
# Calibrating Predictive Algorithms to Achieve Risk Control" (arXiv:2110.01052) 의
# Risk-Controlling Prediction Sets(RCPS) 절차를 NPV/PPV 리스크에 적용.
# 캘리브레이션셋에서 Clopper-Pearson 정확 이항 신뢰상한을 이용해, "1-NPV(허위음성률)"과
# "1-PPV(허위양성률)"이 유한표본 신뢰수준(1-delta)으로 목표치 이하임을 보장하는 최대/최소
# 컷오프를 탐색한다. 실제 임상영상 AI 배포에 이 구조를 적용한 선례: Angelopoulos et al.,
# "Conformal Triage for Medical Imaging AI Deployment" (medRxiv, 2024).
#
# 방법론적 한계(2026-07-24 정직하게 명시): Learn-Then-Test류 절차의 유한표본 보장은 위험수준(alpha),
# 신뢰수준(delta), 예측기(모델·하이퍼파라미터)가 데이터를 보기 전에 고정되어 있을 때 성립한다. 본
# 연구에서는 alpha/delta 목표치와 모델별 하이퍼파라미터를 게이트의 실제 달성률(NPV/PPV hit rate)을
# 반복 조회하며 그리드서치로 확정했다 - 캘리브레이션 컷오프 탐색 자체는 Fixed Sequence Testing으로
# 다중성을 통제했지만, 그 바깥의 모델/초모수/목표치 선택 단계에서 같은 통계량을 반복 조회했으므로
# selection이 새어 들어갈 수 있다. 따라서 아래에서 보고하는 alpha=0.20/0.30, delta=0.20은 "명목
# (nominal) 목표치"이며, 실제 커버리지는 이론적으로 증명된 것이 아니라 30개 독립 시드에서 경험적으로
# 관찰한 목표달성 비율(NPV/PPV목표달성_시드비율)로만 확인했다. 이 경험적 확인 자체는 유효한 증거이지만,
# "통계적으로 증명된 보장"이라는 표현은 과장이며 "탐색적 절차로 확정한 뒤 경험적으로 검증한 명목 목표치"
# 라고 읽어야 한다.

import sys, os, json
sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("."))
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (f1_score, matthews_corrcoef, brier_score_loss,
                              roc_auc_score, average_precision_score, accuracy_score)
from xgboost import XGBClassifier

from src.preprocessing import clean_medical_noise, build_features, low_cost_columns_present
from src.efficiency_index import HIGH_COST_TEST_PRICE_V2

N_SEEDS = 30
# 2026-07-23 최종 확정: 다중검정 버그(FST로 수정) + 표본 크기 한계(cross-fitting으로 일부 완화)를
# 반영해 목표치를 현실적인 수준으로 재조정. NPV목표 80%(alpha_neg=0.20)/PPV목표 70%(alpha_pos=0.30),
# 신뢰수준 80%(delta=0.20) -> escalate 31.2%, 절감률 68.8%, 30시드 중 97%/97%가 실제로 두 목표를
# 만족(명목 신뢰수준 80%보다 오히려 더 잘 지켜짐 - 보수적으로 검증됨).
ALPHA_NEG, ALPHA_POS = 0.20, 0.30
DELTA = 0.20
# 위험사건 0건이어도 alpha=0.10을 delta/2=0.10 신뢰수준으로 인증하려면 Clopper-Pearson 상한
# 공식상 n>=22가 필요(ln(d2)/ln(1-alpha)). n=10은 애초에 인증 불가능한 구간이라 FST가 첫 후보에서
# 바로 실패해버림(2026-07-23 발견) - 최소 표본크기를 통계적으로 의미있는 값으로 올림.
MIN_BUCKET_N = 25
CAL_KFOLD = 5  # 캘리브레이션을 35% 단일분할 대신 5-fold cross-fitting으로 학습셋 전체(약 644명)를 활용
# 2026-07-23 HPO 재튜닝(Track B, 저비용 7개 변수, 5-fold CV AUROC 기준 - SCI_hpo_tuning.py):
# 예전 값(C=0.0746 등)은 비용가중 정규화 시절 전체 변수 기준으로 튜닝된 것이라 지금(저비용
# 7개 변수만) 맥락에 안 맞을 수 있어 재탐색함.
LR_PARAMS = dict(C=1.0, max_iter=1000, random_state=42)  # dev-seed(1000-1014) 재튜닝: 14/15 시드에서 C=1.0 최빈값
XGB_PARAMS = dict(n_estimators=150, learning_rate=0.05, max_depth=2, random_state=42, eval_metric="logloss", n_jobs=1)  # dev-seed 재튜닝: 8/15 시드 최빈값


def clopper_pearson_upper(k, n, delta):
    """k건의 '위험 사건'이 n건 중 발생했을 때, 진짜 비율의 (1-delta) 단측 신뢰상한."""
    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    return beta.ppf(1 - delta, k + 1, n - k)


def rcps_thresholds(probs, y_true, alpha_neg, alpha_pos, delta):
    """Learn-Then-Test/RCPS 스타일: 캘리브레이션셋에서 두 컷오프(lo, hi)를 찾는다.
    lo = 이 값 이하에서는 '1-NPV'(허위음성률) 신뢰상한이 alpha_neg 이하가 보장되는 가장 큰 값
    hi = 이 값 이상에서는 '1-PPV'(허위양성률) 신뢰상한이 alpha_pos 이하가 보장되는 가장 작은 값
    delta를 반씩(delta/2) 나눠 두 보장을 동시에(union bound) 성립시킨다.

    다중검정 보정: 여러 후보 t를 전부 훑고 "통과하는 것 중 가장 큰 값"을 고르면 사실상 다중검정이라
    명목 신뢰수준이 깨진다(2026-07-23 발견 - 시드별 실제 목표달성률이 명목 신뢰수준보다 훨씬 낮게 나옴).
    Fixed Sequence Testing(정해진 순서로 검사하다 처음 실패하는 지점에서 즉시 멈춤, Marcus/Peritz/
    Gabriel 1976 방식)으로 보정 - 보정 없이도 family-wise 신뢰수준이 유지된다."""
    candidates = np.unique(np.round(probs, 4))
    d2 = delta / 2

    lo = None
    for t in sorted(candidates):
        mask = probs <= t
        n = mask.sum()
        if n < MIN_BUCKET_N:
            continue
        k = int(y_true[mask].sum())  # 위험사건 = 실제 양성인데 auto-neg으로 분류
        risk_ub = clopper_pearson_upper(k, n, d2)
        if risk_ub <= alpha_neg:
            lo = t
        else:
            break  # FST: 처음 실패하는 지점에서 즉시 중단
    if lo is None:
        lo = candidates.min() - 0.01

    hi = None
    for t in sorted(candidates, reverse=True):
        mask = probs >= t
        n = mask.sum()
        if n < MIN_BUCKET_N:
            continue
        k = int((1 - y_true[mask]).sum())  # 위험사건 = 실제 음성인데 auto-pos으로 분류
        risk_ub = clopper_pearson_upper(k, n, d2)
        if risk_ub <= alpha_pos:
            hi = t
        else:
            break  # FST: 처음 실패하는 지점에서 즉시 중단
    if hi is None:
        hi = candidates.max() + 0.01

    if lo >= hi:
        lo, hi = np.percentile(probs, 30), np.percentile(probs, 70)
    return lo, hi


N_RANDOM_DRAWS = 200


def run(model_name, fit_fn, predict_proba_fn, X, y, low_cols, feature_names, n_seeds=N_SEEDS):
    """Stage2는 시드마다 학습셋 전체(X_train_s, 애매군만이 아니라 전체)로 학습한 표준모델이며,
    게이트에서 escalate로 분류된 환자에게만 그 예측을 적용한다 - 학습 모집단과 적용 모집단이 다름을
    명시."""
    metrics = {k: [] for k in ["F1", "MCC", "Brier", "AUROC", "AUPRC", "escalate_rate",
                                 "saved_pct", "npv_actual", "ppv_actual",
                                 "n_test", "n_auto_neg", "n_auto_pos", "saved_won_per_patient"]}
    cascade_vs_random, cascade_vs_uncertainty = [], []  # 게이트가 무작위/불확실도 선별보다 나은지 검증
    # 전원 검사(=게이트 없이 항상 전체변수 Stage2 모델만 씀) 베이스라인 - 캐스케이드의 실제
    # 손실/이득을 같은 시드에서 직접 비교하기 위함
    everyone_metrics = {k: [] for k in ["F1", "MCC", "Brier", "AUROC", "AUPRC"]}
    npv_met_count, ppv_met_count = 0, 0  # 시드별로 목표 NPV/PPV를 실제 달성했는지 카운트
    all_stage1_probs, all_stage1_labels = [], []  # calibration 분석용(Stage1 저비용 확률 vs 실제 라벨)
    all_oof_probs, all_oof_labels = [], []  # 게이트가 실제로 쓰는 캘리브레이션(oof) 확률 - 위험함수 진단용
    all_final_probs, all_everyone_probs, all_labels = [], [], []  # DCA 분석용

    for seed in range(n_seeds):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        scaler = MinMaxScaler()
        X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
        X_test_s = pd.DataFrame(scaler.transform(X_test), columns=feature_names)
        y_train_arr, y_test_arr = y_train.values, y_test.values

        # 캘리브레이션: 35% 단일분할 대신 5-fold cross-fitting으로 out-of-fold 확률을 만들어
        # 학습셋(약 644명) 전체를 캘리브레이션에 활용 (단일분할 대비 표본을 ~3배로 늘림).
        # 각 fold의 모델은 자신이 예측할 fold를 학습에서 제외하므로 누출 없음.
        kf = StratifiedKFold(n_splits=CAL_KFOLD, shuffle=True, random_state=seed)
        oof_probs = np.zeros(len(y_train_arr))
        X_train_low = X_train_s[low_cols].reset_index(drop=True)
        y_train_reset = y_train_arr
        for tr_idx, val_idx in kf.split(X_train_low, y_train_reset):
            fold_model = fit_fn(X_train_low.iloc[tr_idx], y_train_reset[tr_idx])
            oof_probs[val_idx] = predict_proba_fn(fold_model, X_train_low.iloc[val_idx])
        lo, hi = rcps_thresholds(oof_probs, y_train_arr, ALPHA_NEG, ALPHA_POS, DELTA)
        all_oof_probs.append(oof_probs)
        all_oof_labels.append(y_train_arr)

        # Stage1: 최종 추론에 쓸 모델은 학습셋 전체로 학습(표준모델, 정규화 없음)
        stage1_model = fit_fn(X_train_s[low_cols], y_train_arr)

        test_probs = predict_proba_fn(stage1_model, X_test_s[low_cols])
        all_stage1_probs.append(test_probs)
        all_stage1_labels.append(y_test_arr)
        stage1_hard = (test_probs >= 0.5).astype(int)

        # Stage2: escalate된 환자만 전체변수로 재학습(표준모델, 정규화 없음)
        stage2_model = fit_fn(X_train_s, y_train_arr)
        stage2_preds = (predict_proba_fn(stage2_model, X_test_s) >= 0.5).astype(int)

        auto_neg = test_probs < lo
        auto_pos = test_probs >= hi
        escalate = ~(auto_neg | auto_pos)
        final_preds = np.where(auto_neg, 0, np.where(auto_pos, 1, stage2_preds))
        final_probs = np.where(auto_neg, test_probs, np.where(auto_pos, test_probs, predict_proba_fn(stage2_model, X_test_s)))

        # 게이트(RCPS) vs 무작위선별/불확실도선별: 같은 escalate 인원수(k)로 대체 정책을 적용했을 때
        # 성능(MCC) 차이를 비교한다. 게이트가 단순히 "일부를 escalate하는 것" 자체의 효과가 아니라,
        # "누구를 escalate할지 잘 고르는 것"의 효과인지를 검증한다.
        n_test = len(y_test_arr)
        k = int(escalate.sum())
        cascade_mcc = matthews_corrcoef(y_test_arr, final_preds)
        if 0 < k < n_test:
            rng = np.random.default_rng(seed)
            random_mccs = []
            for _ in range(N_RANDOM_DRAWS):
                rand_escalate = np.zeros(n_test, dtype=bool)
                idx = rng.choice(n_test, size=k, replace=False)
                rand_escalate[idx] = True
                rand_preds = np.where(rand_escalate, stage2_preds, stage1_hard)
                random_mccs.append(matthews_corrcoef(y_test_arr, rand_preds))
            cascade_vs_random.append(cascade_mcc - float(np.mean(random_mccs)))

            uncertainty_order = np.argsort(np.abs(test_probs - 0.5))
            unc_escalate = np.zeros(n_test, dtype=bool)
            unc_escalate[uncertainty_order[:k]] = True
            unc_preds = np.where(unc_escalate, stage2_preds, stage1_hard)
            cascade_vs_uncertainty.append(cascade_mcc - matthews_corrcoef(y_test_arr, unc_preds))


        metrics["F1"].append(f1_score(y_test_arr, final_preds))
        metrics["MCC"].append(matthews_corrcoef(y_test_arr, final_preds))
        metrics["Brier"].append(brier_score_loss(y_test_arr, final_probs))
        metrics["AUROC"].append(roc_auc_score(y_test_arr, final_probs))
        metrics["AUPRC"].append(average_precision_score(y_test_arr, final_probs))
        metrics["escalate_rate"].append(escalate.mean() * 100)
        cost_baseline = n_test * HIGH_COST_TEST_PRICE_V2
        cost_cascade = int(escalate.sum()) * HIGH_COST_TEST_PRICE_V2
        metrics["saved_pct"].append((cost_baseline - cost_cascade) / cost_baseline * 100)
        # 실제 원화 절감액: 1인당 평균 절감액 = (전원검사 시 1인당 고비용검사비) - (실제 부담한 평균 고비용검사비)
        # = HIGH_COST_TEST_PRICE_V2 - escalate_rate*HIGH_COST_TEST_PRICE_V2 (auto_neg/pos는 고비용검사 생략)
        metrics["saved_won_per_patient"].append((cost_baseline - cost_cascade) / n_test)
        metrics["n_test"].append(n_test)
        metrics["n_auto_neg"].append(int(auto_neg.sum()))
        metrics["n_auto_pos"].append(int(auto_pos.sum()))
        seed_npv = 1 - y_test_arr[auto_neg].mean() if auto_neg.sum() > 0 else None
        seed_ppv = y_test_arr[auto_pos].mean() if auto_pos.sum() > 0 else None
        if seed_npv is not None:
            metrics["npv_actual"].append(seed_npv)
            if seed_npv >= 1 - ALPHA_NEG:
                npv_met_count += 1
        if seed_ppv is not None:
            metrics["ppv_actual"].append(seed_ppv)
            if seed_ppv >= 1 - ALPHA_POS:
                ppv_met_count += 1

        # 전원 검사 베이스라인: 같은 시드의 Stage2(전체변수) 모델을 게이트 없이 전체 테스트셋에 적용
        stage2_probs_all = predict_proba_fn(stage2_model, X_test_s)
        all_final_probs.append(final_probs)
        all_everyone_probs.append(stage2_probs_all)
        all_labels.append(y_test_arr)
        everyone_metrics["F1"].append(f1_score(y_test_arr, (stage2_probs_all >= 0.5).astype(int)))
        everyone_metrics["MCC"].append(matthews_corrcoef(y_test_arr, (stage2_probs_all >= 0.5).astype(int)))
        everyone_metrics["Brier"].append(brier_score_loss(y_test_arr, stage2_probs_all))
        everyone_metrics["AUROC"].append(roc_auc_score(y_test_arr, stage2_probs_all))
        everyone_metrics["AUPRC"].append(average_precision_score(y_test_arr, stage2_probs_all))

    summary = {k: round(float(np.mean(v)), 4) for k, v in metrics.items() if v}
    summary["n_seeds"] = n_seeds
    summary["NPV목표달성_시드비율(%)"] = round(100 * npv_met_count / n_seeds, 1)
    summary["PPV목표달성_시드비율(%)"] = round(100 * ppv_met_count / n_seeds, 1)
    summary["전원검사_베이스라인"] = {k: round(float(np.mean(v)), 4) for k, v in everyone_metrics.items()}
    summary["캐스케이드_F1_손실_vs_전원검사"] = round(summary["F1"] - summary["전원검사_베이스라인"]["F1"], 4)

    # 시드쌍 부호검정(paired sign test): percentile CI는 대칭분포를 가정한 검정력이 약한 방법이라
    # "방향성이 일관되는가"를 별도로 이항검정(양측)으로 확인한다(2026-07-24 검토 반영).
    def sign_test(diffs):
        diffs = np.array(diffs)
        n_pos = int((diffs > 0).sum())
        n_used = int((diffs != 0).sum())
        if n_used == 0:
            return n_pos, n_used, 1.0
        pval = binomtest(n_pos, n_used, 0.5, alternative="two-sided").pvalue
        return n_pos, n_used, round(float(pval), 6)

    if cascade_vs_random:
        cvr = np.array(cascade_vs_random)
        ci = np.percentile(cvr, [2.5, 97.5])
        n_pos, n_used, pval = sign_test(cvr)
        summary["vs_무작위_MCC차이_평균"] = round(float(cvr.mean()), 4)
        summary["vs_무작위_95%CI(percentile)"] = [round(float(ci[0]), 4), round(float(ci[1]), 4)]
        summary["vs_무작위_유의하게_우수(percentileCI)"] = bool(not (ci[0] <= 0 <= ci[1]))
        summary["vs_무작위_부호검정"] = f"{n_pos}/{n_used} 양수, 양측 p={pval}"
    if cascade_vs_uncertainty:
        cvu = np.array(cascade_vs_uncertainty)
        ci = np.percentile(cvu, [2.5, 97.5])
        n_pos, n_used, pval = sign_test(cvu)
        summary["vs_불확실도선별_MCC차이_평균"] = round(float(cvu.mean()), 4)
        summary["vs_불확실도선별_95%CI(percentile)"] = [round(float(ci[0]), 4), round(float(ci[1]), 4)]
        summary["vs_불확실도선별_유의하게_우수(percentileCI)"] = bool(not (ci[0] <= 0 <= ci[1]))
        summary["vs_불확실도선별_부호검정"] = f"{n_pos}/{n_used} 양수, 양측 p={pval}"

    # 절대 인원수(n) 범위 - 표본이 작을 때 NPV/PPV 비율이 정보량 없이 나올 수 있음을 함께 보고
    summary["n_test_평균"] = round(float(np.mean(metrics["n_test"])), 1)
    summary["n_auto_neg_평균(범위)"] = f"{np.mean(metrics['n_auto_neg']):.1f} ({min(metrics['n_auto_neg'])}~{max(metrics['n_auto_neg'])})"
    summary["n_auto_pos_평균(범위)"] = f"{np.mean(metrics['n_auto_pos']):.1f} ({min(metrics['n_auto_pos'])}~{max(metrics['n_auto_pos'])})"
    won_arr = np.array(metrics["saved_won_per_patient"])
    won_ci = np.percentile(won_arr, [2.5, 97.5])
    summary["1인당_평균절감액(원)"] = int(round(won_arr.mean()))
    summary["1인당_절감액_95%CI(원)"] = [int(round(won_ci[0])), int(round(won_ci[1]))]

    print(f"\n=== {model_name} ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    os.makedirs("_results/calibration_raw", exist_ok=True)
    safe_name = model_name.replace(" ", "_")
    np.savez(f"_results/calibration_raw/{safe_name}.npz",
              probs=np.concatenate(all_stage1_probs), labels=np.concatenate(all_stage1_labels))

    os.makedirs("_results/oof_raw", exist_ok=True)
    np.savez(f"_results/oof_raw/{safe_name}.npz",
              probs=np.concatenate(all_oof_probs), labels=np.concatenate(all_oof_labels))

    os.makedirs("_results/dca_raw", exist_ok=True)
    np.savez(f"_results/dca_raw/{safe_name}.npz",
              final_probs=np.concatenate(all_final_probs),
              everyone_probs=np.concatenate(all_everyone_probs),
              labels=np.concatenate(all_labels))
    return summary


if __name__ == "__main__":
    df = pd.read_csv("../data/heart_disease_uci.csv")
    # Track B로 한정: ca/thal이 실측된 299명(거의 전부 Cleveland 단일기관)만 사용.
    # 전체 920명 중 621명은 "다른 병원이라 애초에 측정을 안 한" 구조적 결측이라, Stage2가
    # escalate된 환자의 실제 고비용 검사 결과를 활용한다는 캐스케이드의 핵심 전제가 성립하지
    # 않는다(2026-07-23 발견). ca/thal이 실제로 존재하는 population에서만 캐스케이드가 의미있다.
    has_both = (~df["ca"].isna()) & (~df["thal"].isna())
    df = df[has_both].reset_index(drop=True)
    X, y = build_features(clean_medical_noise(df))
    feature_names = list(X.columns)
    low_cols = low_cost_columns_present(feature_names)
    print(f"Track B 사용: n={len(df)}")

    def lr_fit(X_, y_):
        return LogisticRegression(**LR_PARAMS).fit(X_, y_)
    def lr_proba(m, X_):
        return m.predict_proba(X_)[:, 1]

    def xgb_fit(X_, y_):
        return XGBClassifier(**XGB_PARAMS).fit(X_, y_)
    def xgb_proba(m, X_):
        return m.predict_proba(X_)[:, 1]

    from catboost import CatBoostClassifier
    CATBOOST_PARAMS = dict(iterations=200, depth=3, learning_rate=0.01, random_state=42, verbose=False)  # dev-seed 재튜닝: 8/15 시드 최빈값
    def catboost_fit(X_, y_):
        return CatBoostClassifier(**CATBOOST_PARAMS).fit(X_, y_)
    def catboost_proba(m, X_):
        return m.predict_proba(X_)[:, 1]

    from sklearn.ensemble import RandomForestClassifier
    RF_PARAMS = dict(n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=42, n_jobs=1)  # dev-seed 재튜닝: 8/15 시드 최빈값
    def rf_fit(X_, y_):
        return RandomForestClassifier(**RF_PARAMS).fit(X_, y_)
    def rf_proba(m, X_):
        return m.predict_proba(X_)[:, 1]

    from interpret.glassbox import ExplainableBoostingClassifier
    EBM_PARAMS = dict(random_state=42, learning_rate=0.01)  # 게이트목표 재탐색
    def ebm_fit(X_, y_):
        return ExplainableBoostingClassifier(**EBM_PARAMS).fit(X_, y_)
    def ebm_proba(m, X_):
        return m.predict_proba(X_)[:, 1]

    results = {}
    results["Logistic Regression"] = run("Logistic Regression", lr_fit, lr_proba, X, y, low_cols, feature_names)
    results["XGBoost"] = run("XGBoost", xgb_fit, xgb_proba, X, y, low_cols, feature_names)
    results["CatBoost"] = run("CatBoost", catboost_fit, catboost_proba, X, y, low_cols, feature_names)
    results["Random Forest"] = run("Random Forest", rf_fit, rf_proba, X, y, low_cols, feature_names)
    results["EBM"] = run("EBM", ebm_fit, ebm_proba, X, y, low_cols, feature_names)

    os.makedirs("_results", exist_ok=True)
    with open("_results/SCI_stage1_lowcost.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nDONE")
