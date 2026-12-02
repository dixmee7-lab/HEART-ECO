# 모델별·시드별 예측확률을 한 번만 계산해 저장한다. 비용·컷오프 분석은 모두 이 저장본을 재사용한다.
#  - oof : 학습 분할(70%)의 5-fold 교차적합 확률 (컷오프 선택용)
#  - test: 학습 분할 전체로 다시 적합한 모델의 테스트 분할(30%) 확률 (평가용)
# 실행: python v7_cache.py classic | pre | classic_shuffle | pre_shuffle
#   (xgboost와 torch를 한 프로세스에 섞으면 macOS OpenMP 충돌 → 그룹을 나눠 실행)
import sys
GROUP = sys.argv[1] if len(sys.argv) > 1 else "classic"
if GROUP.startswith("pre"):
    import tabpfn, tabicl  # noqa: F401  torch 먼저 로드
import os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from v7_common import load, split, make_models, N_SEEDS, KFOLD, CACHE

shuffle = GROUP.endswith("_shuffle")
X, y, low_cols, names, _ = load()
ONLY = sys.argv[2:]  # 선택: 특정 모델만 (예: python v7_cache.py pre TabICL)
for name, ctor in make_models(GROUP.replace("_shuffle", "")).items():
    if ONLY and name not in ONLY:
        continue
    oofs, tests, itrs, ites = [], [], [], []
    for seed in range(N_SEEDS):
        itr, ite = split(y, seed)
        sc = MinMaxScaler().fit(X.iloc[itr])
        Xtr = pd.DataFrame(sc.transform(X.iloc[itr]), columns=names)[low_cols].reset_index(drop=True)
        Xte = pd.DataFrame(sc.transform(X.iloc[ite]), columns=names)[low_cols]
        ytr = y[itr].copy()
        if shuffle:  # 라벨 셔플: 학습 라벨만 섞고 평가는 실제 라벨로
            ytr = np.random.RandomState(seed).permutation(ytr)
        oof = np.zeros(len(ytr))
        for tr, va in StratifiedKFold(n_splits=KFOLD, shuffle=True, random_state=seed).split(Xtr, ytr):
            oof[va] = ctor(seed).fit(Xtr.iloc[tr], ytr[tr]).predict_proba(Xtr.iloc[va])[:, 1]
        tests.append(ctor(seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
        oofs.append(oof); itrs.append(itr); ites.append(ite)
        print(f"{GROUP} {name} seed {seed}", flush=True)
    np.savez(os.path.join(CACHE, f"{name}{'_shuffle' if shuffle else ''}.npz"),
             oof=np.array(oofs, dtype=object), test=np.array(tests, dtype=object),
             itr=np.array(itrs, dtype=object), ite=np.array(ites, dtype=object))
print("DONE", GROUP)
