# 2026-11-09 리뷰 대응 B: 표 4(대상자 특성)를 관측값 기준으로 재작성. 결과: _results/table4_observed.json
# 규칙: 결측(NaN)과 생리적으로 불가능한 0(콜레스테롤, 안정시 혈압)은 관측값에서 제외하고 변수별 분모를 함께 표시.
import os, json
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
from v7_common import ROOT, RES
from src.preprocessing import low_cost_completeness_mask

r = pd.read_csv(os.path.join(ROOT, "data/heart_disease_uci.csv")); d = r[low_cost_completeness_mask(r)].copy()
miss = {c: {"결측": int(d[c].isna().sum()), "0값": int((d[c] == 0).sum()) if c in ("chol", "trestbps") else None} for c in ("trestbps", "chol", "slope", "ca", "thal")}  # 0을 결측으로 바꾸기 전에 셈
d["pos"] = d.num > 0
for c in ("chol", "trestbps"): d.loc[d[c] == 0, c] = np.nan
neg, pos = d[~d.pos], d[d.pos]
rows = []
def cont(col, label, flag=""):
    a, b = neg[col].dropna(), pos[col].dropna(); p = mannwhitneyu(a, b).pvalue
    rows.append([label + flag, f"{a.mean():.1f} ± {a.std():.1f} (n={len(a)})", f"{b.mean():.1f} ± {b.std():.1f} (n={len(b)})", "<0.001" if p < .001 else f"{p:.3f}"])
def cat(col, val, label, flag=""):
    a, b = neg[col].dropna(), pos[col].dropna(); ta, tb = (a == val).sum(), (b == val).sum()
    p = chi2_contingency([[ta, len(a) - ta], [tb, len(b) - tb]])[1]
    rows.append([label + flag, f"{ta} ({100*ta/len(a):.1f}%) / {len(a)}", f"{tb} ({100*tb/len(b):.1f}%) / {len(b)}", "<0.001" if p < .001 else f"{p:.3f}"])
cont("age", "연령, 세", "†"); cont("trestbps", "안정시 혈압, mmHg(0 제외)", "†"); cont("chol", "콜레스테롤, mg/dL(0 제외)"); cont("thalch", "최대 심박수, bpm"); cont("oldpeak", "ST 하강(oldpeak), mm")
cat("sex", "Female", "여성", "†"); cat("fbs", True, "공복혈당 120 mg/dL 초과", "†"); cat("exang", True, "운동유발협심증"); cat("cp", "asymptomatic", "흉통 - 무증상", "†")
def cat3(col, levels, label, flag=""):  # 여러 범주를 한 검정(카이제곱)으로 보고 범주별 행을 쓴다
    a, b = neg[col].dropna(), pos[col].dropna(); tab = [[(a == v).sum() for v in levels], [(b == v).sum() for v in levels]]
    p = chi2_contingency(tab)[1]
    for i, (v, nm) in enumerate(levels.items()):
        ta, tb = tab[0][i], tab[1][i]
        rows.append([f"{label} - {nm}{flag}", f"{ta} ({100*ta/len(a):.1f}%) / {len(a)}", f"{tb} ({100*tb/len(b):.1f}%) / {len(b)}", ("<0.001" if p < .001 else f"{p:.3f}") if i == 0 else ""])
cat3("restecg", {"normal": "정상", "st-t abnormality": "ST-T 이상", "lv hypertrophy": "좌심실비대"}, "안정시 심전도", "†")
cat("slope", "flat", "ST 분절 기울기 - 평탄형(관측자 중)"); cat("ca", 0.0, "조영술 혈관수(ca)=0(관측자 중)"); cat("thal", "normal", "Thallium 스캔 - 정상(관측자 중)")
out = {"n": {"음성": int(len(neg)), "양성": int(len(pos))}, "행": rows, "결측": miss}
json.dump(out, open(os.path.join(RES, "table4_observed.json"), "w"), ensure_ascii=False, indent=1)
print(out["n"]); [print(" | ".join(x)) for x in rows]; print(miss)
