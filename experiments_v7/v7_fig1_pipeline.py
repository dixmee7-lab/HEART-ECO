# 그림 1: 연구 절차 — 위: a 위험 모형 학습(한 줄 흐름) / 아래: b 비용 기반 컷오프 선택(핵심, 크게) + c 테스트 평가(가로 막대 분포)
# b·c는 실제 결과(RF, 분할 0)로 그린다. b의 가로축과 c의 세로축은 모두 질환 확률(0~1)이고, λ*는 두 패널에서 같은 선으로 표시한다.
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from v7_common import load, load_cache, choose_cutoff, evaluate, L, W, C_HIGH

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "mathtext.fontset": "cm", "axes.unicode_minus": False, "savefig.dpi": 300})
INK, SUB, MUTE, LINE, GRID = "#1E1E1E", "#4A4F57", "#8A9099", "#C9CED6", "#EEF0F2"
NAVY, NAVY_L = "#1F3A5F", "#E8EEF5"
DIS, NON = "#D9663B", "#2A8C82"           # 질환자 / 정상 (색맹 검사 통과 쌍)
LAM_LS = (0, (3, 2))

# ---------- 데이터 (RF, 분할 0) ----------
X, y, _, _, _ = load()
oof, test, itr, ite = load_cache("RF")
po, yo, pt, yt = oof[0], y[itr[0]], test[0], y[ite[0]]
lam = choose_cutoff(po, yo)
ev = evaluate(pt, yt, lam)
lam_be = (C_HIGH + W) / L
grid = np.linspace(0, 1, 201)
miss = np.array([L * yo[po < g].sum() for g in grid]) / len(yo)
angio = np.array([(C_HIGH + W) * (po >= g).sum() for g in grid]) / len(yo)
tot = miss + angio

fig = plt.figure(figsize=(12, 7.4))
outer = fig.add_gridspec(2, 1, height_ratios=[0.9, 3.0], hspace=0.42, left=0.06, right=0.985, top=0.93, bottom=0.08)
low = outer[1].subgridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.22)


def panel_title(ax, tag, title, sub, y=None):
    kw = dict(xycoords="axes fraction", textcoords="offset points", va="bottom")
    ax.annotate(tag, xy=(0, 1), xytext=(-2, 30), fontsize=15, fontweight="bold", color=INK, **kw)
    ax.annotate(title, xy=(0, 1), xytext=(18, 30), fontsize=12.5, fontweight="bold", color=INK, **kw)
    ax.annotate(sub, xy=(0, 1), xytext=(18, 12), fontsize=8.8, color=SUB, **kw)


def style(ax):
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(LINE)
    ax.tick_params(colors=SUB, labelsize=8)


def chip(ax, x, y, w, h, txt, fc="white", ec=NAVY, tc=INK, fs=8.4, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(ax, x1, x2, y):
    ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="-|>", color=MUTE, lw=1.3, shrinkA=0, shrinkB=0))


# ---------- a: 위험 모형 학습 (실제 데이터: 학습 환자 × 6개 변수 → 7개 모델 → 교차적합 확률 분포) ----------
from matplotlib.colors import LinearSegmentedColormap
RISK = LinearSegmentedColormap.from_list("risk", [NON, "#E9ECEF", DIS])
ax = fig.add_subplot(outer[0]); ax.set_xlim(0, 100); ax.set_ylim(0, 10); ax.axis("off")
panel_title(ax, "a", "위험 모형 학습", "매 분할의 학습 자료 70% (539명) · 30개 분할 반복")
cl = load()[4].iloc[itr[0]].reset_index(drop=True).iloc[:60]
mat = np.column_stack([(cl["age"] - 30) / 45, (cl["sex"] == "Male").astype(float),
                       cl["cp"].map({"asymptomatic": 1, "non-anginal": .66, "atypical angina": .33, "typical angina": 0}).values,
                       (cl["trestbps"] - 90) / 110, cl["fbs"].astype(float), (cl["restecg"] != "normal").astype(float)]).T
ax.imshow(mat, extent=(6, 32, 0.6, 7.6), aspect="auto", cmap=LinearSegmentedColormap.from_list("m", ["white", NAVY]), zorder=2)
ax.add_patch(plt.Rectangle((6, 0.6), 26, 7.0, fill=False, ec=LINE, lw=0.8, zorder=3))
for k, v in enumerate(["연령", "성별", "흉통 유형", "혈압", "공복혈당", "심전도"]):
    ax.text(5.4, 7.0 - k * 1.167, v, fontsize=7.6, color=SUB, ha="right", va="center")
ax.text(19, 8.3, "입력: 학습 환자(열) × 저비용 6개 변수(행)", fontsize=8, color=SUB, ha="center", va="center")
arrow(ax, 33.5, 38.5, 4.1)
ax.add_patch(FancyBboxPatch((39.5, 0.6), 25.5, 7.0, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=NAVY, lw=1.0))
ax.text(52.25, 8.3, "7개 모형 · 세 계열", fontsize=8, color=SUB, ha="center", va="center")
for k, (g, m) in enumerate([("해석형", "LR · EBM"), ("트리 앙상블", "RF · XGBoost · CatBoost"), ("표 사전학습", "TabPFN · TabICL")]):
    yy = 6.25 - k * 2.25
    ax.text(41.2, yy, g, fontsize=8.2, color=NAVY, fontweight="bold", va="center")
    ax.text(49.5, yy, m, fontsize=8.0, color=INK, va="center")
    if k < 2:
        ax.plot([40.6, 63.9], [yy - 1.12, yy - 1.12], color=GRID, lw=1.0)
arrow(ax, 66.5, 71.5, 4.1)
iax = ax.inset_axes([0.725, 0.06, 0.27, 0.70])
h_, e_ = np.histogram(po, bins=np.linspace(0, 1, 21))
iax.bar(e_[:-1], h_, width=0.046, align="edge", color=RISK(e_[:-1] + 0.025), edgecolor="white", linewidth=0.6)
iax.set_xlim(0, 1); iax.set_yticks([]); iax.tick_params(labelsize=7, colors=SUB, length=2)
for s_ in ("top", "right", "left"): iax.spines[s_].set_visible(False)
iax.spines["bottom"].set_color(LINE)
ax.text(85.5, 8.3, r"출력: 교차적합 질환 확률 $\hat{p}(x)$ 분포 → b", fontsize=8, color=SUB, ha="center", va="center")
ax.set_ylim(-0.6, 10)

# ---------- b: 비용 기반 컷오프 선택 (핵심 패널) ----------
ax = fig.add_subplot(low[0])
panel_title(ax, "b", "비용 기반 컷오프 선택", r"학습 자료의 교차적합 확률로, 조영술 부담과 놓친 환자 손실을 더한 Cost($\lambda$)가 최소인 $\lambda$를 고른다")
ax.axvspan(0, lam, color=NAVY_L, zorder=0)
ax.plot(grid, angio, color=NON, lw=2.2, ls="--", zorder=3)
ax.plot(grid, miss, color=DIS, lw=2.2, ls=":", zorder=3)
ax.plot(grid, tot, color=NAVY, lw=3.0, zorder=4)
ax.axvline(lam, color=NAVY, lw=1.3, ls=LAM_LS, zorder=2)
ax.axvline(lam_be, color=MUTE, lw=1.0, ls=(0, (1, 2)), zorder=2)
imin = np.argmin(np.abs(grid - lam))
ax.scatter([lam], [tot[imin]], s=70, color=NAVY, zorder=6, edgecolor="white", linewidth=2)
ax.annotate(rf"$\lambda^*$ = {lam:.2f}" + "  기대비용 최소", xy=(lam, tot[imin]), xytext=(lam + 0.035, tot[imin] + 1050), fontsize=9.6, color=NAVY, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.9))
ax.text(lam_be - 0.012, 3900, rf"이론적 손익분기 $\lambda_{{be}}$ = {lam_be:.3f}", rotation=90, fontsize=7.6, color=MUTE, ha="right", va="top")
ia = np.argmin(np.abs(grid - 0.60)); ax.text(0.60, angio[ia] - 190, "조영술 부담\n($c_{high}$ + w) × 시행 인원", fontsize=8, color=NON, ha="center", va="top")
im = np.argmin(np.abs(grid - 0.80)); ax.text(0.785, miss[im] + 150, "놓친 환자 손실\nL × 위음성 수", fontsize=8, color=DIS, ha="right", va="bottom")
ax.text(0.655, tot[np.argmin(np.abs(grid - 0.66))] + 260, "합계 Cost(λ)", fontsize=9, color=NAVY, fontweight="bold", ha="right", va="bottom")
ax.text(lam / 2, 230, "조영술 생략", ha="center", va="bottom", fontsize=8.6, color=NAVY, fontweight="bold")
ax.annotate("", xy=(0.66, 3550), xytext=(0.36, 3550), arrowprops=dict(arrowstyle="-|>", color=MUTE, lw=1.0))
ax.text(0.36, 3640, "λ를 높이면 조영술은 줄고, 놓치는 환자는 는다", ha="left", va="bottom", fontsize=7.8, color=MUTE)
ax.set_xlim(0, 0.9); ax.set_ylim(0, 5200)
ax.set_xlabel(r"컷오프 $\lambda$ (질환 확률이 이 값 미만이면 조영술 생략)", fontsize=9, color=SUB)
ax.set_ylabel("1인당 기대비용 (USD)", fontsize=9, color=SUB)
ax.grid(axis="y", color=GRID, lw=0.8); style(ax)
ax.text(0.015, 0.975, "L = \\$8,971 · $c_{high}$ = \\$1,010 · w = \\$1,000 · '전원 조영술'($\\lambda = -\\infty$)도 후보", transform=ax.transAxes,
        fontsize=7.8, color=SUB, ha="left", va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))

# ---------- c: 테스트 평가 (가로 막대 분포, 세로축 = 질환 확률) ----------
ax = fig.add_subplot(low[1])
panel_title(ax, "c", "평가 자료에 적용", r"학습에 쓰지 않은 30% (232명)에 $\lambda^*$를 그대로 적용")
bins = np.linspace(0, 1, 26)
ax.hist([pt[yt == 0], pt[yt == 1]], bins=bins, stacked=True, orientation="horizontal", color=[NON, DIS],
        label=["질환 없음", "질환 있음"], edgecolor="white", linewidth=1.0, zorder=3)
xmax = ax.get_xlim()[1] * 1.05; ax.set_xlim(0, xmax)
ax.axhspan(0, lam, color=NAVY_L, zorder=0)
ax.axhline(lam, color=NAVY, lw=1.3, ls=LAM_LS, zorder=4)
ax.text(xmax * 0.98, lam / 2, "조영술 생략", ha="right", va="center", fontsize=8.6, color=NAVY, fontweight="bold")
ax.text(xmax * 0.98, lam + 0.015, rf"$\lambda^*$ = {lam:.2f}", ha="right", va="bottom", fontsize=8.6, color=NAVY, fontweight="bold")
ax.set_ylim(0, 0.9)
ax.set_ylabel(r"평가 환자의 질환 확률 $\hat{p}(x)$", fontsize=9, color=SUB)
ax.set_xlabel("환자 수", fontsize=9, color=SUB)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(axis="x", color=GRID, lw=0.8); style(ax)
n_ro = ev["n_ro"]
ax.text(0.97, 0.62, f"생략 {n_ro}명 중 질환자 {ev['fn']}명\n생략률 {100 * ev['rr']:.0f}% · NPV {100 * ev['npv']:.0f}%\n1인당 순절감 ${ev['net']:,.0f}\n(이 분할 기준)",
        transform=ax.transAxes, fontsize=8, color=INK, ha="right", va="top", linespacing=1.5)

fig.savefig(os.path.join(HERE, "_figs/fig1_pipeline.png"), bbox_inches="tight", pad_inches=0.08, facecolor="white"); plt.close(fig)
print("ok", round(lam, 3), ev)
