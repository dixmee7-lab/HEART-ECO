# ver7 논문 그림. 그림 1·2는 데이터 무관, 그림 3~6은 _results/v7_results.json에서 읽는다.
# 배색: 남색·청록·주황·회색 — 명도 차이가 커서 흑백 인쇄에서도 구분되고, 선 그림은 선 모양·표식도 다르게 쓴다.
import os, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_figs"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "mathtext.fontset": "cm", "axes.unicode_minus": False,
                     "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
NAVY, NAVY_L = "#1F3A5F", "#DCE6F2"
TEAL, TEAL_L = "#2A8C82", "#DDF1EE"
ORANGE, ORANGE_L = "#D9663B", "#FBE6DC"
GRAY, GRAY_L, INK = "#7A7F87", "#F1F2F4", "#1E1E1E"


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, x1, y1, x2, y2, c=INK):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=0, shrinkB=0))


# ---------------- 그림 1: 연구 절차 ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_xlim(0, 20); ax.set_ylim(0, 9.2); ax.axis("off")
    steps = [
        ("① 데이터 준비", NAVY, NAVY_L, ["UCI 4개 기관 920명", "→ 저비용 6개 변수가", "   모두 기록된 771명", "", "학습 70% (539명)", "테스트 30% (232명)", "라벨 층화 · 30회 무작위 반복"]),
        ("② 위험 확률 추정", TEAL, TEAL_L, ["입력: 연령·성별·흉통 유형", "혈압·공복혈당·심전도", "", "7개 모델", "LR · XGBoost · CatBoost · RF", "EBM · TabPFN · TabICL", "5-fold 교차적합 → $\\hat{p}(x)$"]),
        ("③ 비용 기반 컷오프", ORANGE, ORANGE_L, ["기대비용 Cost(t)가 최소인 λ", "", "놓친 환자 1명: L = \\$8,971", "조영술 1명: $c_{high}$ + w", "   = \\$1,010 + \\$1,000", "", "'전원 조영술'도 후보에 포함"]),
        ("④ 테스트 평가", GRAY, GRAY_L, ["학습에 쓰지 않은 30% 환자", "", "배제율 · NPV · 목표달성률", "순절감액 · 100명당 놓친 환자", "", "비교: 단순 공식 · 임상규칙", "요인별 비교 · 민감도 · DCA"]),
    ]
    w, gap = 4.45, 0.6
    for i, (title, c, cl, lines) in enumerate(steps):
        x = 0.25 + i * (w + gap)
        rbox(ax, x, 0.3, w, 8.6, cl, c, 1.4)
        ax.add_patch(FancyBboxPatch((x, 7.55), w, 1.35, boxstyle="round,pad=0,rounding_size=0.12", fc=c, ec=c))
        ax.add_patch(Rectangle((x, 7.55), w, 0.5, fc=c, ec=c))
        ax.text(x + w / 2, 8.22, title, ha="center", va="center", fontsize=12.5, color="white", fontweight="bold")
        for j, t in enumerate(lines):
            ax.text(x + w / 2, 6.85 - j * 0.9, t, ha="center", va="center", fontsize=9.6, color=INK)
        if i < 3:
            arrow(ax, x + w + 0.05, 4.6, x + w + gap - 0.05, 4.6)
    fig.savefig(os.path.join(OUT, "fig1_procedure.png"), bbox_inches="tight", pad_inches=0.05); plt.close(fig)


# ---------------- 그림 2: 배제 규칙의 의사결정나무 ----------------
def fig2():
    fig, ax = plt.subplots(figsize=(9.2, 5.0)); ax.set_xlim(0, 13.6); ax.set_ylim(0, 7.4); ax.axis("off")
    K = INK

    def branch(x1, y1, x2, y2, xm, c=K):
        ax.plot([x1, xm, xm, x2], [y1, y1, y2, y2], color=c, lw=1.6)

    def tri(x, y, c, s=0.19):
        ax.add_patch(Polygon([[x, y], [x + s * 1.5, y + s], [x + s * 1.5, y - s]], closed=True, fc=c, ec=c))

    rbox(ax, 0.1, 3.5, 2.2, 1.4, NAVY_L, NAVY)
    ax.text(1.2, 4.2, "의심 환자\n저비용 검사\n$\\hat{p}(x)$ 계산", ha="center", va="center", fontsize=10, linespacing=1.35)
    ax.plot([2.3, 2.85], [4.2, 4.2], color=K, lw=1.6)
    ax.add_patch(Rectangle((2.85, 3.93), 0.54, 0.54, fc=NAVY, ec=NAVY))
    ax.text(3.12, 3.6, "컷오프 $\\lambda$", ha="center", va="top", fontsize=10)
    branch(3.39, 4.2, 7.3, 5.95, 3.75, TEAL)
    ax.text(3.95, 6.05, "$\\hat{p}(x) < \\lambda$ : 조영술 생략", fontsize=10, va="bottom", color=TEAL, fontweight="bold")
    ax.add_patch(Circle((7.57, 5.95), 0.27, fc="white", ec=TEAL, lw=1.8))
    branch(7.84, 5.95, 11.0, 6.85, 8.2, TEAL); ax.text(8.35, 6.93, "질환 있음 (위음성)", fontsize=9.6, va="bottom")
    branch(7.84, 5.95, 11.0, 5.05, 8.2, TEAL); ax.text(8.35, 5.13, "질환 없음 (참음성)", fontsize=9.6, va="bottom")
    tri(11.0, 6.85, ORANGE); tri(11.0, 5.05, TEAL)
    ax.text(11.45, 6.85, "$c_{low} + L$", va="center", fontsize=12, color=ORANGE)
    ax.text(11.45, 5.05, "$c_{low}$", va="center", fontsize=12, color=TEAL)
    branch(3.39, 4.2, 11.0, 2.55, 3.75, NAVY)
    ax.text(3.95, 2.65, "$\\hat{p}(x) \\geq \\lambda$ : 관상동맥조영술 시행 · 확진", fontsize=10, va="bottom", color=NAVY, fontweight="bold")
    tri(11.0, 2.55, NAVY); ax.text(11.45, 2.55, "$c_{low}+c_{high}+w$", va="center", fontsize=12, color=NAVY)
    ax.plot([0.1, 13.4], [1.6, 1.6], color=GRAY, lw=0.8)
    ax.text(0.15, 1.15, "$c_{low}$ = \\$114.48 (진찰·공복혈당·심전도),  $c_{high}$ = \\$1,010.04 (관상동맥조영술),  $w$ = \\$1,000,  $L$ = \\$8,971",
            fontsize=9.6, va="center")
    ax.add_patch(Rectangle((0.15, 0.32), 0.26, 0.26, fc=NAVY)); ax.text(0.55, 0.45, "결정 노드", fontsize=9, va="center")
    ax.add_patch(Circle((2.25, 0.45), 0.14, fc="white", ec=TEAL, lw=1.6)); ax.text(2.5, 0.45, "확률 노드", fontsize=9, va="center")
    tri(4.0, 0.45, GRAY, 0.13); ax.text(4.35, 0.45, "종결 노드 (환자 1인당 비용)", fontsize=9, va="center")
    fig.savefig(os.path.join(OUT, "fig2_tree.png"), bbox_inches="tight", pad_inches=0.05); plt.close(fig)


# ---------------- 그림 3~6: 결과 ----------------
def result_figs():
    R = json.load(open(os.path.join(HERE, "_results/v7_results.json")))
    models = R["설정"]["모델"]; REP = R["설정"]["대표모델"]
    styles = {"LR": (NAVY, "o", "-"), "XGBoost": (TEAL, "s", "--"), "CatBoost": (ORANGE, "^", "-."), "RF": (GRAY, "D", ":"),
              "EBM": ("#8A5A9B", "v", "-"), "TabPFN": ("#B08A2E", "P", "--"), "TabICL": ("#3E7CB1", "X", "-.")}

    # 그림 3: DCA
    pts = sorted(float(k) for k in R["DCA"]["LR"])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    # 7개 모델을 같은 굵기로 (순위 강조 없음, 2026-11-02) + 모델 범위 음영
    ys = np.array([[R["DCA"][mn][str(p)] for p in pts] for mn in models])
    ax.fill_between(pts, ys.min(0), ys.max(0), color=NAVY, alpha=0.12, lw=0, zorder=1)
    for row in ys:
        ax.plot(pts, row, color=NAVY, lw=1.1, marker="o", ms=3, alpha=0.8, zorder=2)
    ax.plot([], [], color=NAVY, lw=1.1, marker="o", ms=3, label="7개 모형 (음영 = 범위)")
    ax.plot(pts, [R["DCA"]["전원 조영술"][str(p)] for p in pts], color=INK, lw=2.4, label="전원 조영술")
    ax.axhline(0, color=GRAY, lw=1.2, ls=(0, (1, 2)), label="전원 비조영술")
    ax.set_xlabel("위험 임계값 $p_t$"); ax.set_ylabel("순이익 (Net Benefit)")
    ax.set_xticks(pts); ax.grid(axis="y", color="#E3E5E8", lw=0.8)
    ax.legend(ncol=2, fontsize=9, frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.08))
    fig.savefig(os.path.join(OUT, "fig3_dca.png"), bbox_inches="tight", pad_inches=0.05); plt.close(fig)

    # 그림 4·5: L, w 단일 스윕 (대표 모델) — 배제율과 목표달성률
    def sweep(key, xlabel, adopted, fname):
        d = R[key][REP]; xs = sorted(d, key=float); xv = [float(x) for x in xs]
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.plot(xv, [d[x]["배제율(%)"] for x in xs], color=GRAY, marker="s", ls="--", lw=1.8, label="생략률 (%)")
        ax.plot(xv, [100 * d[x]["목표달성"] / 30 for x in xs], color=NAVY, marker="o", lw=2.2, label="NPV ≥ 80% 분할 비율 (%, 30개 분할 기준)")
        ax.axvline(adopted, color=ORANGE, lw=1.4, ls=(0, (4, 2)))
        ax.text(adopted * 1.08, 103, f"채택값 \\${adopted:,}", color=ORANGE, ha="left", fontsize=9)
        if key == "L스윕":
            ax.set_xscale("log")
        else:
            ax.set_xscale("symlog", linthresh=100)
        ax.set_xlabel(xlabel); ax.set_ylabel("%"); ax.set_ylim(0, 108)
        ax.grid(axis="y", color="#E3E5E8", lw=0.8); ax.legend(frameon=False, fontsize=9, loc="center right")
        fig.savefig(os.path.join(OUT, fname), bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    sweep("L스윕", "위음성 손실 L (USD, 로그 축)", 8971, "fig4_L.png")
    sweep("w스윕", "침습 위해비용 w (USD)", 1000, "fig5_w.png")

    # 그림 6: L×w 격자 (대표 모델) — 순절감액 칸, 목표달성 30회 미만은 빗금
    g = R["Lw격자"]
    Ls = sorted({int(k.split("|")[0]) for k in g}); Ws = sorted({int(k.split("|")[1]) for k in g})
    net = np.array([[g[f"{a}|{b}"]["순절감액"] for b in Ws] for a in Ls])
    hit = np.array([[g[f"{a}|{b}"]["목표달성"] for b in Ws] for a in Ls])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("t", ["#FFFFFF", TEAL_L, TEAL, NAVY])
    vmax = max(net.max(), 1)
    im = ax.imshow(net, cmap=cmap, vmin=min(0, net.min()), vmax=vmax, aspect="auto")
    for i in range(len(Ls)):
        for j in range(len(Ws)):
            ax.text(j, i, f"\\${net[i, j]:,.0f}\n{hit[i, j]}/30", ha="center", va="center", fontsize=8.2,
                    color="white" if abs(net[i, j]) > 0.55 * vmax else INK)
            if hit[i, j] < 27:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", ec=GRAY, lw=0))
    ax.set_xticks(range(len(Ws)), [f"\\${b:,}" for b in Ws]); ax.set_yticks(range(len(Ls)), [f"\\${a:,}" for a in Ls])
    ax.set_xlabel("침습 위해비용 w"); ax.set_ylabel("위음성 손실 L")
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("1인당 순절감액 (USD)")
    fig.savefig(os.path.join(OUT, "fig6_Lw.png"), bbox_inches="tight", pad_inches=0.05); plt.close(fig)


if __name__ == "__main__":
    fig2()  # 그림 1은 v7_fig1_flow.py
    if "--results" in sys.argv:
        result_figs()
    print("ok", os.listdir(OUT))
