"""논문용 그림 공통 스타일.

색은 dataviz 스킬의 **검증된 레퍼런스 팔레트를 값 변경 없이** 사용한다.
(임의로 색을 고르면 색각 이상 판별 기준을 통과하는지 보장할 수 없다.)

  * 범주형(categorical) — 슬롯 순서를 지켜 1,2,3,… 순으로 배정. 순환 금지.
    이 순서는 인접쌍 CVD ΔE ≥ 8, 정상시야 ΔE ≥ 15 를 통과한 것으로 문서화되어 있다.
  * 순차형(sequential) — 파랑 단일 색상 100→700 (연함=0 근처).
  * 발산형(diverging)  — 파랑↔빨강, 중립 중간점은 회색. 부호가 있는 양(이득)에만.
  * 텍스트는 항상 잉크색. 계열색을 글자에 쓰지 않는다.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- 범주형: 검증된 슬롯 순서 (light) --------------------------------------
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
       "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

# --- 순차형: 파랑 100→700 ---------------------------------------------------
SEQ_STEPS = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
             "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
             "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_STEPS)

# --- 발산형: 파랑 ↔ 빨강, 중립 회색 ----------------------------------------
DIV = LinearSegmentedColormap.from_list(
    "div_br", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec",
               "#f0a6a5", "#e34948", "#8f1f1e"])

# --- 상태색 (고정, 계열색으로 재사용 금지) ----------------------------------
STATUS = {"good": "#0ca30c", "warning": "#fab219",
          "serious": "#ec835a", "critical": "#d03b3b"}

# --- 잉크/표면 --------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8b8a85"
GRID = "#e4e3df"


def apply_style():
    """모든 그림에 공통 적용."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.titlepad": 9,
        "axes.labelsize": 9,
        "axes.labelcolor": INK2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "text.color": INK,
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "lines.linewidth": 2.0,          # 2px 선 규격
        "lines.markersize": 4.5,
    })


def despine(ax, left=False, bottom=False):
    """축을 눌러 데이터가 앞에 오게 한다."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
    if bottom:
        ax.spines["bottom"].set_visible(False)


def title(ax, main: str, sub: str = ""):
    """제목 + 부제.

    부제를 제목과 같은 y 에 두면 겹친다. 제목에 여유(pad)를 주고
    부제를 축 바로 위에 놓아 두 줄이 되게 한다.
    """
    ax.set_title(main, color=INK, loc="left", pad=20 if sub else 9)
    if sub:
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=8,
                color=INK3, va="bottom", ha="left")


def robust_vmax(M, q=98.5):
    """히트맵 색 상한.

    시계열 설명 행렬은 가장 최근 시점 하나가 나머지를 압도하는 일이 잦다.
    그대로 그리면 그 한 칸이 눈금을 다 먹어 구조가 보이지 않는다.
    분위수로 잘라야 실제 구조가 드러난다.
    """
    import numpy as _np
    v = _np.asarray(M, float)
    v = v[_np.isfinite(v)]
    return float(_np.percentile(v, q)) if v.size else 1.0


def figtitle(fig, main: str, sub: str = "", y=1.02):
    """그림 전체 제목 + 부제 (겹치지 않게 간격 확보)."""
    fig.suptitle(main, fontsize=12.5, fontweight="semibold", color=INK,
                 x=0.015, ha="left", y=y)
    if sub:
        fig.text(0.015, y - 0.062, sub, fontsize=8.5, color=INK3, ha="left")


def label_bar(ax, bars, values, fmt="{:+.3f}", dx=0.0, fontsize=7.5):
    """막대 끝에 직접 라벨 (밝은 계열색은 대비가 낮아 라벨이 필수)."""
    for b, v in zip(bars, values):
        w = b.get_width()
        ax.text(w + dx, b.get_y() + b.get_height() / 2, fmt.format(v),
                va="center", ha="left" if w >= 0 else "right",
                fontsize=fontsize, color=INK2)
