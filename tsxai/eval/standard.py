"""선행연구가 쓰는 표준 지표를 forecasting 으로 옮겨 구현한다.

왜 옮겨야 하는가:
    기존 TS XAI 지표는 거의 전부 **classification** 을 전제로 정의되어 있다.
    출력이 라벨 하나이므로 "그 라벨의 확률이 얼마나 떨어지는가"로 잴 수 있다.
    forecasting 의 출력은 길이 H 의 벡터라 그 정의가 그대로 오지 않는다.
    그래서 각 지표를 아래처럼 **명시적으로 다시 정의**한다. 정의를 밝히지 않고
    이름만 빌려 쓰면 비교가 무의미해진다.

공통 표기
    f      forecaster, f(x) = y_hat in R^{H}
    y0     교란하지 않은 예측 f(x). **정답 y 는 쓰지 않는다.**
           설명은 "모델이 무엇을 쓰는가"를 묻는 것이지 "모델이 맞는가"가 아니다.
    e      중요도 벡터 in R^{L}
    S_k    e 기준 상위 k 비율의 시점 집합

옮긴 정의 (모두 예측 시점 h 하나에 대해서도 잴 수 있게 만든다)

    Comprehensiveness (ERASER)
        상위 구간을 **지웠을 때** 예측이 얼마나 달라지는가.
        comp(h) = mean_k || f(x \\ S_k)[h] - y0[h] ||^2       클수록 좋다

    Sufficiency (ERASER)
        상위 구간만 **남겼을 때** 예측이 얼마나 유지되는가.
        suff(h) = mean_k || f(x|S_k)[h] - y0[h] ||^2          작을수록 좋다

    AOPC (Samek et al. 2016)
        교란 비율을 키워 가며 잰 예측 변화의 평균. 위 comp 와 같은 계열이지만
        관례대로 곡선의 평균으로 보고한다.

    Insertion
        아무것도 없는 상태에서 상위부터 되돌릴 때 예측이 얼마나 빨리 복원되는가.
        ins(h) = mean_k [ 1 - ||f(x|S_k)[h] - y0[h]||^2 / ||f(x_base)[h] - y0[h]||^2 ]
        클수록 좋다

    교란 방식은 전부 **같은 창 안에서 재표집**한다 (0 으로 채우면 분포를
    벗어나 TimeX++ 가 지적한 distribution shift 문제가 생긴다).

정답이 있는 합성 데이터에서만 가능한 것은 :mod:`tsxai.eval.metrics` 의
AUPRC 계열과 아래 :func:`aup_aur` 이다.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch


def _mask_apply(x, sel, keep=False):
    """``sel`` 시점을 교란한다. ``keep=True`` 면 반대로 sel 만 남기고 교란한다."""
    B, L, C = x.shape
    xm = x.clone()
    bidx = torch.arange(B, device=x.device).unsqueeze(1)
    if keep:
        full = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        drop = torch.ones(B, L, dtype=torch.bool, device=x.device)
        drop.scatter_(1, sel, False)
        idx = full[drop].view(B, -1)
        src = torch.randint(0, L, idx.shape, device=x.device)
        xm[bidx.expand_as(idx), idx] = x[bidx.expand_as(idx), src]
    else:
        src = torch.randint(0, L, sel.shape, device=x.device)
        xm[bidx.expand_as(sel), sel] = x[bidx.expand_as(sel), src]
    return xm


@torch.no_grad()
def standard_suite(fc, x, imp, h=None, n_steps=8, y0=None) -> Dict[str, float]:
    """한 중요도 벡터에 대해 표준 지표 네 가지를 한 번에 잰다.

    Args:
        imp: ``(B, L)`` 중요도.
        h: 특정 예측 시점만 채점하려면 인덱스. None 이면 전 시점 평균
           (= 선행연구의 marginal 형태).
    """
    fc.eval()
    x = x.to(fc.device)
    imp = imp.to(fc.device)
    if imp.dim() == 3:
        imp = imp.abs().sum(-1)
    B, L, _ = x.shape
    y0 = fc(x) if y0 is None else y0

    def err(xm):
        d = (fc(xm) - y0) ** 2
        return float(d[:, h].mean() if h is not None else d.mean())

    rank = torch.argsort(imp, dim=1, descending=True)
    fracs = np.linspace(0, 1, n_steps + 1)[1:]          # k=0 은 값이 0 이라 뺀다

    comp, suff, ins = [], [], []
    # 전부 교란한 상태가 insertion 의 출발점이다.
    e_full = err(_mask_apply(x, rank, keep=False))
    for fr in fracs:
        k = max(1, int(round(fr * L)))
        sel = rank[:, :k]
        comp.append(err(_mask_apply(x, sel, keep=False)))
        e_keep = err(_mask_apply(x, sel, keep=True))
        suff.append(e_keep)
        ins.append(1.0 - e_keep / max(e_full, 1e-12))

    return {
        "comprehensiveness": float(np.mean(comp)),
        "sufficiency": float(np.mean(suff)),
        "aopc": float(np.trapezoid(comp, fracs) if hasattr(np, "trapezoid")
                      else np.trapz(comp, fracs)),
        "insertion": float(np.mean(ins)),
    }


# 각 지표에서 "좋다"의 방향. horizon 축의 이득을 부호가 통일된 형태로 만들 때 쓴다.
HIGHER_IS_BETTER = {"comprehensiveness": True, "sufficiency": False,
                    "aopc": True, "insertion": True}


@torch.no_grad()
def standard_horizon_gain(fc, x, E, n_steps=6, horizons: Optional[Sequence[int]] = None
                          ) -> Dict[str, object]:
    """★ 표준 지표 각각에 대해 **horizon 축의 이득**을 잰다.

    우리 주 지표와 같은 논리를 그대로 옮긴다. 예측 시점 h 를 채점하되
        self   그 시점의 설명 행 E[h] 로 고른다
        cross  horizon 평균 설명으로 고른다 (선행연구가 줄 수 있는 최선)
    이득은 "좋다"의 방향에 맞춰 부호를 통일한다. 양수면 축이 도움이 된 것이다.

    이렇게 하는 이유는, 우리 결론이 **우리가 만든 지표에만 성립하는 것이
    아님**을 보이기 위해서다. 주 지표가 자가 정의이므로 이 확인이 필요하다.
    """
    fc.eval()
    x = x.to(fc.device)
    E = E.to(fc.device)
    if E.dim() == 4:
        E = E.abs().sum(-1)
    B, H, L = E.shape
    y0 = fc(x)
    if horizons is None:
        horizons = np.unique(np.linspace(0, H - 1, min(6, H))
                             .round().astype(int)).tolist()
    E_mean = E.mean(dim=1)

    per = {k: [] for k in HIGHER_IS_BETTER}
    self_v = {k: [] for k in HIGHER_IS_BETTER}
    cross_v = {k: [] for k in HIGHER_IS_BETTER}
    for h in horizons:
        s = standard_suite(fc, x, E[:, h], h=h, n_steps=n_steps, y0=y0)
        c = standard_suite(fc, x, E_mean, h=h, n_steps=n_steps, y0=y0)
        for k in HIGHER_IS_BETTER:
            d = s[k] - c[k]
            per[k].append(d if HIGHER_IS_BETTER[k] else -d)
            self_v[k].append(s[k])
            cross_v[k].append(c[k])

    out = {"horizons": list(horizons)}
    for k in HIGHER_IS_BETTER:
        out[k] = {"self": float(np.mean(self_v[k])),
                  "cross": float(np.mean(cross_v[k])),
                  "gain": float(np.mean(per[k])),
                  "frac_h_positive": float(np.mean(np.asarray(per[k]) > 0))}
    return out


# ---------------------------------------------------------------------------
# 정답이 있을 때만 가능한 것 (합성 데이터)
# ---------------------------------------------------------------------------

def aup_aur(importance: np.ndarray, causal: np.ndarray,
            n_thresh: int = 20) -> Dict[str, float]:
    """Dynamask (ICML'21) 의 AUP / AUR 을 옮긴 것.

    원 정의는 mask 의 정보량을 키워 가며 정답 대비 precision 과 recall 을 재고
    각각의 곡선 아래 면적을 보고한다. 여기서는 중요도 상위 비율을 임계로 삼아
    같은 곡선을 만든다.

    Args:
        importance: 임의 형상. 절대값을 쓴다.
        causal: 같은 형상의 bool 정답.
    """
    s = np.abs(np.asarray(importance, dtype=np.float64)).ravel()
    y = np.asarray(causal, dtype=bool).ravel()
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        return {"aup": float("nan"), "aur": float("nan")}
    order = np.argsort(-s)
    prec, rec = [], []
    for fr in np.linspace(0.02, 1.0, n_thresh):
        k = max(1, int(round(fr * s.size)))
        sel = order[:k]
        tp = int(y[sel].sum())
        prec.append(tp / k)
        rec.append(tp / n_pos)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    xs = np.linspace(0.02, 1.0, n_thresh)
    return {"aup": float(trapz(prec, xs) / (xs[-1] - xs[0])),
            "aur": float(trapz(rec, xs) / (xs[-1] - xs[0]))}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """TimeX 계열이 AUPRC 와 함께 보고하는 AUROC (sklearn 없이)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # 동점 처리 (평균 순위)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
