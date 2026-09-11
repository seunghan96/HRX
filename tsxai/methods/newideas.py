"""새 아이디어 4종 — horizon 축이 확인된 뒤 자연히 따라오는 질문들.

지금까지 확정된 것:
  * horizon 축은 실재하며 8/8 방법에서 양수 이득
  * 최적 추출기는 마스크 학습 계열 (Dynamask+축)
  * amortized HorizonMask 는 불안정해 폐기

여기서 여는 네 방향:

  N1 FreqHorizon   주파수 × horizon 2차원 설명.
                   "긴 예측은 저주파에, 짧은 예측은 고주파에 의존하는가?"
                   기존 주파수 XAI(FreqLens/SpectralX)에는 horizon 축이,
                   horizon 연구에는 주파수 축이 없다. 둘 다 가진 건 없다.

  N2 LookbackUtil  설명의 **실용 가치** — EL(h) 로 horizon 별 lookback 을 정하면
                   실제로 예측이 좋아지는가? XAI 논문의 최대 약점("그래서 뭐?")에 대한 답.

  N3 Transfer      설명이 아키텍처를 건너 전이되는가? A 의 설명으로 B 를 지웠을 때
                   B 자신의 설명만큼 잘 작동하면, 둘은 같은 의존성을 학습한 것이다.

  N4 ErrorPredict  설명의 불안정성이 예측 실패를 예고하는가?
                   맞으면 설명이 **운영상 쓸모**를 얻는다.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tsxai.methods.hrx import HRX, hrx_metrics
from tsxai.taps import Forecaster


# ---------------------------------------------------------------------------
# N1. 주파수 × horizon 2차원 설명
# ---------------------------------------------------------------------------

def freq_horizon(
    fc: Forecaster,
    x: torch.Tensor,
    n_bands: int = 8,
    horizons: Optional[Sequence[int]] = None,
    mode: str = "ablate",
) -> Dict[str, object]:
    """주파수 대역 × horizon 격자 위의 중요도.

    입력을 rFFT 로 옮겨 대역별로 제거한 뒤 각 horizon 예측이 얼마나 변하는지 잰다.
    시간 도메인 교란과 달리 **주기 성분을 정확히 겨냥**할 수 있다.

    Returns:
        ``imp`` (n_bands, n_h)  대역×horizon 중요도
        ``band_edges``, ``horizons``
        ``lowfreq_shift``  긴 horizon 일수록 저주파에 의존하는 정도
            (대역 무게중심의 horizon 회귀 기울기; 음수면 저주파로 이동)
    """
    fc.eval()
    x = x.to(fc.device)
    B, L, C = x.shape
    H = fc.cfg.pred_len
    if horizons is None:
        horizons = np.unique(
            np.linspace(0, H - 1, min(8, H)).round().astype(int)).tolist()
    horizons = list(horizons)

    with torch.no_grad():
        y0 = fc(x)
        Xf = torch.fft.rfft(x, dim=1)                       # (B, L//2+1, C)
        n_f = Xf.shape[1]
        edges = np.unique(np.linspace(0, n_f, n_bands + 1).round().astype(int))
        imp = np.zeros((len(edges) - 1, len(horizons)), dtype=np.float32)
        for bi in range(len(edges) - 1):
            Z = Xf.clone()
            Z[:, edges[bi]:edges[bi + 1]] = 0               # 해당 대역 제거
            xb = torch.fft.irfft(Z, n=L, dim=1)
            yb = fc(xb)
            for hi, h in enumerate(horizons):
                imp[bi, hi] = (yb[:, h] - y0[:, h]).abs().mean().item()

    # horizon 별 대역 무게중심 → 저주파 이동 여부
    centers = 0.5 * (edges[:-1] + edges[1:]) / max(n_f, 1)
    w = imp / np.maximum(imp.sum(axis=0, keepdims=True), 1e-12)
    centroid = (w * centers[:, None]).sum(axis=0)           # (n_h,)
    hh = np.asarray(horizons, dtype=float)
    hc = hh - hh.mean()
    slope = float((hc * (centroid - centroid.mean())).sum() /
                  max((hc * hc).sum(), 1e-12))
    return {
        "imp": imp, "band_edges": edges.tolist(), "horizons": horizons,
        "band_centers": centers.tolist(), "centroid": centroid.tolist(),
        "lowfreq_shift": slope,
        # 주파수 축에서도 horizon 분화가 있는가
        "adjacent_cos": float(np.mean([
            float(np.dot(w[:, i], w[:, i + 1]) /
                  max(np.linalg.norm(w[:, i]) * np.linalg.norm(w[:, i + 1]), 1e-12))
            for i in range(w.shape[1] - 1)])) if w.shape[1] > 1 else float("nan"),
    }


# ---------------------------------------------------------------------------
# N2. 설명의 실용 가치 — horizon 별 lookback 선택
# ---------------------------------------------------------------------------

@torch.no_grad()
def lookback_utility(
    fc: Forecaster,
    x: torch.Tensor,
    y: torch.Tensor,
    horizons: Optional[Sequence[int]] = None,
    fracs=(0.125, 0.25, 0.5, 0.75, 1.0),
) -> Dict[str, object]:
    """"설명이 말한 만큼만 보면 예측이 유지되는가?"

    EL(h) 는 "horizon h 가 실제로 보는 최근 구간 길이"다. 그 길이만 남기고
    나머지를 지웠을 때 horizon h 의 오차가 유지된다면, 설명이 **실제로 쓸모 있는
    운영 정보**(horizon 별 필요 입력 길이)를 준다는 뜻이다.

    비교군: 모든 horizon 에 같은 길이를 쓰는 고정 정책.

    Returns:
        ``el_mse``     EL(h) 기반 가변 길이 정책의 오차
        ``fixed_mse``  같은 평균 길이를 쓰는 고정 정책의 오차
        ``advantage``  fixed − el  (양수면 설명 기반 정책이 낫다)
    """
    fc.eval()
    x = x.to(fc.device)
    y = y.to(fc.device)
    B, L, C = x.shape
    H = fc.cfg.pred_len
    if horizons is None:
        horizons = np.unique(
            np.linspace(0, H - 1, min(8, H)).round().astype(int)).tolist()

    with torch.enable_grad():
        E = HRX(fc).explain(x)                              # (B,H,L,C)
    met = hrx_metrics(E)
    el = np.asarray(met["effective_lookback"], dtype=float)  # (H,)

    def trunc(keep: int):
        xm = x.clone()
        if keep < L:
            xm[:, : L - keep] = x.mean(dim=1, keepdim=True).expand_as(x)[:, : L - keep]
        return fc(xm)

    # EL 기반 가변 정책
    cache: Dict[int, torch.Tensor] = {}
    el_err, fixed_err, keeps = [], [], []
    mean_keep = int(np.clip(np.mean([el[h] for h in horizons]), 1, L))
    y_fixed = trunc(mean_keep)
    for h in horizons:
        k = int(np.clip(round(el[h]), 1, L))
        keeps.append(k)
        if k not in cache:
            cache[k] = trunc(k)
        el_err.append(((cache[k][:, h] - y[:, h]) ** 2).mean().item())
        fixed_err.append(((y_fixed[:, h] - y[:, h]) ** 2).mean().item())

    # 전체 lookback 대비 손실 (얼마나 잘라도 되는가)
    y_full = fc(x)
    full_err = [((y_full[:, h] - y[:, h]) ** 2).mean().item() for h in horizons]

    curve = {}
    for f in fracs:
        k = max(1, int(round(f * L)))
        yk = trunc(k)
        curve[f"{f:g}"] = float(np.mean(
            [((yk[:, h] - y[:, h]) ** 2).mean().item() for h in horizons]))

    return {
        "horizons": list(horizons),
        "el_keeps": keeps,
        "mean_keep": mean_keep,
        "el_mse": float(np.mean(el_err)),
        "fixed_mse": float(np.mean(fixed_err)),
        "full_mse": float(np.mean(full_err)),
        "advantage": float(np.mean(fixed_err) - np.mean(el_err)),
        "advantage_rel": float((np.mean(fixed_err) - np.mean(el_err)) /
                               max(np.mean(fixed_err), 1e-12)),
        "trunc_curve": curve,
    }


# ---------------------------------------------------------------------------
# N3. 아키텍처 간 설명 전이
# ---------------------------------------------------------------------------

@torch.no_grad()
def explanation_transfer(
    src: Forecaster,
    dst: Forecaster,
    x: torch.Tensor,
    E_src: torch.Tensor,
    E_dst: torch.Tensor,
    horizons: Optional[Sequence[int]] = None,
    n_steps: int = 6,
) -> Dict[str, float]:
    """A 모델의 설명으로 B 모델 입력을 지웠을 때 B 가 얼마나 무너지는가.

    B 자신의 설명만큼 잘 무너뜨리면 두 모델은 **같은 의존성**을 학습한 것이다.
    설명의 유사도가 아니라 **기능적 등가성**을 재는 것이 요점.

    Returns:
        ``transfer_ratio``  (src 설명의 파괴력) / (dst 자기 설명의 파괴력).
            1에 가까우면 완전 전이, 0에 가까우면 전혀 다른 의존성.
    """
    from tsxai.eval import deletion_curve

    x = x.to(dst.device)
    imp_s = E_src.abs().sum(dim=1).to(dst.device)
    imp_d = E_dst.abs().sum(dim=1).to(dst.device)
    a = deletion_curve(dst, x, imp_s, n_steps=n_steps, order="morf")["auc"]
    b = deletion_curve(dst, x, imp_d, n_steps=n_steps, order="morf")["auc"]
    rnd = deletion_curve(dst, x, torch.rand_like(imp_d), n_steps=n_steps,
                         order="morf")["auc"]
    # 무작위 기준선을 빼서 정규화
    num, den = a - rnd, b - rnd
    return {
        "src_auc": a, "dst_auc": b, "random_auc": rnd,
        "transfer_ratio": float(num / den) if abs(den) > 1e-12 else float("nan"),
        "cos_similarity": float(F.cosine_similarity(
            imp_s.flatten().unsqueeze(0), imp_d.flatten().unsqueeze(0)).item()),
    }


# ---------------------------------------------------------------------------
# N4. 설명 불안정성 → 예측 실패 예고
# ---------------------------------------------------------------------------

def explanation_instability(
    fc: Forecaster,
    x: torch.Tensor,
    y: torch.Tensor,
    n_noise: int = 5,
    noise_std: float = 0.05,
) -> Dict[str, object]:
    """설명이 흔들리는 샘플이 실제로 예측도 틀리는가.

    입력에 작은 노이즈를 넣어 설명을 여러 번 구하고, 샘플별 설명의 분산을
    **불안정성 점수**로 삼는다. 그 점수가 예측 오차와 상관되면,
    설명이 **사전 신뢰도 지표**로 쓰일 수 있다.

    Returns:
        ``corr_error``  불안정성 ↔ 실제 예측 오차의 상관 (샘플 단위)
        ``auc_top_decile``  불안정성 상위 10% 샘플의 평균 오차 / 전체 평균
    """
    fc.eval()
    x = x.to(fc.device)
    y = y.to(fc.device)
    hrx = HRX(fc)
    base = hrx.explain(x)                                   # (B,H,L,C)
    acc = []
    std = noise_std * x.std()
    for _ in range(n_noise):
        e = hrx.explain(x + torch.randn_like(x) * std)
        acc.append(e)
    stack = torch.stack(acc, dim=0)                          # (n, B,H,L,C)
    instab = stack.std(dim=0).abs().mean(dim=(1, 2, 3))      # (B,)

    with torch.no_grad():
        err = ((fc(x) - y) ** 2).mean(dim=(1, 2))            # (B,)

    a = instab.detach().cpu().numpy()
    b = err.detach().cpu().numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    corr = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 \
        and a[ok].std() > 1e-12 and b[ok].std() > 1e-12 else float("nan")
    k = max(1, int(0.1 * len(a)))
    top = np.argsort(-a)[:k]
    return {
        "corr_error": corr,
        "top_decile_ratio": float(b[top].mean() / max(b.mean(), 1e-12)),
        "instability_mean": float(a.mean()),
        "error_mean": float(b.mean()),
    }
