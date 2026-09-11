"""기존 input-side 설명 방법 (비교군).

모두 ``(B, L, C)`` 중요도를 반환한다 — 즉 **horizon 축이 없다.**
이것이 바로 IDEA-2가 지적하는 구조적 한계이며, 여기서 그대로 구현해
horizon-resolved 설명과 정량 비교한다.

구현 목록
    ``saliency``     |∂(sum_h ŷ_h)/∂x|
    ``grad_x_input`` 위 gradient × 입력
    ``ig``           Integrated Gradients (in-distribution baseline)
    ``occlusion``    구간 폐색(occlusion) 후 예측 변화
    ``tsr``          Temporal Saliency Rescaling (NeurIPS'20) — 시계열 표준 보정
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch

from tsxai.methods.trace import corrupt_segment
from tsxai.taps import Forecaster


def _sum_horizon_grad(fc: Forecaster, x: torch.Tensor) -> torch.Tensor:
    """∂(sum_{h,c} ŷ)/∂x  ->  (B, L, C)"""
    fc.eval()
    with fc.grad_mode(x):
        xg = x.detach().clone().requires_grad_(True)
        y = fc(xg)
        g, = torch.autograd.grad(y.sum(), xg)
    return g


def saliency(fc: Forecaster, x: torch.Tensor) -> torch.Tensor:
    return _sum_horizon_grad(fc, x).abs()


def grad_x_input(fc: Forecaster, x: torch.Tensor) -> torch.Tensor:
    return (_sum_horizon_grad(fc, x) * x).abs()


def integrated_gradients(
    fc: Forecaster,
    x: torch.Tensor,
    baseline: Optional[torch.Tensor] = None,
    n_steps: int = 32,
) -> torch.Tensor:
    if baseline is None:
        baseline = x.mean(dim=1, keepdim=True).expand_as(x)
    diff = x - baseline
    acc = torch.zeros_like(x)
    for s in range(n_steps):
        a = (s + 0.5) / n_steps
        acc = acc + _sum_horizon_grad(fc, baseline + a * diff)
    return (acc / n_steps * diff).abs()


@torch.no_grad()
def occlusion(
    fc: Forecaster,
    x: torch.Tensor,
    window: int = 8,
    mode: str = "shuffle",
) -> torch.Tensor:
    """구간 폐색 후 예측 변화. 구간 내 모든 시점에 같은 값을 부여한다."""
    fc.eval()
    B, L, C = x.shape
    y0 = fc(x)
    imp = torch.zeros(B, L, C, device=x.device)
    gen = torch.Generator(device="cpu").manual_seed(0)
    for t0 in range(0, L, window):
        t1 = min(t0 + window, L)
        xc = corrupt_segment(x, t0, t1, mode, gen)
        d = (fc(xc) - y0).abs().mean(dim=(1, 2))       # (B,)
        imp[:, t0:t1, :] = d.view(B, 1, 1)
    return imp


def temporal_saliency_rescaling(
    fc: Forecaster,
    x: torch.Tensor,
    base: str = "saliency",
) -> torch.Tensor:
    """TSR (Ismail et al., NeurIPS 2020).

    2단계: (1) 시점 t 전체를 마스킹했을 때의 중요도 ``time_rel[t]`` 를 구하고,
    (2) 시점 내 feature 중요도를 그 값으로 rescale 한다.
    univariate(C=1)에서는 사실상 time relevance만 남는다.
    """
    fc.eval()
    B, L, C = x.shape
    base_fn: Callable = {"saliency": saliency, "grad_x_input": grad_x_input}[base]
    S = base_fn(fc, x)                                   # (B, L, C)

    # time relevance: 시점 t를 계열 평균으로 대체했을 때 설명이 얼마나 바뀌는가
    with torch.no_grad():
        y0 = fc(x)
    time_rel = torch.zeros(B, L, device=x.device)
    mean_v = x.mean(dim=1, keepdim=True)
    for t in range(L):
        xm = x.clone()
        xm[:, t] = mean_v[:, 0]
        with torch.no_grad():
            time_rel[:, t] = (fc(xm) - y0).abs().mean(dim=(1, 2))

    denom = S.sum(dim=2, keepdim=True).clamp_min(1e-12)
    return S / denom * time_rel.unsqueeze(-1)


BASELINES: Dict[str, Callable] = {
    "saliency": saliency,
    "grad_x_input": grad_x_input,
    "ig": integrated_gradients,
    "occlusion": occlusion,
    "tsr": temporal_saliency_rescaling,
}


def run_baseline(name: str, fc: Forecaster, x: torch.Tensor, **kw) -> torch.Tensor:
    if name not in BASELINES:
        raise KeyError(f"알 수 없는 baseline '{name}'. 사용 가능: {sorted(BASELINES)}")
    return BASELINES[name](fc, x, **kw)


# ---------------------------------------------------------------------------
# ★ Horizon-resolved 변형 — 공정 비교를 위한 필수 대조군
# ---------------------------------------------------------------------------
# HRX 를 기존 방법과 "marginal 대 marginal" 로 비교하면 불공정하다.
# HRX 의 주장은 "더 나은 귀속"이 아니라 "horizon 축이 존재하고 측정 가능하다"이다.
# 따라서 올바른 대조는 **기존 방법에도 horizon 축을 부여한 버전**이다.
# 그렇게 해도 이득이 남으면 발견은 '축'에 관한 것이고, 사라지면 추정기 문제다.
# ---------------------------------------------------------------------------

def _grad_one_horizon(fc, x: torch.Tensor, h: int) -> torch.Tensor:
    """∂(sum_c ŷ[h,c])/∂x  ->  (B, L, C)"""
    fc.eval()
    with fc.grad_mode(x):
        xg = x.detach().clone().requires_grad_(True)
        y = fc(xg)
        g, = torch.autograd.grad(y[:, h].sum(), xg)
    return g


def horizon_resolved(
    name: str,
    fc: Forecaster,
    x: torch.Tensor,
    horizons=None,
    n_steps: int = 16,
    window: int = 8,
) -> torch.Tensor:
    """기존 방법을 horizon 별로 계산해 ``(B, H', L, C)`` 로 반환한다.

    Args:
        name: ``saliency`` | ``grad_x_input`` | ``ig`` | ``occlusion``
        horizons: 계산할 horizon 인덱스 (None이면 균등 8개).

    Returns:
        ``(E, horizons)`` — E: (B, len(horizons), L, C)
    """
    H = fc.cfg.pred_len
    if horizons is None:
        horizons = np.unique(np.linspace(0, H - 1, min(8, H)).round().astype(int)).tolist()
    x = x.to(fc.device)
    out = []

    if name in ("saliency", "grad_x_input"):
        for h in horizons:
            g = _grad_one_horizon(fc, x, h)
            out.append((g * x).abs() if name == "grad_x_input" else g.abs())

    elif name == "ig":
        base = x.mean(dim=1, keepdim=True).expand_as(x)
        diff = x - base
        for h in horizons:
            acc = torch.zeros_like(x)
            for s in range(n_steps):
                a = (s + 0.5) / n_steps
                acc = acc + _grad_one_horizon(fc, base + a * diff, h)
            out.append((acc / n_steps * diff).abs())

    elif name == "occlusion":
        with torch.no_grad():
            y0 = fc(x)
            B, L, C = x.shape
            gen = torch.Generator(device="cpu").manual_seed(0)
            imp = torch.zeros(B, len(horizons), L, C, device=x.device)
            for t0 in range(0, L, window):
                t1 = min(t0 + window, L)
                yc = fc(corrupt_segment(x, t0, t1, "shuffle", gen))
                for hi, h in enumerate(horizons):
                    d = (yc[:, h] - y0[:, h]).abs().mean(dim=1)      # (B,)
                    imp[:, hi, t0:t1, :] = d.view(B, 1, 1)
            return imp, horizons
    else:
        raise KeyError(f"horizon-resolved 미지원: {name}")

    return torch.stack(out, dim=1), horizons


HORIZON_RESOLVED = ("saliency", "grad_x_input", "ig", "occlusion")


# ---------------------------------------------------------------------------
# 비교표의 비용 열을 채우기 위해 추가한 추정기들
# ---------------------------------------------------------------------------
# 비교표에 비용을 적기로 했으면, 채울 수 있는 칸은 채워야 한다. 논문에 실린
# 수치를 옮기면 하드웨어와 길이가 달라 비교가 안 되므로 직접 잰다.
# 아래는 **별도의 생성기나 explainer 학습이 필요 없는** 방법들이다.
# 그런 학습이 필요한 것(FIT, WinIT, TimeX, TimeX++, ForecastCF)은 원 논문의
# 보조 모델까지 재현해야 공정하므로 표에서 빈칸으로 남긴다.
# ---------------------------------------------------------------------------

def smoothgrad(fc: Forecaster, x: torch.Tensor, n_samples: int = 16,
               noise_std: float = 0.1) -> torch.Tensor:
    """SmoothGrad (Smilkov et al., 2017). 잡음을 더한 입력의 gradient 평균."""
    fc.eval()
    sd = float(x.std()) * noise_std
    acc = torch.zeros_like(x)
    for _ in range(n_samples):
        acc += _sum_horizon_grad(fc, x + torch.randn_like(x) * sd).abs()
    return acc / n_samples


def win_tsr(fc: Forecaster, x: torch.Tensor, window: int = 8,
            base: str = "saliency") -> torch.Tensor:
    """WinTSR — TSR 의 창(window) 판본.

    TSR 은 시점을 하나씩 가려 L 번 forward 한다. WinTSR 은 인접 시점을 창으로
    묶어 가리므로 forward 가 L/window 번으로 줄고, 시점 사이의 시간 의존성을
    한 번에 건드린다.
    """
    fc.eval()
    B, L, C = x.shape
    base_fn: Callable = {"saliency": saliency, "grad_x_input": grad_x_input}[base]
    S = base_fn(fc, x)
    with torch.no_grad():
        y0 = fc(x)
    rel = torch.zeros(B, L, device=x.device)
    mean_v = x.mean(dim=1, keepdim=True)
    for t0 in range(0, L, window):
        t1 = min(t0 + window, L)
        xm = x.clone()
        xm[:, t0:t1] = mean_v
        with torch.no_grad():
            d = (fc(xm) - y0).abs().mean(dim=(1, 2))
        rel[:, t0:t1] = d.unsqueeze(1)
    denom = S.sum(dim=2, keepdim=True).clamp_min(1e-12)
    return S / denom * rel.unsqueeze(-1)


@torch.no_grad()
def window_shap(fc: Forecaster, x: torch.Tensor, window: int = 8,
                n_samples: int = 64, seed: int = 0) -> torch.Tensor:
    """WindowSHAP 계열 — 인접 시점을 창으로 묶은 표집 Shapley.

    시점 하나를 player 로 두면 조합이 2^L 이라 계산이 불가능하다. 원 논문처럼
    창을 player 로 두고 무작위 순열에서 한계기여를 누적한다.
    """
    fc.eval()
    B, L, C = x.shape
    n_win = (L + window - 1) // window
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = x.mean(dim=1, keepdim=True).expand(B, L, C).clone()
    phi = torch.zeros(B, n_win, device=x.device)
    for _ in range(n_samples):
        perm = torch.randperm(n_win, generator=g).tolist()
        cur = base.clone()
        prev = fc(cur).mean(dim=(1, 2))
        for w in perm:
            t0, t1 = w * window, min((w + 1) * window, L)
            cur[:, t0:t1] = x[:, t0:t1]
            now = fc(cur).mean(dim=(1, 2))
            phi[:, w] += (now - prev)
            prev = now
    phi /= n_samples
    out = torch.zeros(B, L, device=x.device)
    for w in range(n_win):
        t0, t1 = w * window, min((w + 1) * window, L)
        out[:, t0:t1] = (phi[:, w] / max(t1 - t0, 1)).unsqueeze(1)
    return out.abs().unsqueeze(-1).expand(B, L, C).contiguous()


@torch.no_grad()
def ts_lime(fc: Forecaster, x: torch.Tensor, n_segments: int = 12,
            n_samples: int = 128, seed: int = 0) -> torch.Tensor:
    """TS-MULE / LIME 계열 — 구간 단위 이진 마스크로 국소 선형 대리모형을 적합.

    구간을 켜고 끈 이진 벡터를 설계행렬로, 그때의 예측 변화를 반응으로 두고
    가중 최소제곱을 푼다. 계수의 크기가 구간 중요도다.
    """
    fc.eval()
    B, L, C = x.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    bounds = [(int(i * L / n_segments), int((i + 1) * L / n_segments))
              for i in range(n_segments)]
    base = x.mean(dim=1, keepdim=True).expand(B, L, C).clone()
    Z = (torch.rand(n_samples, n_segments, generator=g) > 0.5).float()
    Y = torch.zeros(n_samples, B, device=x.device)
    for i in range(n_samples):
        xm = base.clone()
        for s, (t0, t1) in enumerate(bounds):
            if Z[i, s] > 0:
                xm[:, t0:t1] = x[:, t0:t1]
        Y[i] = fc(xm).mean(dim=(1, 2))
    Zd = Z.to(x.device)
    # 켜진 구간이 많을수록 원본에 가까우므로 가중치를 준다 (LIME 의 근접 커널)
    w = torch.exp(-((n_segments - Zd.sum(1)) / max(n_segments, 1)) ** 2 / 0.5)
    Zw = torch.cat([Zd, torch.ones(n_samples, 1, device=x.device)], dim=1)
    W = torch.diag(w)
    A = Zw.T @ W @ Zw + 1e-3 * torch.eye(n_segments + 1, device=x.device)
    coef = torch.linalg.solve(A, Zw.T @ W @ Y)          # (n_seg+1, B)
    out = torch.zeros(B, L, device=x.device)
    for s, (t0, t1) in enumerate(bounds):
        out[:, t0:t1] = (coef[s].abs() / max(t1 - t0, 1)).unsqueeze(1)
    return out.unsqueeze(-1).expand(B, L, C).contiguous()


BASELINES.update({
    "smoothgrad": smoothgrad,
    "wintsr": win_tsr,
    "window_shap": window_shap,
    "ts_lime": ts_lime,
})
