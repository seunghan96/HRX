"""기존 SOTA 시계열 XAI 방법 재구현 — 직접 비교용.

``time_interpret`` 패키지는 이 환경에서 설치 불가(pyicu 빌드 실패)라 논문 정의를
따라 직접 구현했다. 통제 측면에서는 오히려 낫다 — 모든 방법이 같은 forward
인터페이스·같은 교란 연산자·같은 평가 프로토콜을 쓴다.

구현 목록
    Dynamask      Crabbé & van der Schaar, ICML 2021 (arXiv 2106.05303)
    ExtremalMask  Enguehard, ICML 2023 (PMLR v202)
    ContraLSP     Liu et al., ICLR 2024 (arXiv 2401.08552)

⚠️ 세 방법 모두 **원 논문은 classification 대상**이고 출력을 스칼라로 축약한다.
   forecasting에 옮기려면 목적함수를 벡터 출력으로 재정의해야 하는데,
   그 방식이 결과를 좌우하므로 여기서는 **두 가지 모드**를 모두 제공한다:

     ``aggregate`` : 예측 전체를 한 덩어리로 (원 논문에 가장 가까운 이식)
     ``per_horizon``: horizon 마다 독립적으로 마스크를 학습 (horizon 축 부여)

   후자는 원 논문에 없는 확장이며, **기존 방법에 horizon 축을 주면 어떻게 되는가**
   라는 본 연구의 핵심 대조 실험에 필요하다.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tsxai.taps import Forecaster


# ---------------------------------------------------------------------------
# 공통: perturbation operator
# ---------------------------------------------------------------------------

def _perturb(x: torch.Tensor, mask: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """mask=1 이면 원본 유지, 0이면 대체값.

    Args:
        mask: ``(B, L, C)`` in [0,1].
        mode: ``mean`` (계열 평균) | ``zero`` | ``blur`` (이동평균으로 대체)
    """
    if mode == "zero":
        ref = torch.zeros_like(x)
    elif mode == "blur":
        k = max(3, x.shape[1] // 12)
        pad = k // 2
        ref = F.avg_pool1d(
            F.pad(x.transpose(1, 2), (pad, pad), mode="replicate"),
            kernel_size=k, stride=1)[..., : x.shape[1]].transpose(1, 2)
    else:
        ref = x.mean(dim=1, keepdim=True).expand_as(x)
    return mask * x + (1 - mask) * ref


def _total_variation(m: torch.Tensor) -> torch.Tensor:
    """시간축 부드러움 정규화 (Dynamask 의 시간 응집성 항)."""
    return (m[:, 1:] - m[:, :-1]).abs().mean()


# ---------------------------------------------------------------------------
# Dynamask (ICML 2021)
# ---------------------------------------------------------------------------

def dynamask(
    fc: Forecaster,
    x: torch.Tensor,
    keep_ratio: float = 0.2,
    n_iter: int = 200,
    lr: float = 0.1,
    lambda_tv: float = 1.0,
    perturb: str = "mean",
    horizon: Optional[int] = None,
) -> torch.Tensor:
    """(time, feature) 별 중요도를 perturbation mask 학습으로 구한다.

    목적: 마스크 예산(keep_ratio)을 지키면서 **원 예측을 최대한 보존**하는 마스크.
    보존에 필요한 위치 = 중요한 위치.

    Args:
        horizon: None이면 예측 전체(aggregate), 정수면 그 horizon만.

    Returns:
        ``(B, L, C)`` 중요도 (= 학습된 마스크).
    """
    fc.eval()
    x = x.to(fc.device)
    with torch.no_grad():
        y0 = fc(x)
        if horizon is not None:
            y0 = y0[:, horizon: horizon + 1]

    theta = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    for _ in range(n_iter):
        opt.zero_grad(set_to_none=True)
        m = torch.sigmoid(theta)
        with fc.grad_mode(x):
            y = fc(_perturb(x, m, perturb))
        if horizon is not None:
            y = y[:, horizon: horizon + 1]
        # 예측 보존 + 예산 + 시간 부드러움
        loss = ((y - y0) ** 2).mean() \
            + ((m.mean() - keep_ratio) ** 2) * 10.0 \
            + lambda_tv * _total_variation(m)
        loss.backward()
        opt.step()
    return torch.sigmoid(theta).detach()


# ---------------------------------------------------------------------------
# ExtremalMask (ICML 2023)
# ---------------------------------------------------------------------------

class _PerturbNet(nn.Module):
    """입력에 맞춰 학습되는 대체값 생성기 (ExtremalMask의 핵심 차이).

    Dynamask 가 고정 대체값(평균 등)을 쓰는 반면, ExtremalMask 는 대체값 자체를
    **학습**해 전역 시간 구조를 보존하면서 국소 정보만 제거한다.
    """

    def __init__(self, seq_len: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, 1, 5, padding=2),
        )

    def forward(self, x):                       # (B, L, C) -> (B, L, C)
        B, L, C = x.shape
        h = x.permute(0, 2, 1).reshape(B * C, 1, L)
        h = self.net(h)
        return h.reshape(B, C, L).permute(0, 2, 1)


def extremal_mask(
    fc: Forecaster,
    x: torch.Tensor,
    n_iter: int = 200,
    lr: float = 0.05,
    lambda_l1: float = 1.0,
    lambda_tv: float = 0.5,
    horizon: Optional[int] = None,
) -> torch.Tensor:
    """binary mask 와 context-aware 대체값을 **동시에** 학습한다."""
    fc.eval()
    x = x.to(fc.device)
    with torch.no_grad():
        y0 = fc(x)
        if horizon is not None:
            y0 = y0[:, horizon: horizon + 1]

    theta = torch.zeros_like(x, requires_grad=True)
    pnet = _PerturbNet(x.shape[1]).to(fc.device)
    opt = torch.optim.Adam([theta] + list(pnet.parameters()), lr=lr)

    for _ in range(n_iter):
        opt.zero_grad(set_to_none=True)
        m = torch.sigmoid(theta)
        ref = pnet(x)
        with fc.grad_mode(x):
            y = fc(m * x + (1 - m) * ref)
        if horizon is not None:
            y = y[:, horizon: horizon + 1]
        loss = ((y - y0) ** 2).mean() \
            + lambda_l1 * m.abs().mean() \
            + lambda_tv * _total_variation(m)
        loss.backward()
        opt.step()
    return torch.sigmoid(theta).detach()


# ---------------------------------------------------------------------------
# ContraLSP (ICLR 2024)
# ---------------------------------------------------------------------------

def contralsp(
    fc: Forecaster,
    x: torch.Tensor,
    n_iter: int = 200,
    lr: float = 0.05,
    lambda_l0: float = 1.0,
    lambda_tv: float = 0.5,
    noise_scale: float = 0.5,
    horizon: Optional[int] = None,
) -> torch.Tensor:
    """샘플별 sparse gate + counterfactual 대체 + contrastive 항.

    핵심 요소 3가지를 구현한다:
      1. ℓ0 근사 게이트 (hard-concrete) — binary 에 가까운 마스크
      2. 학습된 counterfactual 대체값 — 분포를 유지하는 uninformative 교란
      3. contrastive 항 — 마스크된 입력이 원본과 **구별되도록** 밀어내
         자명해(마스크를 전부 1로 두기)를 방지
    """
    fc.eval()
    x = x.to(fc.device)
    with torch.no_grad():
        y0 = fc(x)
        if horizon is not None:
            y0 = y0[:, horizon: horizon + 1]

    theta = torch.zeros_like(x, requires_grad=True)
    cf = _PerturbNet(x.shape[1]).to(fc.device)
    opt = torch.optim.Adam([theta] + list(cf.parameters()), lr=lr)
    beta, gamma, zeta = 0.66, -0.1, 1.1        # hard-concrete 표준 하이퍼파라미터

    for _ in range(n_iter):
        opt.zero_grad(set_to_none=True)
        # hard-concrete gate (ℓ0 근사)
        u = torch.rand_like(theta).clamp(1e-6, 1 - 1e-6)
        sgm = torch.sigmoid((torch.log(u) - torch.log(1 - u) + theta) / beta)
        m = (sgm * (zeta - gamma) + gamma).clamp(0, 1)

        ref = cf(x) + noise_scale * torch.randn_like(x) * x.std()
        xm = m * x + (1 - m) * ref
        with fc.grad_mode(x):
            y = fc(xm)
        if horizon is not None:
            y = y[:, horizon: horizon + 1]

        # ℓ0 기대값 (열린 게이트 확률)
        l0 = torch.sigmoid(theta - beta * np.log(-gamma / zeta)).mean()
        # contrastive: 마스킹된 입력이 원본과 구별되어야 함
        contrast = -((xm - x) ** 2).mean().clamp(max=1.0)

        loss = ((y - y0) ** 2).mean() + lambda_l0 * l0 \
            + lambda_tv * _total_variation(m) + 0.1 * contrast
        loss.backward()
        opt.step()

    with torch.no_grad():
        return torch.sigmoid(theta).detach()


SOTA_METHODS = {
    "dynamask": dynamask,
    "extremal_mask": extremal_mask,
    "contralsp": contralsp,
}


def run_sota(name: str, fc: Forecaster, x: torch.Tensor, **kw) -> torch.Tensor:
    if name not in SOTA_METHODS:
        raise KeyError(f"미구현 SOTA 방법: {name}. 사용 가능: {sorted(SOTA_METHODS)}")
    return SOTA_METHODS[name](fc, x, **kw)


def sota_horizon_resolved(
    name: str,
    fc: Forecaster,
    x: torch.Tensor,
    horizons: Optional[Sequence[int]] = None,
    **kw,
) -> tuple:
    """★ 기존 SOTA 방법에 **horizon 축을 부여**한 버전.

    원 논문들에는 없는 확장이다. 본 연구의 핵심 주장
    ("기여는 추정기가 아니라 축이다")을 검증하려면 반드시 필요한 대조군.

    Returns:
        ``(E, horizons)`` — E: ``(B, len(horizons), L, C)``
    """
    H = fc.cfg.pred_len
    if horizons is None:
        horizons = np.unique(
            np.linspace(0, H - 1, min(8, H)).round().astype(int)).tolist()
    outs = [run_sota(name, fc, x, horizon=h, **kw) for h in horizons]
    return torch.stack(outs, dim=1), list(horizons)
