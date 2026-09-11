"""HorizonMask — horizon 조건부 amortized 마스크 학습.

동기 (실측에 근거)
-------------------
전면 비교(n=463)에서 확인된 두 사실:

  1. **horizon 축은 진짜다.** 8/8 방법 모두 축을 부여하면 양수 이득.
  2. **최적 추출기는 마스크 학습 계열이다.** Dynamask+horizon 이 중앙값 +0.0251,
     92% 양수로 1위. per-horizon Jacobian(HRX)은 중위권.

그런데 기존 마스크 방법을 horizon 별로 독립 학습하면 **비용이 H배**이고,
horizon 간 통계적 강도를 공유하지 못한다. 인접 horizon 의 설명은 실제로
매우 유사한데(코사인 유사도 0.85~0.92) 그 구조를 전혀 활용하지 않는 것이다.

방법
----
horizon 임베딩을 조건으로 받는 **하나의** 마스크 생성기를 학습한다::

    m(t | h) = sigmoid( g(x)_t + W·e(h) )

  * 최적화 1회로 모든 horizon 의 마스크를 얻는다 (비용 O(1) vs O(H))
  * horizon 임베딩이 연속적이라 인접 horizon 이 자연히 부드럽게 이어진다
  * ``lambda_couple`` 로 인접 horizon 마스크 차이를 규제해 공유 강도를 조절.
    0이면 완전 독립, 크면 horizon 무시(= 기존 marginal 방법으로 퇴화)
    → **이 한 하이퍼파라미터가 "축이 얼마나 중요한가"를 직접 켜고 끈다.**
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tsxai.methods.sota import _PerturbNet, _perturb, _total_variation
from tsxai.taps import Forecaster


class _MaskNet(nn.Module):
    """입력 x 와 horizon h 를 받아 마스크 로짓을 낸다.

    출력: ``(B, n_h, L, C)``
    """

    def __init__(self, seq_len: int, n_h: int, hidden: int = 32, h_dim: int = 8):
        super().__init__()
        self.n_h = n_h
        self.enc = nn.Sequential(
            nn.Conv1d(1, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
        )
        self.h_embed = nn.Embedding(n_h, h_dim)
        self.head = nn.Conv1d(hidden + h_dim, 1, 5, padding=2)
        # horizon 을 무시하는 해에서 출발하지 않도록 임베딩을 작게 초기화
        nn.init.normal_(self.h_embed.weight, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        z = x.permute(0, 2, 1).reshape(B * C, 1, L)
        f = self.enc(z)                                     # (B*C, hid, L)
        outs = []
        for i in range(self.n_h):
            e = self.h_embed.weight[i].view(1, -1, 1).expand(f.shape[0], -1, L)
            outs.append(self.head(torch.cat([f, e], dim=1)))  # (B*C, 1, L)
        o = torch.stack(outs, dim=1)                        # (B*C, n_h, 1, L)
        return o.reshape(B, C, self.n_h, L).permute(0, 2, 3, 1)   # (B,n_h,L,C)


def horizon_mask(
    fc: Forecaster,
    x: torch.Tensor,
    horizons: Optional[Sequence[int]] = None,
    n_iter: int = 300,
    lr: float = 0.05,
    lambda_l1: float = 1.0,
    lambda_tv: float = 0.5,
    lambda_couple: float = 0.0,
    learn_reference: bool = True,
    hidden: int = 32,
) -> Tuple[torch.Tensor, List[int], Dict[str, float]]:
    """모든 horizon 의 마스크를 **한 번의 최적화**로 학습한다.

    Args:
        lambda_couple: 인접 horizon 마스크 차이에 대한 벌점.
            0 → horizon 완전 독립 / 큰 값 → horizon 무시.
            ⚠️ 실측상 0.05 만 되어도 인접 horizon 코사인 유사도가 1.000 으로
            붙어버려 축이 사라진다(electricity gain +0.189 → +0.0005).
            따라서 기본값은 0 이며, 이 파라미터는 주로 **축의 인과적 기여를
            증명하는 손잡이**로 쓴다 (couple_sweep 참조).
        learn_reference: True면 ExtremalMask 처럼 대체값도 함께 학습.

    Returns:
        ``(E, horizons, info)`` — E: ``(B, len(horizons), L, C)`` 중요도.
    """
    fc.eval()
    x = x.to(fc.device)
    H = fc.cfg.pred_len
    if horizons is None:
        horizons = np.unique(
            np.linspace(0, H - 1, min(8, H)).round().astype(int)).tolist()
    horizons = list(horizons)
    n_h = len(horizons)
    hidx = torch.tensor(horizons, device=x.device, dtype=torch.long)

    with torch.no_grad():
        y0 = fc(x)[:, hidx]                                  # (B, n_h, C)

    net = _MaskNet(x.shape[1], n_h, hidden=hidden).to(fc.device)
    params = list(net.parameters())
    ref_net = None
    if learn_reference:
        ref_net = _PerturbNet(x.shape[1]).to(fc.device)
        params += list(ref_net.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    hist = []
    for _ in range(n_iter):
        opt.zero_grad(set_to_none=True)
        logit = net(x)                                        # (B,n_h,L,C)
        m = torch.sigmoid(logit)
        ref = ref_net(x) if ref_net is not None else \
            x.mean(dim=1, keepdim=True).expand_as(x)

        # horizon 별로 마스킹된 입력을 만들어 한 배치로 묶어 처리
        xm = (m * x.unsqueeze(1) + (1 - m) * ref.unsqueeze(1))   # (B,n_h,L,C)
        B, _, L, C = xm.shape
        with fc.grad_mode(x):
            y = fc(xm.reshape(B * n_h, L, C))                 # (B*n_h, H, C)
        y = y.reshape(B, n_h, H, C)
        y_sel = y[:, torch.arange(n_h), hidx]                 # (B, n_h, C)

        fidelity = ((y_sel - y0) ** 2).mean()
        sparsity = m.abs().mean()
        smooth = (m[:, :, 1:] - m[:, :, :-1]).abs().mean()
        couple = (m[:, 1:] - m[:, :-1]).abs().mean() if n_h > 1 else \
            torch.zeros((), device=x.device)

        loss = fidelity + lambda_l1 * sparsity + lambda_tv * smooth \
            + lambda_couple * couple
        loss.backward()
        opt.step()
        hist.append(float(loss.item()))

    with torch.no_grad():
        E = torch.sigmoid(net(x)).detach()
        # horizon 간 실제 분화 정도 (축이 쓰이고 있는지 진단)
        flat = E.reshape(E.shape[0], n_h, -1)
        cs = F.cosine_similarity(flat[:, :-1], flat[:, 1:], dim=-1).mean().item() \
            if n_h > 1 else float("nan")
    info = {"final_loss": hist[-1] if hist else float("nan"),
            "adjacent_cos": cs,
            "mask_mean": float(E.mean().item()),
            "n_iter": n_iter, "lambda_couple": lambda_couple}
    return E, horizons, info


def couple_sweep(
    fc: Forecaster,
    x: torch.Tensor,
    lambdas=(0.0, 0.002, 0.01, 0.05, 0.25, 1.0),
    **kw,
) -> Dict[str, dict]:
    """★ ``lambda_couple`` 을 쓸어 "horizon 축이 정말 필요한가"를 직접 측정.

    큰 lambda 는 모든 horizon 의 마스크를 하나로 밀어붙인다 (= 기존 marginal 방법).
    이득이 lambda 증가에 따라 사라지면, 그 이득의 출처가 **축 자체**임이 확정된다.
    """
    from tsxai.eval import horizon_resolved_deletion

    out = {}
    for lam in lambdas:
        E, hs, info = horizon_mask(fc, x, lambda_couple=lam, **kw)
        H = fc.cfg.pred_len
        Ef = torch.zeros(E.shape[0], H, E.shape[2], E.shape[3], device=E.device)
        for i, h in enumerate(hs):
            Ef[:, h] = E[:, i]
        d = horizon_resolved_deletion(fc, x, Ef, n_steps=6, horizons=hs)
        out[f"{lam:g}"] = {"gain_mean": d["gain_mean"],
                           "gain_rel": d["gain_rel"],
                           "adjacent_cos": info["adjacent_cos"],
                           "mask_mean": info["mask_mean"]}
    return out
