"""HRX — Horizon-Resolved Explanation (IDEA-2).

설명을 벡터가 아니라 **행렬** ``E ∈ R^{H×L×C}`` 로 정의한다:
``E[h, t, c]`` = "horizon h의 예측을 만들기 위해 lookback 시점 t(채널 c)를 얼마나 썼는가".

공리 (IDEA-2 §4)
----------------
A1 (선형 정확성) 모델이 선형이면 ``E`` 는 그 가중치 행렬과 **정확히 일치**한다.
    → ``BasicLinear(use_norm=0)`` 이 closed-form 정답을 제공한다. 이 구현의
      correctness는 그 등식으로 검증된다 (tests/test_hrx.py).
A2 (완전성)     IG 방식은 ``sum_t E[h,t,c] == f(x)[h,c] - f(baseline)[h,c]``.
A3 (행 독립성)  ``E[h]`` 는 다른 horizon 정보를 쓰지 않는다.

추정 방법
---------
``jacobian`` : ∂ŷ[h,c] / ∂x[t,c']. 선형 모델에서 A1을 **정확히** 만족.
``ig``       : horizon별 Integrated Gradients. A2(완전성) 만족.
``smoothgrad``: Jacobian에 노이즈 평균 (안정화).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from tsxai.taps import Forecaster


class HRX:
    """임의 forecaster에서 horizon-resolved 설명 행렬을 뽑는다.

    Args:
        fc: :class:`~tsxai.taps.Forecaster`.
        method: ``"jacobian"`` | ``"ig"`` | ``"smoothgrad"``.
        n_steps: IG 적분 스텝 수.
        n_samples: SmoothGrad 샘플 수.
        noise_std: SmoothGrad 노이즈 (입력 std 대비 비율).
    """

    def __init__(
        self,
        fc: Forecaster,
        method: str = "jacobian",
        n_steps: int = 32,
        n_samples: int = 16,
        noise_std: float = 0.1,
        chunk: int = 16,
    ):
        if method not in ("jacobian", "ig", "smoothgrad"):
            raise ValueError(f"알 수 없는 method: {method}")
        self.fc = fc
        self.method = method
        self.n_steps = n_steps
        self.n_samples = n_samples
        self.noise_std = noise_std
        # 한 번의 backward 로 처리할 horizon 수. 배치가 B*chunk 로 불어나므로
        # 사전학습 모델처럼 큰 backbone 에서는 줄여야 메모리가 버틴다.
        self.chunk = chunk

    # -- 핵심 ---------------------------------------------------------------

    def explain(self, x: torch.Tensor, baseline: Optional[torch.Tensor] = None) -> torch.Tensor:
        """설명 행렬을 계산한다.

        Args:
            x: ``(B, L, C)``.
            baseline: IG용 기준점. None이면 채널별 평균으로 채운 상수 시계열
                (0-baseline은 시계열에서 out-of-distribution이라 부적절 —
                TimeX++가 지적한 distribution shift 문제).

        Returns:
            ``(B, H, L, C)`` 텐서.
        """
        self.fc.eval()
        x = x.to(self.fc.device)
        if self.method == "jacobian":
            return self._jacobian(x, chunk=self.chunk)
        if self.method == "smoothgrad":
            return self._smoothgrad(x)
        return self._ig(x, baseline)

    # -- 구현 ---------------------------------------------------------------

    def _grad_wrt_horizon(self, x: torch.Tensor) -> torch.Tensor:
        """모든 (h, c)에 대한 ∂ŷ[h,c]/∂x 를 한 번에.

        H*C 번 backward 대신 배치를 H*C배로 늘려 1회 backward로 처리한다.
        (H*C가 크면 메모리를 위해 청크로 나눈다.)

        Returns: (B, H, C, L, C)  →  호출부에서 대각 채널만 쓰거나 합산
        """
        raise NotImplementedError  # _jacobian이 직접 처리

    def _jacobian(self, x: torch.Tensor, chunk: int = 16) -> torch.Tensor:
        """chunk 개의 horizon 을 한 번의 backward 로 채운다.

        ★ chunk 는 **결과를 바꾸지 않는다**. 복제본마다 자기 leaf 를 가지므로
        어떤 chunk 로 나눠도 같은 행이 나온다 (부록의 batching 식). 오직 배치
        크기와 최대 메모리만 달라진다.

        그래서 OOM 이 나면 chunk 를 반으로 줄여 다시 시도한다. MambaSimple 처럼
        활성값이 큰 backbone 은 GPU 를 남과 나눠 쓸 때 chunk=16 으로 죽는다
        (실측: q25 의 실패 22 건이 전부 OOM 이었다). 죽는 대신 느려지는 쪽이
        낫다.
        """
        B, L, C = x.shape
        H = self.fc.cfg.pred_len
        out = torch.zeros(B, H, L, C, device=x.device)

        with self.fc.grad_mode(x):
            h0 = 0
            while h0 < H:
                try:
                    h1 = min(h0 + chunk, H)
                    k = h1 - h0
                    # 같은 x를 k번 복제해 각 복제본에서 서로 다른 h를 미분
                    xr = x.detach().repeat_interleave(k, dim=0).requires_grad_(True)
                    y = self.fc(xr)                          # (B*k, H, C)
                    hs = torch.arange(h0, h1, device=x.device).repeat(B)
                    # 채널 합: sum_c ŷ[h,c] 에 대한 gradient
                    sel = y[torch.arange(B * k, device=x.device), hs].sum()
                    g, = torch.autograd.grad(sel, xr)        # (B*k, L, C)
                    out[:, h0:h1] = g.view(B, k, L, C)
                    h0 = h1
                except torch.cuda.OutOfMemoryError:
                    if chunk == 1:
                        raise
                    chunk = max(1, chunk // 2)
                    torch.cuda.empty_cache()
        return out

    def _smoothgrad(self, x: torch.Tensor) -> torch.Tensor:
        std = self.noise_std * x.std().clamp_min(1e-6)
        acc = None
        for _ in range(self.n_samples):
            xn = x + torch.randn_like(x) * std
            g = self._jacobian(xn, chunk=self.chunk)
            acc = g if acc is None else acc + g
        return acc / self.n_samples

    def _ig(self, x: torch.Tensor, baseline: Optional[torch.Tensor]) -> torch.Tensor:
        if baseline is None:
            # 채널별 평균으로 채운 상수 시계열 (in-distribution 기준점)
            baseline = x.mean(dim=1, keepdim=True).expand_as(x)
        baseline = baseline.to(x.device)
        diff = x - baseline
        acc = None
        for s in range(self.n_steps):
            a = (s + 0.5) / self.n_steps
            g = self._jacobian(baseline + a * diff, chunk=self.chunk)
            acc = g if acc is None else acc + g
        avg = acc / self.n_steps                      # (B, H, L, C)
        return avg * diff.unsqueeze(1)                # 경로 적분 완성

    # -- 정답 대조 ----------------------------------------------------------

    @torch.no_grad()
    def check_linear_axiom(self, x: torch.Tensor, atol: float = 1e-4) -> Dict[str, float]:
        """A1 검증 — 선형 모델에서 E가 학습된 가중치와 일치하는가.

        ``BasicLinear`` 에서만 의미가 있다 (``true_weight()`` 제공 모델).
        """
        inner = self.fc.model
        if not hasattr(inner, "true_weight"):
            raise TypeError(
                f"{self.fc.name}은 closed-form 정답을 제공하지 않습니다 "
                f"(true_weight 없음).")
        if self.fc.cfg.use_norm:
            raise ValueError(
                "A1 검증은 use_norm=0 (정규화 off)에서만 성립합니다. "
                "instance norm은 모델을 입력 의존적으로 만들어 비선형화합니다.")
        W = inner.true_weight()                       # (H, L)
        with torch.enable_grad():
            E = self.explain(x)                       # (B, H, L, C)
        Emean = E.mean(dim=0)[..., 0]                 # (H, L), 채널 0
        err = (Emean - W).abs()
        return {
            "max_abs_err": err.max().item(),
            "mean_abs_err": err.mean().item(),
            "rel_err": (err.max() / W.abs().max().clamp_min(1e-12)).item(),
            "passed": float(err.max().item() < atol),
            # 선형이면 샘플마다 E가 동일해야 한다 (입력 독립)
            "across_sample_std": E.std(dim=0).max().item(),
        }


# ---------------------------------------------------------------------------
# HRX 지표 (IDEA-2 §3)
# ---------------------------------------------------------------------------

def hrx_metrics(E: torch.Tensor, mass: float = 0.9) -> Dict[str, object]:
    """설명 행렬에서 horizon 구조 지표를 계산한다.

    Args:
        E: ``(B, H, L, C)`` 또는 ``(H, L, C)`` 또는 ``(H, L)``.
        mass: Effective Lookback 정의에 쓸 누적 질량 비율.

    Returns:
        ``effective_lookback`` (H,)  각 horizon이 실제로 보는 최근 구간 길이
        ``horizon_decay``            EL(h)의 h에 대한 선형 회귀 기울기
        ``rank_eff``                 E의 유효 계수 (participation ratio)
        ``rank_ratio``               rank_eff / min(H, L) — 1에 가까울수록 horizon별로 다른 근거
        ``centroid``      (H,)       중요도 질량 중심까지의 시간 거리
        ``row_corr_mean``            인접 horizon 설명 간 평균 상관 (1이면 동일 근거)
    """
    A = E.detach()
    while A.dim() > 3:
        A = A.mean(dim=0)             # 배치 평균
    if A.dim() == 3:
        A = A.abs().sum(dim=-1)       # 채널 합 -> (H, L)
    else:
        A = A.abs()
    A = A.float()
    H, L = A.shape

    # 행별 정규화
    row = A / A.sum(dim=1, keepdim=True).clamp_min(1e-12)

    # Effective Lookback: 최근(t=L-1)부터 거슬러 올라가며 누적 질량이 mass에 도달하는 길이
    rev = row.flip(dims=[1])
    cum = rev.cumsum(dim=1)
    el = (cum < mass).sum(dim=1) + 1
    el = el.clamp(max=L).float()

    # horizon decay: EL(h) 의 기울기
    h_idx = torch.arange(H, device=A.device, dtype=torch.float32)
    hc = h_idx - h_idx.mean()
    denom = (hc * hc).sum().clamp_min(1e-12)
    decay = ((hc * (el - el.mean())).sum() / denom).item()

    # 질량 중심까지의 거리 (최근 시점 기준)
    dist = (L - 1) - torch.arange(L, device=A.device, dtype=torch.float32)
    centroid = (row * dist).sum(dim=1)

    # 유효 계수 (participation ratio of singular values)
    try:
        s = torch.linalg.svdvals(row)
        s2 = s ** 2
        rank_eff = (s2.sum() ** 2 / (s2 ** 2).sum().clamp_min(1e-24)).item()
    except Exception:
        rank_eff = float("nan")

    # 인접 horizon 간 상관
    if H > 1:
        rc = torch.nn.functional.cosine_similarity(row[:-1], row[1:], dim=1)
        row_corr = rc.mean().item()
    else:
        row_corr = float("nan")

    return {
        "effective_lookback": el.cpu().numpy(),
        "horizon_decay": decay,
        "rank_eff": rank_eff,
        "rank_ratio": rank_eff / min(H, L),
        "centroid": centroid.cpu().numpy(),
        "row_corr_mean": row_corr,
        "el_mean": el.mean().item(),
        "el_first": el[0].item(),
        "el_last": el[-1].item(),
    }
