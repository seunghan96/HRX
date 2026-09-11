"""RegimeLens — 레짐 전환 시 내부 계산의 전환을 설명 (IDEA-4).

기존 XAI는 "이 예측에 무엇이 중요했나"라는 **정적** 질문만 던진다.
여기서는 질문을 바꾼다: **"레짐이 A에서 B로 바뀔 때 모델은 무엇을 다르게 계산하는가?"**

Mechanism Divergence (IDEA-4 §4)
    단순히 활성이 달라진 feature가 아니라,
    **활성이 달라졌고 그 변화가 예측을 실제로 바꾼** feature 집합을 찾는다.

feature 3분류
    Shared     두 레짐에서 동일하게 쓰임      → 모델의 안정적 코어
    Switching  레짐에 따라 켜지고 꺼짐        → 실제로 적응하는 부분
    Detector   전환 자체에 반응               → Dissecting Chronos의 mid-encoder 발견에 대응

핵심 실증 질문
    SOTA forecaster에 switching circuit이 **존재하는가**?
    존재하지 않는다면 — 그것이 비정상 데이터에서의 성능 한계에 대한 기계적 설명이 된다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tsxai.taps import Forecaster, TapManager


@dataclass
class RegimeReport:
    delta: np.ndarray            # (n_feat,) 레짐 간 평균 활성 차이 |E_B - E_A|
    effect: np.ndarray           # (n_feat,) 레짐 A 값으로 freeze 했을 때 예측 변화
    causal: np.ndarray           # (n_feat,) 일반 ablation 효과 (Shared 판정용)
    feat_index: List[Tuple[str, int]]
    delta_thr: float
    effect_thr: float
    causal_thr: float
    pred_var: float = 1.0

    @property
    def switching(self) -> np.ndarray:
        """활성이 바뀌고, 그 변화가 예측에 영향을 준다."""
        return (self.delta >= self.delta_thr) & (self.effect >= self.effect_thr)

    @property
    def shared(self) -> np.ndarray:
        """예측에는 중요하지만 레짐 간 활성이 거의 같다."""
        return (self.delta < self.delta_thr) & (self.causal >= self.causal_thr)

    @property
    def switching_ratio(self) -> float:
        """★ 핵심 수치. 0에 가까우면 '모델이 레짐에 적응하지 않는다'는 증거."""
        return float(self.switching.mean())

    @property
    def shared_ratio(self) -> float:
        return float(self.shared.mean())

    def switching_curve(self, deltas=(0.05, 0.1, 0.25, 0.5, 1.0)) -> Dict[str, float]:
        """delta 임계를 쓸어가며 본 switching 비율 — 임계 의존성 점검."""
        return {f"{d:g}": float(((self.delta >= d) &
                                 (self.effect >= self.effect_thr)).mean())
                for d in deltas}

    def summary(self) -> str:
        return (f"switching={self.switching_ratio:.3f} shared={self.shared_ratio:.3f} "
                f"n_feat={len(self.feat_index)}")


class RegimeLens:
    """레짐 간 mechanism divergence를 측정한다.

    Args:
        fc: forecaster.
        taps: 사용할 tap.
        delta_threshold: 표준화된 활성 변화량 임계 (효과크기).
        effect_threshold: 출력 분산 대비 상대 개입 효과 임계.
    """

    def __init__(
        self,
        fc: Forecaster,
        taps: Optional[Sequence[str]] = None,
        delta_threshold: float = 0.1,
        effect_threshold: float = 1e-3,
    ):
        self.fc = fc
        self.tm: TapManager = fc.taps(taps)
        # ⚠️ 분위수 임계를 쓰면 switching_ratio가 (1-분위수)에 구조적으로 묶인다
        #    (예: 0.75 분위수 → switching ≤ 0.25). 절대 척도를 쓴다.
        #  delta_threshold : |E_B[a_f] - E_A[a_f]| / std_pooled(a_f)  (효과크기, Cohen's d 유사)
        #  effect_threshold: ΔMSE / Var(ŷ_B)                          (출력 분산 대비)
        self.delta_threshold = delta_threshold
        self.effect_threshold = effect_threshold

    # -- 내부 --------------------------------------------------------------

    @torch.no_grad()
    def _feature_stats(self, x: torch.Tensor):
        """tap별 (평균, 표준편차) 와 feature 인덱스."""
        acts, _ = self.tm.read(x.to(self.fc.device))
        means, stds, index = {}, {}, []
        for tap in self.tm.names:
            a = acts[tap]
            d = self.tm.feat_dim(tap) % a.dim()
            other = [i for i in range(a.dim()) if i != d]
            means[tap] = a.mean(dim=other) if other else a
            stds[tap] = a.std(dim=other) if other else torch.zeros_like(a)
            index += [(tap, i) for i in range(means[tap].shape[0])]
        return means, stds, index

    @torch.no_grad()
    def _feature_means(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor],
                                                       List[Tuple[str, int]]]:
        m, _, idx = self._feature_stats(x)
        return m, idx

    # -- 공개 --------------------------------------------------------------

    @torch.no_grad()
    def diff(self, x_a: torch.Tensor, x_b: torch.Tensor) -> RegimeReport:
        """레짐 A/B 배치를 받아 switching circuit을 찾는다.

        절차 (IDEA-4 §5)
            1. 레짐별 평균 활성 수집 → delta
            2. **cross-regime activation patching**:
               레짐 B 입력을 넣되 feature를 레짐 A의 값으로 freeze
               → 예측이 얼마나 A쪽으로 끌려가는가 = effect
            3. 일반 ablation → causal (Shared 판정용)
        """
        self.fc.eval()
        x_a = x_a.to(self.fc.device)
        x_b = x_b.to(self.fc.device)

        mean_a, std_a, index = self._feature_stats(x_a)
        mean_b, std_b, _ = self._feature_stats(x_b)

        y_b = self.fc(x_b)
        pred_var = float(y_b.var().item())

        delta, effect, causal = [], [], []
        for tap, f in index:
            va, vb = mean_a[tap][f].item(), mean_b[tap][f].item()
            # 표준화된 효과크기 — feature 스케일에 좌우되지 않게
            pooled = float(((std_a[tap][f] ** 2 + std_b[tap][f] ** 2) / 2).sqrt().item())
            delta.append(abs(vb - va) / max(pooled, 1e-8))
            # cross-regime patch: B 입력 + A 값으로 고정
            y_patched = self.tm.ablate(x_b, tap, feats=f, value=va)
            effect.append((y_patched - y_b).pow(2).mean().item() / max(pred_var, 1e-12))
            # 일반 ablation (B 자신의 평균으로) — 예측에 중요한가
            y_abl = self.tm.ablate(x_b, tap, feats=f, value=vb)
            causal.append((y_abl - y_b).pow(2).mean().item() / max(pred_var, 1e-12))

        delta = np.asarray(delta, dtype=np.float32)
        effect = np.asarray(effect, dtype=np.float32)
        causal = np.asarray(causal, dtype=np.float32)

        return RegimeReport(
            delta=delta, effect=effect, causal=causal, feat_index=index,
            delta_thr=self.delta_threshold,
            effect_thr=self.effect_threshold,
            causal_thr=self.effect_threshold,
            pred_var=pred_var,
        )

    @torch.no_grad()
    def detector_latency(
        self,
        x_pre: torch.Tensor,
        x_post: torch.Tensor,
        switch_frac: float = 0.5,
        n_probe: int = 12,
    ) -> Dict[str, object]:
        """전환 감지 지연 — 전환 후 몇 스텝 만에 내부 상태가 새 레짐처럼 되는가.

        전환 시점부터 점진적으로 새 레짐 데이터를 노출시키며,
        내부 활성이 "완전한 새 레짐" 상태에 얼마나 빨리 수렴하는지 측정한다.

        Returns:
            ``steps``, ``similarity`` (새 레짐 대비 코사인 유사도),
            ``latency`` (유사도가 0.9에 도달하는 스텝 수, 없으면 nan)
        """
        self.fc.eval()
        x_pre = x_pre.to(self.fc.device)
        x_post = x_post.to(self.fc.device)
        L = x_pre.shape[1]
        s0 = int(L * switch_frac)

        def vec(x):
            m, _ = self._feature_means(x)
            return torch.cat([m[t].flatten() for t in self.tm.names])

        v_pre, v_post = vec(x_pre), vec(x_post)
        steps = np.unique(np.linspace(0, L - s0, n_probe).round().astype(int))
        sims = []
        for k in steps:
            xm = x_pre.clone()
            if k > 0:
                xm[:, s0:s0 + k] = x_post[:, s0:s0 + k]
            v = vec(xm)
            sim = torch.nn.functional.cosine_similarity(
                (v - v_pre).unsqueeze(0), (v_post - v_pre).unsqueeze(0)).item()
            sims.append(sim)

        sims = np.asarray(sims)
        reach = np.where(sims >= 0.9)[0]
        latency = float(steps[reach[0]]) if len(reach) else float("nan")
        return {"steps": steps.tolist(), "similarity": sims.tolist(),
                "latency": latency}


def split_by_regime(ds, max_n: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """``regime`` 생성기 데이터셋을 레짐 A/B 배치로 나눈다.

    생성 파라미터 ``first_is_a`` 로 구분한다 — 즉 마지막(=예측을 지배하는) 레짐 기준.
    """
    a_idx = [i for i, p in enumerate(ds.params) if p.get("first_is_a", True)]
    b_idx = [i for i, p in enumerate(ds.params) if not p.get("first_is_a", True)]
    if not a_idx or not b_idx:
        raise ValueError("두 레짐 모두를 포함한 데이터가 필요합니다.")
    return ds.x[a_idx[:max_n]], ds.x[b_idx[:max_n]]
