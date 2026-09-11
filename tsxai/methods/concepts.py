"""TS-Dict — 개념 기반 feature 사전 (IDEA-3).

핵심 통찰
    언어 해석성은 사람이 feature 활성 예시를 **읽을 수** 있어 성공했다.
    시계열은 읽을 수 없다. 그러나 시계열은 **생성할 수** 있다.
    → 생성 과정에서 개념 라벨을 정확히 알고 있으므로,
      feature 라벨링을 **지도학습 문제**로 바꿀 수 있다.

Dissecting Chronos(2026.03)는 휴리스틱 상관으로 라벨링해 **82.8%가 미라벨**로 남았고
"supervised taxonomy probes"를 future work로 명시했다. 여기서 그것을 구현한다.

정의 (IDEA-3 §4)
    feature f 가 개념 c 를 인코딩한다 ⟺
      (1) **디코딩 가능** — 선형 probe로 a_f 에서 c 를 예측할 수 있다
          (선형으로 제한하는 것이 중요하다. 비선형 probe는 probe 자신이
           개념을 만들어낼 수 있다 — NLP probing 문헌의 오래된 비판)
      (2) **인과적**     — a_f 에 개입하면 예측이 실제로 바뀐다
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tsxai.synth import SynthDataset
from tsxai.synth.generator import CONCEPT_NAMES
from tsxai.taps import Forecaster, TapManager


# ---------------------------------------------------------------------------
# 연속 개념 — 생성 과정에서 직접 유도 가능한 스칼라들
# ---------------------------------------------------------------------------

def scalar_concepts(x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """입력 계열에서 해석 가능한 스칼라 개념을 계산한다. ``x``: (B, L, C).

    모두 생성 과정과 무관하게 계열 자체로부터 결정론적으로 계산되므로,
    합성/실데이터 어디서나 동일하게 쓸 수 있다.
    """
    B, L, C = x.shape
    z = x[..., 0] if C == 1 else x.mean(dim=-1)           # (B, L)
    t = torch.arange(L, device=x.device, dtype=z.dtype)
    tc = t - t.mean()

    # 선형 추세 기울기 (OLS)
    slope = (tc * (z - z.mean(dim=1, keepdim=True))).sum(1) / (tc * tc).sum()

    # 지배 주파수 (rfft 최대 성분, DC 제외)
    spec = torch.fft.rfft(z - z.mean(dim=1, keepdim=True), dim=1).abs()
    if spec.shape[1] > 1:
        k = spec[:, 1:].argmax(dim=1) + 1
        dom_freq = k.to(z.dtype) / L
        spec_energy = spec[:, 1:].max(dim=1).values / spec[:, 1:].sum(dim=1).clamp_min(1e-9)
    else:
        dom_freq = torch.zeros(B, device=x.device, dtype=z.dtype)
        spec_energy = torch.zeros_like(dom_freq)

    # lag-1 자기상관
    a, b = z[:, :-1], z[:, 1:]
    am, bm = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    ac1 = (am * bm).sum(1) / (am.norm(dim=1) * bm.norm(dim=1)).clamp_min(1e-9)

    # 최근/전체 통계 및 그 차이 (level shift 탐지)
    k_rec = max(1, L // 8)
    recent_mean = z[:, -k_rec:].mean(dim=1)
    recent_std = z[:, -k_rec:].std(dim=1)

    return {
        "level": z.mean(dim=1),
        "scale": z.std(dim=1),
        "slope": slope,
        "dom_freq": dom_freq,
        "spec_concentration": spec_energy,
        "autocorr1": ac1,
        "recent_level": recent_mean,
        "recent_scale": recent_std,
        "level_shift": recent_mean - z.mean(dim=1),
        "scale_shift": recent_std - z.std(dim=1),
        "max_abs": z.abs().max(dim=1).values,
    }


CONCEPT_KEYS = list(scalar_concepts(torch.zeros(1, 16, 1)).keys())


# ---------------------------------------------------------------------------

@dataclass
class ConceptReport:
    """feature × 개념 probe 결과.

    ⚠️ 임계값 설계 주의
        인과 임계를 **분위수**로 잡으면 coverage가 구조적으로 그 분위수에 묶인다
        (예: 중앙값 임계 → coverage ≤ 0.5). 그러면 "Chronos 17.2% 대비 우수"라는
        비교가 무의미해진다. 따라서 여기서는 **출력 분산 대비 상대 효과**라는
        절대 척도를 쓴다:  rel_effect_f = ΔMSE_f / Var(ŷ).
    """
    r2: np.ndarray                     # (n_feat, n_concept) 선형 probe R²
    causal: np.ndarray                 # (n_feat,) ablation ΔMSE
    rel_causal: np.ndarray             # (n_feat,) ΔMSE / Var(ŷ)  ← 절대 척도
    feat_index: List[Tuple[str, int]]
    concept_names: List[str]
    r2_threshold: float
    causal_threshold: float            # rel_causal 기준 절대 임계
    pred_var: float

    # -- 요약 지표 ---------------------------------------------------------

    @property
    def labeled_mask(self) -> np.ndarray:
        """디코딩 가능 **그리고** 인과적인 feature."""
        decodable = (self.r2 >= self.r2_threshold).any(axis=1)
        return decodable & (self.rel_causal >= self.causal_threshold)

    @property
    def coverage(self) -> float:
        """Concept Coverage — 인과 검증까지 통과한 라벨링 비율.

        Dissecting Chronos의 휴리스틱 라벨링률(17.2%)과 직접 비교 가능한 수치.
        임계가 절대 척도이므로 0~1 전 범위를 취할 수 있다.
        """
        return float(self.labeled_mask.mean())

    def coverage_curve(self, thresholds=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1)) -> Dict[str, float]:
        """임계값을 쓸어가며 본 coverage — 결론이 임계 선택에 의존하지 않음을 보인다."""
        dec = (self.r2 >= self.r2_threshold).any(axis=1)
        return {f"{t:g}": float((dec & (self.rel_causal >= t)).mean())
                for t in thresholds}

    @property
    def causal_rate(self) -> float:
        """인과 판정만 통과한 비율 (디코딩 조건 제외)."""
        return float((self.rel_causal >= self.causal_threshold).mean())

    @property
    def decodable_rate(self) -> float:
        return float((self.r2 >= self.r2_threshold).any(axis=1).mean())

    def best_concept(self) -> np.ndarray:
        """feature별 최고 R² 개념 인덱스."""
        return self.r2.argmax(axis=1)

    def concept_vector(self) -> np.ndarray:
        """아키텍처 간 정렬(universality)에 쓸 feature 표현 = R² 프로파일."""
        return self.r2

    def summary(self) -> str:
        idx = self.best_concept()
        top = {}
        for f in np.where(self.labeled_mask)[0]:
            c = self.concept_names[idx[f]]
            top[c] = top.get(c, 0) + 1
        return (f"coverage={self.coverage:.3f} decodable={self.decodable_rate:.3f} "
                f"n_feat={len(self.feat_index)} dist={dict(sorted(top.items(), key=lambda kv: -kv[1]))}")


class TSDict:
    """feature ↔ 시계열 개념 사전을 만든다.

    Args:
        fc: forecaster.
        taps: 사용할 tap.
        r2_threshold: 디코딩 가능 판정 R².
        causal_quantile: 인과 판정 임계 (ΔMSE 분위수).
    """

    def __init__(
        self,
        fc: Forecaster,
        taps: Optional[Sequence[str]] = None,
        r2_threshold: float = 0.3,
        causal_threshold: float = 1e-3,
    ):
        self.fc = fc
        self.tm: TapManager = fc.taps(taps)
        self.r2_threshold = r2_threshold
        # ΔMSE / Var(ŷ) 기준 **절대** 임계.
        # 분위수 임계는 coverage에 인위적 상한을 씌우므로 쓰지 않는다.
        self.causal_threshold = causal_threshold

    # -- 활성 수집 ----------------------------------------------------------

    @torch.no_grad()
    def collect(self, x: torch.Tensor) -> Tuple[np.ndarray, List[Tuple[str, int]]]:
        """샘플별 feature 활성 행렬 ``(B, n_feat)`` 을 만든다.

        feature 축 외의 축(시간/토큰)은 평균으로 축약한다.
        """
        self.fc.eval()
        acts, _ = self.tm.read(x.to(self.fc.device))
        cols, index = [], []
        for tap in self.tm.names:
            a = acts[tap]
            d = self.tm.feat_dim(tap) % a.dim()
            # (B, ...) 에서 배치 축(0)과 feature 축(d)만 남기고 평균
            keep = {0, d}
            dims = [i for i in range(a.dim()) if i not in keep]
            v = a.mean(dim=dims) if dims else a               # (B, n_feat) 또는 (n_feat, ...)
            if d == 0:
                raise ValueError(f"tap {tap}의 feature 축이 배치 축과 겹칩니다.")
            if v.dim() != 2:
                v = v.reshape(v.shape[0], -1)
            # 배치가 B*C로 늘어난 모델(channel-independent)은 원 배치로 되돌린다
            if v.shape[0] != x.shape[0]:
                r = v.shape[0] // x.shape[0]
                v = v.view(x.shape[0], r, -1).mean(dim=1)
            cols.append(v.float().cpu().numpy())
            index += [(tap, i) for i in range(v.shape[1])]
        return np.concatenate(cols, axis=1), index

    # -- 선형 probe ---------------------------------------------------------

    @staticmethod
    def _linear_probe_r2(A: np.ndarray, y: np.ndarray) -> np.ndarray:
        """각 feature 열을 단변량 선형 회귀로 y에 적합했을 때의 R².

        단변량이므로 R² = corr(a_f, y)². 닫힌 형식이라 매우 빠르다.
        """
        A = A - A.mean(axis=0, keepdims=True)
        y = y - y.mean()
        sa = A.std(axis=0)
        sy = y.std()
        if sy < 1e-12:
            return np.zeros(A.shape[1])
        cov = (A * y[:, None]).mean(axis=0)
        denom = np.maximum(sa * sy, 1e-12)
        r = cov / denom
        r2 = r ** 2
        r2[sa < 1e-12] = 0.0
        return np.clip(r2, 0.0, 1.0)

    # -- 인과 검증 ----------------------------------------------------------

    @torch.no_grad()
    def causal_effect(self, x: torch.Tensor,
                      feat_index: Sequence[Tuple[str, int]]) -> Tuple[np.ndarray, float]:
        """각 feature를 mean-ablate했을 때의 예측 MSE 변화와 예측 분산."""
        self.fc.eval()
        x = x.to(self.fc.device)
        y0 = self.fc(x)
        pred_var = float(y0.var().item())
        acts, _ = self.tm.read(x)
        means = {}
        for tap in self.tm.names:
            a = acts[tap]
            d = self.tm.feat_dim(tap) % a.dim()
            other = [i for i in range(a.dim()) if i != d]
            means[tap] = a.mean(dim=other) if other else a

        out = np.zeros(len(feat_index), dtype=np.float32)
        for i, (tap, f) in enumerate(feat_index):
            y1 = self.tm.ablate(x, tap, feats=f, value=means[tap][f].item())
            out[i] = (y1 - y0).pow(2).mean().item()
        return out, pred_var

    # -- 전체 ---------------------------------------------------------------

    def build(self, x: torch.Tensor,
              extra_concepts: Optional[Dict[str, torch.Tensor]] = None) -> ConceptReport:
        """개념 사전을 만든다."""
        A, index = self.collect(x)
        con = scalar_concepts(x.to(self.fc.device))
        if extra_concepts:
            con.update(extra_concepts)
        names = list(con.keys())

        r2 = np.stack(
            [self._linear_probe_r2(A, con[k].detach().float().cpu().numpy())
             for k in names],
            axis=1,
        )                                                    # (n_feat, n_concept)
        causal, pred_var = self.causal_effect(x, index)
        rel = causal / max(pred_var, 1e-12)
        return ConceptReport(
            r2=r2, causal=causal, rel_causal=rel, feat_index=index,
            concept_names=names,
            r2_threshold=self.r2_threshold,
            causal_threshold=self.causal_threshold,
            pred_var=pred_var,
        )


# ---------------------------------------------------------------------------
# Universality — 아키텍처 간 개념 정렬 (IDEA-3 §5, 킬러 figure)
# ---------------------------------------------------------------------------

def universality(rep_a: ConceptReport, rep_b: ConceptReport) -> Dict[str, float]:
    """두 모델의 feature 집합이 같은 개념 공간을 차지하는지 측정한다.

    각 feature를 **개념 R² 프로파일**로 표현하면 아키텍처가 달라도
    같은 좌표계에 놓인다 (feature 개수가 달라도 무방).

    Returns:
        ``concept_profile_corr``  개념별 최대 R² 프로파일의 상관
        ``matched_mean_sim``      헝가리안 최적 매칭 후 평균 코사인 유사도
        ``jaccard_top_concepts``  라벨링된 feature의 주개념 집합 Jaccard
    """
    if rep_a.concept_names != rep_b.concept_names:
        raise ValueError("두 리포트의 개념 목록이 다릅니다.")

    # 1) 개념별 "이 모델이 그 개념을 얼마나 강하게 표현하는가" 프로파일
    pa = rep_a.r2.max(axis=0)
    pb = rep_b.r2.max(axis=0)
    if pa.std() < 1e-12 or pb.std() < 1e-12:
        prof_corr = float("nan")
    else:
        prof_corr = float(np.corrcoef(pa, pb)[0, 1])

    # 2) feature 매칭 (라벨링된 것만)
    A = rep_a.r2[rep_a.labeled_mask]
    B = rep_b.r2[rep_b.labeled_mask]
    if len(A) == 0 or len(B) == 0:
        matched = float("nan")
    else:
        An = A / np.linalg.norm(A, axis=1, keepdims=True).clip(1e-12)
        Bn = B / np.linalg.norm(B, axis=1, keepdims=True).clip(1e-12)
        S = An @ Bn.T
        try:
            from scipy.optimize import linear_sum_assignment
            ri, ci = linear_sum_assignment(-S)
            matched = float(S[ri, ci].mean())
        except Exception:
            # scipy 없으면 greedy 근사
            matched = float(S.max(axis=1).mean())

    # 3) 주개념 집합 Jaccard
    ca = {rep_a.concept_names[i] for i in rep_a.best_concept()[rep_a.labeled_mask]}
    cb = {rep_b.concept_names[i] for i in rep_b.best_concept()[rep_b.labeled_mask]}
    jac = len(ca & cb) / max(len(ca | cb), 1)

    return {
        "concept_profile_corr": prof_corr,
        "matched_mean_sim": matched,
        "jaccard_top_concepts": float(jac),
        "n_labeled_a": int(rep_a.labeled_mask.sum()),
        "n_labeled_b": int(rep_b.labeled_mask.sum()),
    }
