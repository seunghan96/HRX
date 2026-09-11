"""TRACE — Temporal Routing And Causal Explanation (IDEA-1).

설명 단위를 **경로**로 정의한다::

    A[t, f, h] = alpha(t, f) * beta(f, h)

    alpha(t, f) : 입력 구간 t 를 (분포 보존) 교란했을 때 내부 feature f 가 변하는 정도
                  → activation patching 의 시계열판
    beta(f, h)  : feature f 를 개입(ablate)했을 때 예측 horizon h 가 변하는 정도
                  → feature ablation 의 horizon 분해판

기존 연구와의 차이 (RELATED_WORK.md §7.1 G1, IDEA-1 §3)
    * Dynamask / ContraLSP / TimeX++  : 입력→출력만 (내부 없음)
    * Dissecting Chronos / TimeSAE    : 내부→출력만 (입력→내부 없음), horizon 분해 없음
    * TRACE                            : 둘을 잇고 horizon 축까지 분해

주변화하면 기존 설명이 특수 케이스로 복원된다 (IDEA-1 §4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tsxai.taps import Forecaster, TapManager


# ---------------------------------------------------------------------------
# 분포 보존 교란 연산자
# ---------------------------------------------------------------------------
# 단순 zero/mean 대체는 out-of-distribution을 유발한다 (TimeX++ ICML'24가 지적한
# distributional shift 문제). 시계열 구조를 보존하는 대체 연산자를 제공한다.
# ---------------------------------------------------------------------------

def corrupt_segment(
    x: torch.Tensor,
    t0: int,
    t1: int,
    mode: str = "resample",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """``x`` 의 시간 구간 ``[t0, t1)`` 만 교체한 새 텐서를 만든다.

    Args:
        x: ``(B, L, C)``.
        mode:
            ``zero``      0으로 (참고용 — OOD)
            ``mean``      계열 평균으로 (참고용 — 구조 파괴)
            ``resample``  같은 계열의 다른 구간에서 복사 (주변 분포 보존)
            ``shuffle``   구간 내부 시간 순서만 섞음 (주변 분포 완전 보존,
                          시간 구조만 파괴 — 시계열에서 가장 깨끗한 개입)
            ``noise``     계열 std 크기의 가우시안 노이즈로 교체
            ``interp``    구간 양 끝을 선형 보간 (국소 형태만 제거)
    """
    B, L, C = x.shape
    out = x.clone()
    seg_len = t1 - t0
    if seg_len <= 0:
        return out

    # generator는 CPU에 두고 인덱스/노이즈만 만든 뒤 옮긴다
    # (torch는 device와 generator의 device가 일치할 것을 요구한다)
    if mode == "zero":
        out[:, t0:t1] = 0.0
    elif mode == "mean":
        out[:, t0:t1] = x.mean(dim=1, keepdim=True)
    elif mode == "noise":
        std = x.std(dim=1, keepdim=True)
        mean = x.mean(dim=1, keepdim=True)
        eps = torch.randn(B, seg_len, C, generator=generator, dtype=x.dtype)
        out[:, t0:t1] = mean + eps.to(x.device) * std
    elif mode == "shuffle":
        perm = torch.randperm(seg_len, generator=generator).to(x.device)
        out[:, t0:t1] = x[:, t0:t1][:, perm]
    elif mode == "resample":
        # 계열 내 다른 위치에서 같은 길이 구간을 복사 (배치 공통 오프셋)
        if L - seg_len <= 0:
            out[:, t0:t1] = x.mean(dim=1, keepdim=True)
        else:
            for _ in range(8):  # 원 구간과 겹치지 않는 위치를 몇 번 시도
                s = int(torch.randint(0, L - seg_len + 1, (1,),
                                      generator=generator).item())
                if s + seg_len <= t0 or s >= t1:
                    break
            out[:, t0:t1] = x[:, s:s + seg_len]
    elif mode == "interp":
        left = x[:, max(t0 - 1, 0)].unsqueeze(1)
        right = x[:, min(t1, L - 1)].unsqueeze(1)
        w = torch.linspace(0, 1, seg_len, device=x.device, dtype=x.dtype).view(1, -1, 1)
        out[:, t0:t1] = left * (1 - w) + right * w
    else:
        raise ValueError(f"알 수 없는 corrupt mode: {mode}")
    return out


# ---------------------------------------------------------------------------

@dataclass
class TraceResult:
    """TRACE 산출물."""
    A: np.ndarray                 # (n_seg, n_feat, H) 경로 귀속 텐서
    alpha: np.ndarray             # (n_seg, n_feat)
    beta: np.ndarray              # (n_feat, H)
    seg_bounds: List[Tuple[int, int]]
    feat_index: List[Tuple[str, int]]   # (tap 이름, 뉴런 인덱스)
    tap_names: List[str]
    total_effect: Optional[np.ndarray] = None   # (n_seg, H) path_patch 전용

    def mediated_fraction(self) -> float:
        """개별 매개효과의 합 / 총효과. (path_patch 결과에서만 의미가 있다.)

        해석:
            ≈ 1  선택한 feature 집합이 경로를 거의 정확히, 중복 없이 담는다.
            < 1  추적하지 못한 경로가 남아 있다 (tap 부족).
            > 1  **중복(redundancy)** — 여러 feature가 같은 정보를 나눠 갖고 있어
                 어느 하나만 복원해도 효과가 상당히 되돌아온다. 버그가 아니라
                 아키텍처의 성질이며, 값 자체가 **중복도 지표**로 쓸 만하다.
        """
        if self.total_effect is None:
            return float("nan")
        med = np.abs(self.A).sum(axis=1)
        denom = np.abs(self.total_effect).sum()
        return float(med.sum() / max(denom, 1e-12))

    # -- 주변화 (IDEA-1 §4) ------------------------------------------------

    def input_importance(self) -> np.ndarray:
        """sum_{f,h} A  ->  (n_seg,)  기존 input-side saliency에 대응."""
        return np.abs(self.A).sum(axis=(1, 2))

    def feature_importance(self) -> np.ndarray:
        """sum_{t,h} A  ->  (n_feat,)  기존 feature importance에 대응."""
        return np.abs(self.A).sum(axis=(0, 2))

    def horizon_resolved(self) -> np.ndarray:
        """sum_f A  ->  (n_seg, H)  = HRX 의 경로 경유 버전 (신규)."""
        return np.abs(self.A).sum(axis=1)

    def receptive_field(self) -> np.ndarray:
        """sum_h A  ->  (n_seg, n_feat)  입력→내부 수용영역 (신규)."""
        return np.abs(self.A).sum(axis=2)

    def summary(self) -> str:
        return (f"TraceResult(A={self.A.shape}, segments={len(self.seg_bounds)}, "
                f"features={len(self.feat_index)}, taps={self.tap_names})")


class TRACE:
    """입력 구간 → 내부 feature → 예측 horizon 의 3-way 인과 귀속.

    Args:
        fc: forecaster.
        taps: 사용할 tap 이름 (None이면 전부).
        n_segments: lookback을 몇 구간으로 나눌지. 계산량 O(n_segments) forward.
        corrupt_mode: :func:`corrupt_segment` 의 mode.
        top_k_features: beta 기준 상위 k개 feature만 alpha를 계산 (2단계 스크리닝).
        ablate_value: feature 개입 값. ``"mean"`` 이면 배치 평균 activation으로
            대체(mean-ablation), ``0.0`` 이면 zero-ablation.
    """

    def __init__(
        self,
        fc: Forecaster,
        taps: Optional[Sequence[str]] = None,
        n_segments: int = 12,
        corrupt_mode: str = "shuffle",
        top_k_features: int = 32,
        ablate_value: str = "mean",
        seed: int = 0,
    ):
        self.fc = fc
        self.tm: TapManager = fc.taps(taps)
        self.n_segments = n_segments
        self.corrupt_mode = corrupt_mode
        self.top_k = top_k_features
        self.ablate_value = ablate_value
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    # -- 유틸 ---------------------------------------------------------------

    def _segments(self, L: int) -> List[Tuple[int, int]]:
        edges = np.linspace(0, L, self.n_segments + 1).round().astype(int)
        return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]

    @staticmethod
    def _reduce_to_features(a: torch.Tensor, feat_dim: int) -> torch.Tensor:
        """activation 텐서를 feature 축만 남기고 평균낸다 -> (n_feat,)."""
        d = feat_dim % a.dim()
        dims = [i for i in range(a.dim()) if i != d]
        return a.abs().mean(dim=dims) if dims else a.abs()

    # -- beta: feature -> horizon -------------------------------------------

    @torch.no_grad()
    def group_ablation(self, x: torch.Tensor, beta: np.ndarray,
                       index: Sequence[Tuple[str, int]],
                       ks=(1, 2, 4, 8, 16, 32, 64)) -> Dict[str, float]:
        """★ Superposition 논쟁의 핵심 측정.

        단일 feature 개입 효과가 작다는 것만으로는
        "내부 표현이 예측을 결정하지 않는다"고 말할 수 없다 —
        기능이 여러 feature에 **분산**되어 있을 수도 있기 때문이다.
        상위 k개를 **동시에** ablate 해가며 효과가 어떻게 누적되는지 본다.

        Returns:
            ``rel_k`` — 상위 k개 동시 ablation의 ΔMSE / Var(ŷ)
        """
        self.fc.eval()
        x = x.to(self.fc.device)
        y0 = self.fc(x)
        pv = float(y0.var().item())

        acts, _ = self.tm.read(x)
        means = {}
        for tap in self.tm.names:
            a = acts[tap]
            d = self.tm.feat_dim(tap) % a.dim()
            other = [i for i in range(a.dim()) if i != d]
            means[tap] = a.mean(dim=other) if other else a

        order = np.argsort(-np.abs(beta).sum(axis=1))
        out: Dict[str, float] = {}
        for k in ks:
            if k > len(order):
                break
            sel = [index[i] for i in order[:k]]
            by_tap: Dict[str, List[int]] = {}
            for tap, f in sel:
                by_tap.setdefault(tap, []).append(f)
            edits = {}
            for tap, feats in by_tap.items():
                idx = torch.tensor(feats, dtype=torch.long)
                vals = means[tap][idx]
                d = self.tm.feat_dim(tap)

                def mk(i_, v_, d_):
                    def fn(t):
                        t = t.clone()
                        dd = d_ % t.dim()
                        sl = [slice(None)] * t.dim()
                        sl[dd] = i_.to(t.device)
                        shape = [1] * t.dim(); shape[dd] = -1
                        t[tuple(sl)] = v_.to(t.device, t.dtype).reshape(shape) \
                            .expand_as(t[tuple(sl)])
                        return t
                    return fn
                edits[tap] = mk(idx, vals, d)
            y1 = self.tm.run_patched(x, edits)
            out[str(k)] = float((y1 - y0).pow(2).mean().item() / max(pv, 1e-12))
        out["all_features_n"] = float(len(index))
        out["pred_var"] = pv
        return out

    @torch.no_grad()
    def compute_beta(self, x: torch.Tensor) -> Tuple[np.ndarray, List[Tuple[str, int]]]:
        """각 feature를 ablate했을 때 horizon별 예측 변화량.

        Returns:
            ``beta (n_feat, H)``, ``feat_index [(tap, neuron), ...]``
        """
        self.fc.eval()
        x = x.to(self.fc.device)
        y0 = self.fc(x)                                    # (B, H, C)
        H = y0.shape[1]

        acts, _ = self.tm.read(x)
        betas, index = [], []

        for tap in self.tm.names:
            a = acts[tap]
            d = self.tm.feat_dim(tap) % a.dim()
            n_feat = a.shape[d]
            # mean-ablation 값: 해당 뉴런의 (배치·시간) 평균 activation
            other = [i for i in range(a.dim()) if i != d]
            mean_act = a.mean(dim=other) if other else a    # (n_feat,)

            for f in range(n_feat):
                val = mean_act[f].item() if self.ablate_value == "mean" else 0.0
                y1 = self.tm.ablate(x, tap, feats=f, value=val)
                # horizon별 평균 절대 변화 (채널·배치 평균)
                d_h = (y1 - y0).abs().mean(dim=(0, 2))      # (H,)
                betas.append(d_h.cpu().numpy())
                index.append((tap, f))

        beta = np.stack(betas, axis=0) if betas else np.zeros((0, H))
        return beta, index

    # -- alpha: input -> feature --------------------------------------------

    @torch.no_grad()
    def compute_alpha(
        self,
        x: torch.Tensor,
        feat_index: Sequence[Tuple[str, int]],
    ) -> np.ndarray:
        """입력 구간을 교란했을 때 각 feature의 activation 변화량.

        Returns:
            ``alpha (n_seg, n_feat)``
        """
        self.fc.eval()
        x = x.to(self.fc.device)
        L = x.shape[1]
        segs = self._segments(L)

        base_acts, _ = self.tm.read(x)
        base_vec = {
            tap: self._reduce_to_features(base_acts[tap], self.tm.feat_dim(tap))
            for tap in self.tm.names
        }

        alpha = np.zeros((len(segs), len(feat_index)), dtype=np.float32)
        for si, (t0, t1) in enumerate(segs):
            xc = corrupt_segment(x, t0, t1, self.corrupt_mode, self.gen)
            acts_c, _ = self.tm.read(xc)
            diff = {
                tap: (self._reduce_to_features(acts_c[tap], self.tm.feat_dim(tap))
                      - base_vec[tap]).abs()
                for tap in self.tm.names
            }
            for fi, (tap, f) in enumerate(feat_index):
                alpha[si, fi] = diff[tap][f].item()
        return alpha

    # -- ★ path patching: 곱셈 인수분해를 쓰지 않는 직접 측정 ---------------

    @torch.no_grad()
    def path_patch(
        self,
        x: torch.Tensor,
        feat_index: Optional[Sequence[Tuple[str, int]]] = None,
        top_k: Optional[int] = None,
    ) -> "TraceResult":
        """입력 구간 t 의 효과 중 **feature f 를 경유하는 부분**을 직접 잰다.

        이전 구현의 ``A = alpha ⊗ beta`` 곱셈 인수분해는 실패했다
        (정답 AUPRC 0.27, horizon 분해 이득 음수). 원인은 두 가지다.
        (i) alpha 가 activation 의 시간축을 평균으로 뭉개 정렬 정보를 버렸고,
        (ii) 곱 구조가 feature 당 rank-1 이라 (t,h) 결합 구조를 표현할 수 없다.

        여기서는 인수분해 없이 **매개효과(mediation)** 를 직접 측정한다::

            y_clean   = f(x)
            y_corrupt = f(corrupt(x, t))
            y_restore = f(corrupt(x, t))  단, feature f 만 clean 실행 값으로 복원

            A[t, f, h] = | y_corrupt[h] - y_restore[h] |

        구간 t 를 망가뜨렸을 때 생긴 변화 중, f 를 원상복구하면 되돌아오는 만큼이
        곧 **t 가 f 를 경유해 h 에 미친 영향**이다. 이는 언어모델 해석성의
        path patching 을 시계열의 (구간 × 뉴런 × horizon) 격자로 옮긴 것이다.

        비용: ``n_seg × (1 + k)`` forward.
        """
        self.fc.eval()
        x = x.to(self.fc.device)
        L = x.shape[1]
        segs = self._segments(L)

        clean_acts, y_clean = self.tm.read(x)
        H = y_clean.shape[1]

        # 대상 feature 선정 — beta 로 상위 k개 스크리닝
        if feat_index is None:
            beta, all_index = self.compute_beta(x)
            k = top_k or self.top_k
            if len(all_index) > k:
                keep = np.argsort(-np.abs(beta).sum(axis=1))[:k]
                keep.sort()
                feat_index = [all_index[i] for i in keep]
                beta = beta[keep]
            else:
                feat_index = all_index
        else:
            beta = np.zeros((len(feat_index), H), dtype=np.float32)

        A = np.zeros((len(segs), len(feat_index), H), dtype=np.float32)
        total = np.zeros((len(segs), H), dtype=np.float32)

        for si, (t0, t1) in enumerate(segs):
            xc = corrupt_segment(x, t0, t1, self.corrupt_mode, self.gen)
            y_corrupt = self.fc(xc)
            total[si] = (y_corrupt - y_clean).abs().mean(dim=(0, 2)).cpu().numpy()
            for fi, (tap, f) in enumerate(feat_index):
                y_res = self.tm.restore(xc, tap, f, clean_acts[tap])
                A[si, fi] = (y_corrupt - y_res).abs().mean(dim=(0, 2)).cpu().numpy()

        res = TraceResult(
            A=A, alpha=A.sum(axis=2), beta=beta,
            seg_bounds=segs, feat_index=list(feat_index),
            tap_names=list(self.tm.names),
        )
        res.total_effect = total          # (n_seg, H) 매개 안 거친 총효과
        return res

    # -- 전체 --------------------------------------------------------------

    def explain(self, x: torch.Tensor, verbose: bool = False) -> TraceResult:
        """3-way 귀속 텐서를 계산한다.

        2단계 스크리닝: beta로 상위 ``top_k_features``를 고른 뒤
        그 feature에 대해서만 alpha를 계산한다 (IDEA-1 §5 계산량 대책).
        """
        beta_all, index_all = self.compute_beta(x)
        if verbose:
            print(f"  beta 계산 완료: {beta_all.shape}")

        if len(index_all) > self.top_k:
            score = np.abs(beta_all).sum(axis=1)
            keep = np.argsort(-score)[: self.top_k]
            keep.sort()
            beta = beta_all[keep]
            index = [index_all[i] for i in keep]
        else:
            beta = beta_all
            index = index_all

        alpha = self.compute_alpha(x, index)
        if verbose:
            print(f"  alpha 계산 완료: {alpha.shape}")

        # A[t, f, h] = alpha[t, f] * beta[f, h]
        A = alpha[:, :, None] * beta[None, :, :]
        return TraceResult(
            A=A, alpha=alpha, beta=beta,
            seg_bounds=self._segments(x.shape[1]),
            feat_index=index,
            tap_names=list(self.tm.names),
        )
