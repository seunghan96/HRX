"""설명 평가 지표.

두 부류
    1. **정답 대조** (합성 데이터) — causal mask와의 일치도.
       기존 XAI 문헌에서 드문, 진짜 ground truth가 있는 평가.
    2. **Faithfulness** (실데이터에서도 가능) — deletion curve 등.
       ⚠️ MoRF AUPC 단독 사용 금지 (arXiv 2203.07861가 오도 사례 보고).
       LeRF와 함께 보고하고, 교란은 분포 보존 방식을 쓴다.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from tsxai.methods.trace import corrupt_segment


# ---------------------------------------------------------------------------
# 1. 정답 대조
# ---------------------------------------------------------------------------

def _auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """이진 라벨에 대한 average precision (sklearn 없이)."""
    s = scores.ravel().astype(np.float64)
    y = labels.ravel().astype(bool)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        return float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, y.size + 1)
    return float((precision * y_sorted).sum() / n_pos)


def horizon_resolved_auprc(E: np.ndarray, causal: np.ndarray) -> Dict[str, float]:
    """horizon-resolved 설명 ``E[H, L]`` 과 정답 ``causal[L, H]`` 의 일치도.

    Args:
        E: ``(H, L)`` 중요도 (부호 무관, 절대값 사용).
        causal: ``(L, H)`` bool 정답.

    Returns:
        ``auprc_joint``  전체 (t, h) 격자에 대한 AP — **horizon-resolved 설명만 얻을 수 있는 값**
        ``auprc_marginal`` horizon을 합친 뒤의 AP — 기존 방법과 공정 비교용
        ``auprc_per_h``  horizon별 AP 평균
    """
    E = np.abs(np.asarray(E, dtype=np.float64))          # (H, L)
    C = np.asarray(causal, dtype=bool).T                  # (H, L)
    if E.shape != C.shape:
        raise ValueError(f"shape 불일치: E={E.shape}, causal^T={C.shape}")

    joint = _auprc(E, C)
    marg = _auprc(E.sum(axis=0), C.any(axis=0))
    per_h = [_auprc(E[h], C[h]) for h in range(E.shape[0])]
    per_h = [v for v in per_h if not np.isnan(v)]
    return {
        "auprc_joint": joint,
        "auprc_marginal": marg,
        "auprc_per_horizon": float(np.mean(per_h)) if per_h else float("nan"),
    }


def horizon_agnostic_control(E: np.ndarray, causal: np.ndarray) -> Dict[str, float]:
    """★ 공정한 대조군 — horizon 축이 없는 설명을 (t,h) 격자에 그대로 방송했을 때.

    ``auprc_joint`` 를 ``auprc_marginal`` 과 직접 비교하는 것은 **불공정하다**:
    두 문제는 양성 밀도와 후보 수가 다르다. 올바른 대조는
    "같은 (t,h) 격자를, horizon을 구분하지 않는 설명으로 풀면 얼마나 되는가"이다.

    여기서는 horizon 평균 설명을 모든 h에 복제해 같은 격자에서 채점한다.
    ``gain = auprc_horizon_resolved - auprc_horizon_agnostic`` 이 양수여야
    horizon 분해가 실제로 정보를 더한 것이다.

    Args:
        E: ``(H, L)`` horizon-resolved 설명.
        causal: ``(L, H)`` bool 정답.
    """
    E = np.abs(np.asarray(E, dtype=np.float64))
    C = np.asarray(causal, dtype=bool).T                  # (H, L)
    if E.shape != C.shape:
        raise ValueError(f"shape 불일치: E={E.shape}, causal^T={C.shape}")

    resolved = _auprc(E, C)
    flat = np.broadcast_to(E.mean(axis=0), E.shape)       # horizon 정보 제거
    agnostic = _auprc(flat, C)
    # 무작위 기준선 = 양성 비율
    chance = float(C.mean())
    return {
        "auprc_horizon_resolved": resolved,
        "auprc_horizon_agnostic": agnostic,
        "auprc_chance": chance,
        "gain_over_agnostic": resolved - agnostic,
        "lift_over_chance": resolved / max(chance, 1e-12),
    }


def path_precision_recall(
    importance: np.ndarray,
    causal: np.ndarray,
    top_frac: float = None,
) -> Dict[str, float]:
    """상위-k 임계로 자른 precision/recall/F1.

    ``top_frac``이 None이면 정답의 양성 비율과 같은 개수를 선택한다
    (precision=recall이 되어 비교가 공정해짐).
    """
    s = np.abs(np.asarray(importance, dtype=np.float64)).ravel()
    y = np.asarray(causal, dtype=bool).ravel()
    n_pos = int(y.sum())
    if n_pos == 0:
        return {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
    k = n_pos if top_frac is None else max(1, int(round(top_frac * s.size)))
    idx = np.argsort(-s)[:k]
    sel = np.zeros_like(y)
    sel[idx] = True
    tp = int((sel & y).sum())
    precision = tp / max(k, 1)
    recall = tp / n_pos
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# 2. Faithfulness — deletion curve
# ---------------------------------------------------------------------------

@torch.no_grad()
def deletion_curve(
    fc,
    x: torch.Tensor,
    importance: torch.Tensor,
    n_steps: int = 10,
    order: str = "morf",
    mode: str = "shuffle",
    y_ref: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """중요도 순으로 입력 시점을 지워가며 예측 오차 변화를 본다.

    Args:
        importance: ``(B, L, C)`` 또는 ``(B, L)``.
        order: ``morf`` (중요한 것부터) | ``lerf`` (덜 중요한 것부터).
        y_ref: 기준 예측. None이면 무교란 예측.

    Returns:
        ``fracs`` (n_steps+1,), ``errors`` (n_steps+1,), ``auc`` (사다리꼴 면적)
    """
    fc.eval()
    x = x.to(fc.device)
    imp = importance.to(fc.device)
    if imp.dim() == 3:
        imp = imp.abs().sum(dim=-1)                       # (B, L)
    B, L, C = x.shape
    y0 = fc(x) if y_ref is None else y_ref.to(fc.device)

    desc = (order == "morf")
    rank = torch.argsort(imp, dim=1, descending=desc)     # (B, L)

    fracs = np.linspace(0, 1, n_steps + 1)
    errs = []
    mean_v = x.mean(dim=1, keepdim=True)
    for fr in fracs:
        k = int(round(fr * L))
        if k == 0:
            errs.append(0.0)
            continue
        xm = x.clone()
        sel = rank[:, :k]                                  # (B, k)
        bidx = torch.arange(B, device=x.device).unsqueeze(1).expand_as(sel)
        if mode == "mean":
            xm[bidx, sel] = mean_v.expand(B, L, C)[bidx, sel]
        else:
            # 시점별 무작위 재표본 (분포 보존)
            src = torch.randint(0, L, sel.shape, device=x.device)
            xm[bidx, sel] = x[bidx, src]
        errs.append((fc(xm) - y0).pow(2).mean().item())

    errs = np.array(errs)
    auc = float(np.trapezoid(errs, fracs)) if hasattr(np, "trapezoid") \
        else float(np.trapz(errs, fracs))
    return {"fracs": fracs, "errors": errs, "auc": auc}


@torch.no_grad()
def deletion_gap(fc, x, importance, n_steps: int = 10, mode: str = "shuffle") -> Dict[str, float]:
    """★ MoRF − LeRF gap — deletion 계열의 **올바른** 변별 지표.

    MoRF AUC 단독은 쓰면 안 된다. 두 가지 이유가 있다.
      1. 곡선의 끝점(전부 삭제)이 순서와 무관하게 같아, 방법이 달라도 AUC 가
         비슷하게 수렴한다 (실측: 서로 다른 마스크 4종의 AUC 가 0.0180±0.0001).
      2. arXiv 2203.07861 이 MoRF AUPC 단독 사용이 잘못된 결론을 유도한다고 보고.

    MoRF(중요한 것부터)와 LeRF(덜 중요한 것부터)의 **차이**를 쓰면 공통 종점이
    상쇄되고 "순서가 얼마나 의미 있는가"만 남는다. 클수록 좋은 설명이다.
    """
    m = deletion_curve(fc, x, importance, n_steps=n_steps, order="morf", mode=mode)
    l = deletion_curve(fc, x, importance, n_steps=n_steps, order="lerf", mode=mode)
    return {"morf_auc": m["auc"], "lerf_auc": l["auc"],
            "gap": m["auc"] - l["auc"],
            "gap_rel": (m["auc"] - l["auc"]) / max(abs(m["auc"]), 1e-12)}


@torch.no_grad()
def horizon_resolved_deletion(
    fc,
    x: torch.Tensor,
    E: torch.Tensor,
    n_steps: int = 8,
    mode: str = "shuffle",
    horizons: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """★ horizon별 deletion curve — 본 연구가 새로 정의하는 프로토콜.

    기존 deletion은 예측 전체를 하나로 뭉개므로, "h=1에는 맞고 h=H에는 틀린 설명"을
    구분하지 못한다. 여기서는 **horizon h의 설명으로 지우고 horizon h의 오차만** 본다.

    Args:
        E: ``(B, H, L, C)`` 또는 ``(B, H, L)`` horizon-resolved 설명.
        horizons: 평가할 horizon 인덱스. None이면 균등 8개.

    Returns:
        ``horizons``, ``auc_self`` (자기 horizon 설명 사용),
        ``auc_cross`` (전체 평균 설명 사용), ``gain`` = self − cross.

        MoRF 곡선이므로 **AUC가 클수록 좋은 설명**이다. 따라서 자기 horizon 설명이
        평균 설명보다 잘 지웠다면 ``gain > 0`` 이 되고, 이것이 horizon별로 설명을
        나눈 것이 실제로 유효하다는 증거다.
    """
    fc.eval()
    x = x.to(fc.device)
    E = E.to(fc.device)
    if E.dim() == 4:
        E = E.abs().sum(dim=-1)                            # (B, H, L)
    B, H, L = E.shape
    y0 = fc(x)

    if horizons is None:
        horizons = np.unique(np.linspace(0, H - 1, min(8, H)).round().astype(int)).tolist()

    E_mean = E.mean(dim=1)                                 # (B, L) horizon 평균 설명
    fracs = np.linspace(0, 1, n_steps + 1)

    def _curve(imp_bl, h):
        rank = torch.argsort(imp_bl, dim=1, descending=True)
        errs = []
        for fr in fracs:
            k = int(round(fr * L))
            if k == 0:
                errs.append(0.0)
                continue
            xm = x.clone()
            sel = rank[:, :k]
            bidx = torch.arange(B, device=x.device).unsqueeze(1).expand_as(sel)
            src = torch.randint(0, L, sel.shape, device=x.device)
            xm[bidx, sel] = x[bidx, src]
            errs.append((fc(xm)[:, h] - y0[:, h]).pow(2).mean().item())
        return np.array(errs)

    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    auc_self, auc_cross = [], []
    for h in horizons:
        auc_self.append(float(trapz(_curve(E[:, h], h), fracs)))
        auc_cross.append(float(trapz(_curve(E_mean, h), fracs)))

    auc_self = np.array(auc_self)
    auc_cross = np.array(auc_cross)
    return {
        "horizons": list(horizons),
        "auc_self": auc_self,
        "auc_cross": auc_cross,
        "gain": auc_self - auc_cross,
        "gain_mean": float((auc_self - auc_cross).mean()),
        "gain_rel": float(((auc_self - auc_cross) /
                           np.maximum(auc_cross, 1e-12)).mean()),
    }


@torch.no_grad()
def horizon_shuffle_control(
    fc, x: torch.Tensor, E: torch.Tensor,
    n_steps: int = 6, horizons=None, n_repeat: int = 3, seed: int = 0,
) -> Dict[str, object]:
    """★ horizon 대응 섞기 대조군 — gain 이 진짜인지 판정하는 핵심 검사.

    설명의 **내용은 그대로 두고 horizon↔설명 대응만 무작위로 섞는다.**
    이렇게 하면 "설명 자체의 품질"은 유지되고 **horizon 대응 정보만 파괴**된다.
    따라서 gain 이 대응에서 오는 것이라면 섞은 뒤에는 사라지거나 음수가 되어야 한다.

    왜 필요한가:
        deletion 계열 지표는 입력 크기에 오염된다 — 실측상 ``|x|`` 만으로 지워도
        모델 자기 설명보다 좋은 점수가 나온다(ETTh1 정규화점수 2.13).
        marginal 비교는 이 때문에 신뢰할 수 없다. gain 은 같은 방법 내부의 차이라
        오염이 상쇄되지만, 그 사실을 **증명하려면** 이 대조가 필요하다.

    Returns:
        ``real`` 실제 gain, ``shuffled`` 섞은 뒤 gain(반복 평균),
        ``margin`` = real − shuffled  (양수여야 발견이 성립),
        ``passes`` real > shuffled 여부
    """
    real = horizon_resolved_deletion(fc, x, E, n_steps=n_steps,
                                     horizons=horizons)["gain_mean"]
    if horizons is None:
        H = E.shape[1]
        horizons = np.unique(np.linspace(0, H - 1, min(8, H)).round().astype(int)).tolist()
    g = torch.Generator(device="cpu").manual_seed(seed)
    outs = []
    for _ in range(n_repeat):
        perm = torch.randperm(len(horizons), generator=g).tolist()
        Es = E.clone()
        for i, h in enumerate(horizons):
            Es[:, h] = E[:, horizons[perm[i]]]
        outs.append(horizon_resolved_deletion(fc, x, Es, n_steps=n_steps,
                                              horizons=horizons)["gain_mean"])
    sh = float(np.mean(outs))
    return {"real": real, "shuffled": sh, "shuffled_std": float(np.std(outs)),
            "margin": real - sh, "passes": bool(real > sh)}


@torch.no_grad()
def horizon_offset_control(
    fc, x: torch.Tensor, E: torch.Tensor,
    n_steps: int = 6, horizons=None,
    offsets: Sequence[int] = (1, 2, 4, 8, 16, 32),
) -> Dict[str, object]:
    """★ 거리별 shuffle margin — 무작위 순열이 감추는 것을 드러낸다.

    ``horizon_shuffle_control`` 은 horizon 전체에 대한 무작위 순열을 쓴다.
    E 가 매끄러운 구조를 가지면 무작위 π(h) 는 대개 h 에서 멀리 떨어지므로,
    그 margin 은 "**먼** step 끼리 다르다"는 쉬운 주장만 검증한다.
    진짜 쟁점은 "**인접** step 도 다른가"이다.

    여기서는 π 대신 고정 오프셋 d 를 쓴다. step h 를 행 ``E[h+d]`` 로 채점하고,
    d 를 키우며 margin(d) = AUC(h; E[h]) - AUC(h; E[h+d]) 를 잰다.

    margin(1) 이 0 이면 축은 개별 step 이 아니라 몇 개의 블록만 필요하다는 뜻이고,
    margin(1) > 0 이면 인접 step 도 실제로 다른 근거를 쓴다는 뜻이다.
    """
    fc.eval()
    x = x.to(fc.device)
    E = E.to(fc.device)
    if E.dim() == 4:
        E = E.abs().sum(dim=-1)                            # (B, H, L)
    B, H, L = E.shape
    y0 = fc(x)

    if horizons is None:
        horizons = np.unique(np.linspace(0, H - 1, min(8, H))
                             .round().astype(int)).tolist()
    fracs = np.linspace(0, 1, n_steps + 1)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    # ★ paired 교란. 조건마다 새로 뽑으면 조건 간 차이에 몬테카를로 잡음이
    #   그대로 실린다 (실측: rank=1 에서 이론값 0 대신 -0.03). 대체 인덱스를
    #   미리 한 번만 뽑아 모든 조건이 같은 패턴을 쓰게 하면 차이는 순서 차이만
    #   반영한다.
    _g = torch.Generator(device="cpu").manual_seed(0)
    _src = torch.randint(0, L, (B, L), generator=_g).to(x.device)

    def _auc(imp_bl, h):
        rank = torch.argsort(imp_bl, dim=1, descending=True)
        errs = []
        for fr in fracs:
            k = int(round(fr * L))
            if k == 0:
                errs.append(0.0)
                continue
            xm = x.clone()
            sel = rank[:, :k]
            bidx = torch.arange(B, device=x.device).unsqueeze(1).expand_as(sel)
            xm[bidx, sel] = x[bidx, _src[:, :k]]
            errs.append((fc(xm)[:, h] - y0[:, h]).pow(2).mean().item())
        return float(trapz(np.array(errs), fracs))

    self_auc = {h: _auc(E[:, h], h) for h in horizons}
    out = {"horizons": list(horizons), "offsets": [], "margin": [], "n_pairs": []}
    for d in offsets:
        if d >= H:
            continue
        vals = []
        for h in horizons:
            # h+d 와 h-d 중 범위 안에 드는 쪽을 쓴다. 둘 다 되면 평균한다.
            cand = [hh for hh in (h + d, h - d) if 0 <= hh < H]
            if not cand:
                continue
            other = float(np.mean([_auc(E[:, hh], h) for hh in cand]))
            vals.append(self_auc[h] - other)
        if not vals:
            continue
        out["offsets"].append(int(d))
        out["margin"].append(float(np.mean(vals)))
        out["n_pairs"].append(len(vals))
    return out


@torch.no_grad()
def horizon_rank_sweep(
    fc, x: torch.Tensor, E: torch.Tensor,
    ranks: Sequence[int] = (1, 2, 3, 4, 6, 8),
    n_steps: int = 8, horizons=None,
) -> Dict[str, object]:
    """★ rank-r 근사가 gain 을 얼마나 복원하는가 — 저차원 주장의 핵심 검사.

    E 를 절단 SVD 로 rank r 까지만 남기고 같은 프로토콜로 채점한다.

    r=1 이면 모든 행이 한 벡터의 스칼라배이므로 argsort 가 행마다 같아지고,
    따라서 gain 은 **정확히 0** 이어야 한다. 이것이 이 검사의 sanity check 다.
    r=2 에서 이미 전체 gain 의 대부분이 복원된다면, horizon 축은 H 개의 행이
    아니라 두 개의 basis map 으로 충분하다는 뜻이 된다.
    """
    fc.eval()
    x = x.to(fc.device)
    E = E.to(fc.device)
    if E.dim() == 4:
        E = E.abs().sum(dim=-1)                            # (B, H, L)
    B, H, L = E.shape
    y0 = fc(x)
    if horizons is None:
        horizons = np.unique(np.linspace(0, H - 1, min(8, H))
                             .round().astype(int)).tolist()
    fracs = np.linspace(0, 1, n_steps + 1)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    # ★ paired 교란. 조건마다 새로 뽑으면 조건 간 차이에 몬테카를로 잡음이
    #   그대로 실린다 (실측: rank=1 에서 이론값 0 대신 -0.03). 대체 인덱스를
    #   미리 한 번만 뽑아 모든 조건이 같은 패턴을 쓰게 하면 차이는 순서 차이만
    #   반영한다.
    _g = torch.Generator(device="cpu").manual_seed(0)
    _src = torch.randint(0, L, (B, L), generator=_g).to(x.device)

    def _auc(imp_bl, h):
        rank = torch.argsort(imp_bl, dim=1, descending=True)
        errs = []
        for fr in fracs:
            k = int(round(fr * L))
            if k == 0:
                errs.append(0.0)
                continue
            xm = x.clone()
            sel = rank[:, :k]
            bidx = torch.arange(B, device=x.device).unsqueeze(1).expand_as(sel)
            xm[bidx, sel] = x[bidx, _src[:, :k]]
            errs.append((fc(xm)[:, h] - y0[:, h]).pow(2).mean().item())
        return float(trapz(np.array(errs), fracs))

    def _gain(Ez):
        Em = Ez.mean(dim=1)
        return float(np.mean([_auc(Ez[:, h], h) - _auc(Em, h) for h in horizons]))

    # 배치별 절단 SVD. E 는 이미 비음수 크기 맵이다.
    U, S, Vh = torch.linalg.svd(E, full_matrices=False)     # (B,H,k),(B,k),(B,k,L)
    k = S.shape[-1]
    out = {"ranks": [], "gain": [], "energy": [],
           "gain_full": _gain(E), "max_rank": int(k)}
    tot = (S ** 2).sum(dim=-1)
    for r in ranks:
        if r > k:
            continue
        Er = (U[:, :, :r] * S[:, None, :r]) @ Vh[:, :r]
        out["ranks"].append(int(r))
        out["gain"].append(_gain(Er))
        out["energy"].append(float(((S[:, :r] ** 2).sum(dim=-1) / tot.clamp_min(1e-12)).mean()))
    return out


# ---------------------------------------------------------------------------
# 3. Path Consistency (IDEA-1 §4)
# ---------------------------------------------------------------------------

def path_consistency(
    path_input_importance: np.ndarray,
    direct_input_importance: np.ndarray,
) -> Dict[str, float]:
    """경로를 경유해 얻은 입력 중요도 vs 직접 측정한 입력 중요도의 일치도.

    낮으면 두 설명 중 하나는 모델의 실제 계산 경로가 아니다.
    → 기존 방법을 **감사(audit)** 하는 도구.

    Args:
        둘 다 같은 길이의 1-D 배열 (구간 단위로 맞춰서 넘길 것).
    """
    a = np.abs(np.asarray(path_input_importance, dtype=np.float64)).ravel()
    b = np.abs(np.asarray(direct_input_importance, dtype=np.float64)).ravel()
    if a.shape != b.shape:
        raise ValueError(f"길이 불일치: {a.shape} vs {b.shape}")
    if a.std() < 1e-12 or b.std() < 1e-12:
        return {"pearson": float("nan"), "spearman": float("nan"),
                "top1_agree": float("nan")}

    pearson = float(np.corrcoef(a, b)[0, 1])
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    spearman = float(np.corrcoef(ra, rb)[0, 1])
    return {
        "pearson": pearson,
        "spearman": spearman,
        "top1_agree": float(int(np.argmax(a) == np.argmax(b))),
    }


def segments_to_pointwise(seg_vals: np.ndarray,
                          seg_bounds: List[tuple], L: int) -> np.ndarray:
    """구간 단위 중요도를 시점 단위로 펼친다 (구간 내 균등 분배)."""
    out = np.zeros(L, dtype=np.float64)
    for v, (t0, t1) in zip(seg_vals, seg_bounds):
        out[t0:t1] = v / max(t1 - t0, 1)
    return out


def pointwise_to_segments(point_vals: np.ndarray,
                          seg_bounds: List[tuple]) -> np.ndarray:
    """시점 단위 중요도를 구간 단위로 합친다."""
    return np.array([np.asarray(point_vals)[t0:t1].sum() for t0, t1 in seg_bounds])


# ---------------------------------------------------------------------------
# TODO (방법론 확정 후): 기존 TS-XAI 문헌 표준 지표와의 비교
# ---------------------------------------------------------------------------
# 지금 toy 단계에서는 불필요하지만, 우리 방법이 확정되면 **가능한 범위에서**
# 기존 논문들이 쓰는 지표로도 보고하면 비교가 쉬워진다 (필수는 아님).
#
#   AUP / AUR            Dynamask (ICML'21) — mask 정보량 대비 precision/recall 곡선
#   Comprehensiveness    상위 중요 구간 제거 시 성능 하락 (ERASER 계열)
#   Sufficiency          상위 중요 구간만 남겼을 때 성능 유지
#   Explanation AUPRC/AUROC   TimeX (NeurIPS'23) / TimeX++ (ICML'24) 의 표준 보고 형식
#   Masked-accuracy drop      ContraLSP (ICLR'24)
#   CRPS degradation          Dissecting Chronos ('26) — 확률예측 모델용
#
# 주의: 이들 대부분이 **classification** 기준으로 정의되어 있어 forecasting에
# 그대로 옮기려면 재정의가 필요하다 (RELATED_WORK.md §4의 gap G3).
# 재정의 자체가 본 연구의 기여가 될 수 있으므로, 옮길 때 정의를 명시할 것.
