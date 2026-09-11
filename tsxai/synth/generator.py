"""정답 설명(ground-truth explanation)을 동반한 합성 시계열 생성기.

`RESEARCH_PLAN.md` §3 규격을 구현한다. 신호만 만드는 것이 아니라
**어느 입력 시점이 어느 예측 시점에 실제로 영향을 주는지**를 함께 기록한다.
이것이 (2) explainability method의 유일한 정량 평가 근거다.

각 샘플이 제공하는 것
---------------------
``x``            : (L, C)      입력
``y``            : (H, C)      정답 예측 (노이즈 없는 결정적 부분)
``causal[t, h]`` : (L, H) bool 입력 시점 t가 예측 시점 h에 영향을 주는가
``concept[t]``   : (L,) int    구간 개념 라벨 (trend/seasonal/spike/...)
``params``       : dict        생성 파라미터 (주기, 기울기, 전환 시점 등)

설계 원칙
---------
* **causal mask는 생성 과정에서 유도한다.** 사람이 "중요해 보이는 곳"을 찍는 게 아니라,
  y를 만드는 함수가 실제로 x의 어느 좌표를 읽었는지를 기록한다.
* horizon마다 의존 구조가 **다르도록** 설계된 생성기를 포함한다
  (``horizon_split``). IDEA-2(HRX)의 핵심 검증 대상.
* 모든 생성기는 seed로 완전히 재현 가능하다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

# 개념 라벨 (TS-Dict / regime 분석에서 재사용)
CONCEPT_NAMES = [
    "noise",       # 0
    "trend",       # 1
    "seasonal",    # 2
    "spike",       # 3
    "level_shift", # 4
    "regime_a",    # 5
    "regime_b",    # 6
]
CONCEPT_ID = {n: i for i, n in enumerate(CONCEPT_NAMES)}


@dataclass
class SynthConfig:
    name: str = "seasonal"
    n_samples: int = 4000
    seq_len: int = 96
    pred_len: int = 48
    n_channels: int = 1          # 우선 univariate
    noise_std: float = 0.1
    seed: int = 2024
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 개별 생성기
# ---------------------------------------------------------------------------
# 각 생성기 규약:
#   fn(rng, L, H, cfg) -> (x[L], y[H], causal[L, H] bool, concept[L] int, params dict)
# 단일 채널 기준. 다채널은 make_dataset이 채널별로 독립 호출해 쌓는다.
# ---------------------------------------------------------------------------


def _gen_seasonal(rng, L, H, cfg):
    """순수 주기 신호. 예측은 위상 연장.

    정답 설명: 주기 P의 배수만큼 떨어진 과거 시점이 각 horizon에 영향.
    → causal[t, h] = True  iff  (L + h - t) % P == 0
    """
    P = int(cfg.extra.get("period", 24))
    amp = rng.uniform(0.8, 1.2)
    phase = rng.uniform(0, 2 * np.pi)
    t_all = np.arange(L + H)
    clean = amp * np.sin(2 * np.pi * t_all / P + phase)

    x = clean[:L] + rng.normal(0, cfg.noise_std, L)
    y = clean[L:]

    t_idx = np.arange(L)[:, None]
    h_idx = np.arange(H)[None, :]
    causal = ((L + h_idx - t_idx) % P) == 0

    concept = np.full(L, CONCEPT_ID["seasonal"], dtype=np.int64)
    return x, y, causal, concept, {"period": P, "amp": amp, "phase": phase}


def _gen_trend(rng, L, H, cfg):
    """선형 추세. 예측은 기울기 외삽.

    정답 설명: 기울기는 lookback 전체(특히 양 끝)에서 추정된다.
    OLS 기울기의 해석적 민감도 |t - mean(t)| 로 가중해 상위 구간을 causal로 표시.
    """
    slope = rng.uniform(-0.05, 0.05)
    intercept = rng.uniform(-1, 1)
    t_all = np.arange(L + H)
    clean = intercept + slope * t_all

    x = clean[:L] + rng.normal(0, cfg.noise_std, L)
    y = clean[L:]

    # OLS 기울기에 대한 각 시점의 영향도 ∝ |t - t̄|
    tt = np.arange(L)
    infl = np.abs(tt - tt.mean())
    thr = np.quantile(infl, 0.6)          # 상위 40% 시점을 causal로
    causal = np.repeat((infl > thr)[:, None], H, axis=1)

    concept = np.full(L, CONCEPT_ID["trend"], dtype=np.int64)
    return x, y, causal, concept, {"slope": slope, "intercept": intercept}


def _gen_spike(rng, L, H, cfg):
    """국소 스파이크가 단기 예측에만 영향을 주는 신호.

    y[h] = base[h] + decay^h * spike_amp   (h < effect_len)
    정답 설명: 스파이크 위치만이, 그것도 짧은 horizon에만 영향.
    → horizon-conditional 설명(IDEA-2)의 핵심 테스트 케이스.
    """
    P = int(cfg.extra.get("period", 24))
    effect_len = int(cfg.extra.get("effect_len", max(1, H // 4)))
    decay = float(cfg.extra.get("decay", 0.8))

    amp = rng.uniform(0.8, 1.2)
    phase = rng.uniform(0, 2 * np.pi)
    t_all = np.arange(L + H)
    base = amp * np.sin(2 * np.pi * t_all / P + phase)

    spike_pos = int(rng.integers(L - 12, L))       # 최근 구간에 스파이크
    spike_amp = rng.uniform(2.0, 3.0) * rng.choice([-1.0, 1.0])

    x = base[:L].copy()
    x[spike_pos] += spike_amp
    x = x + rng.normal(0, cfg.noise_std, L)

    y = base[L:].copy()
    h = np.arange(H)
    eff = np.where(h < effect_len, (decay ** h) * spike_amp, 0.0)
    y = y + eff

    t_idx = np.arange(L)[:, None]
    h_idx = np.arange(H)[None, :]
    causal = ((L + h_idx - t_idx) % P) == 0          # 주기 성분
    causal[spike_pos, :effect_len] = True            # 스파이크의 단기 영향

    concept = np.full(L, CONCEPT_ID["seasonal"], dtype=np.int64)
    concept[spike_pos] = CONCEPT_ID["spike"]
    return x, y, causal, concept, {
        "period": P, "spike_pos": spike_pos, "spike_amp": spike_amp,
        "effect_len": effect_len, "decay": decay}


def _gen_horizon_split(rng, L, H, cfg):
    """★ 단기와 장기가 **서로 다른 입력 구간**에 의존하도록 설계한 신호.

    - 단기(h < H/2): 최근 ``k_recent`` 시점의 이동평균 (국소 정보)
    - 장기(h >= H/2): 먼 과거 구간의 저주파 성분 (전역 정보)

    IDEA-2(HRX)의 결정적 검증 데이터.
    horizon 축을 뭉개는 기존 설명 방법은 이 구조를 **원리적으로 표현할 수 없다.**
    """
    k_recent = int(cfg.extra.get("k_recent", 8))
    P_long = int(cfg.extra.get("period_long", 48))
    far_end = int(cfg.extra.get("far_end", L // 2))   # [0, far_end) = 먼 과거

    amp = rng.uniform(0.8, 1.2)
    phase = rng.uniform(0, 2 * np.pi)
    t = np.arange(L)
    slow = amp * np.sin(2 * np.pi * t / P_long + phase)
    fast = rng.normal(0, 0.5, L)
    x_clean = slow + fast
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    half = H // 2
    short_val = x_clean[-k_recent:].mean()
    long_val = x_clean[:far_end].mean()

    y = np.empty(H)
    y[:half] = short_val
    y[half:] = long_val

    causal = np.zeros((L, H), dtype=bool)
    causal[L - k_recent:, :half] = True
    causal[:far_end, half:] = True

    concept = np.full(L, CONCEPT_ID["noise"], dtype=np.int64)
    concept[:far_end] = CONCEPT_ID["seasonal"]
    concept[L - k_recent:] = CONCEPT_ID["trend"]
    return x, y, causal, concept, {
        "k_recent": k_recent, "far_end": far_end, "period_long": P_long,
        "short_val": short_val, "long_val": long_val}


def _gen_regime(rng, L, H, cfg):
    """레짐 전환 신호 — 마지막 레짐만이 예측을 결정한다.

    두 레짐: A = 저주파·저분산, B = 고주파·고분산.
    전환 시점 이후 구간만 causal.
    IDEA-4(RegimeLens)의 기본 데이터.
    """
    P_a = int(cfg.extra.get("period_a", 32))
    P_b = int(cfg.extra.get("period_b", 8))
    switch = int(rng.integers(L // 4, 3 * L // 4))
    first_is_a = bool(rng.integers(0, 2))

    Pa, Pb = (P_a, P_b) if first_is_a else (P_b, P_a)
    phase = rng.uniform(0, 2 * np.pi)
    t_all = np.arange(L + H)

    seg1 = np.sin(2 * np.pi * t_all / Pa + phase)
    # 전환점에서 연속이 되도록 두 번째 레짐의 위상을 맞춘다
    phase2 = (2 * np.pi * switch / Pa + phase) - 2 * np.pi * switch / Pb
    seg2 = np.sin(2 * np.pi * t_all / Pb + phase2)

    clean = np.where(t_all < switch, seg1, seg2)
    x = clean[:L] + rng.normal(0, cfg.noise_std, L)
    y = clean[L:]

    P_last = Pb
    t_idx = np.arange(L)[:, None]
    h_idx = np.arange(H)[None, :]
    causal = (((L + h_idx - t_idx) % P_last) == 0) & (t_idx >= switch)

    concept = np.where(
        np.arange(L) < switch,
        CONCEPT_ID["regime_a"] if first_is_a else CONCEPT_ID["regime_b"],
        CONCEPT_ID["regime_b"] if first_is_a else CONCEPT_ID["regime_a"],
    ).astype(np.int64)
    return x, y, causal, concept, {
        "switch": switch, "period_a": Pa, "period_b": Pb,
        "first_is_a": first_is_a}


def _gen_mixed(rng, L, H, cfg):
    """추세 + 계절 + 스파이크 혼합. 난이도 상향용."""
    xs, ys, cs, cons, ps = [], [], [], [], {}
    for fn, key in ((_gen_trend, "trend"), (_gen_seasonal, "seasonal")):
        x, y, c, con, p = fn(rng, L, H, cfg)
        xs.append(x); ys.append(y); cs.append(c); cons.append(con)
        ps[key] = p
    x = sum(xs) / len(xs)
    y = sum(ys) / len(ys)
    causal = np.logical_or.reduce(cs)
    concept = cons[1]          # 계절 성분을 기본 라벨로
    return x, y, causal, concept, ps




def _gen_multiband(rng, L, H, cfg):
    """★ HRX의 결정적 대조 데이터 — horizon 의존성이 **의도적으로 고차원**.

    예측 구간을 ``n_band`` 개 블록으로 나누고, **각 블록이 서로 다른 입력 구간**을
    참조하게 만든다. 설계상 설명 행렬의 계수는 최소 ``n_band`` 여야 한다.

    왜 필요한가:
        기존 데이터에서 관측된 rank_eff ≈ 1.7 이 (a) 모델이 정말 저차원 근거만
        쓰는 것인지 (b) 우리 측정이 고차원 구조를 못 잡는 천장인지 구분할 수 없다.
        이 생성기에서 rank_eff 가 n_band 까지 올라가면 (a), 여전히 ~2에 머물면 (b).
    """
    n_band = int(cfg.extra.get("n_band", 4))
    seg = max(2, L // (n_band * 2))          # 각 블록이 참조할 입력 구간 길이

    x_clean = rng.normal(0, 1.0, L)
    # 약한 자기상관을 넣어 시계열답게 만든다
    for i in range(1, L):
        x_clean[i] = 0.6 * x_clean[i - 1] + 0.8 * x_clean[i]
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    # 참조 구간을 lookback 전체에 균등 배치 (겹치지 않게)
    starts = np.linspace(0, L - seg, n_band).round().astype(int)
    edges = np.linspace(0, H, n_band + 1).round().astype(int)

    y = np.empty(H)
    causal = np.zeros((L, H), dtype=bool)
    concept = np.full(L, CONCEPT_ID["noise"], dtype=np.int64)
    for b in range(n_band):
        h0, h1 = edges[b], edges[b + 1]
        if h1 <= h0:
            continue
        s = starts[b]
        y[h0:h1] = x_clean[s:s + seg].mean()
        causal[s:s + seg, h0:h1] = True
        concept[s:s + seg] = CONCEPT_ID["seasonal"] if b % 2 else CONCEPT_ID["trend"]

    return x, y, causal, concept, {
        "n_band": n_band, "seg": seg,
        "starts": starts.tolist(), "edges": edges.tolist()}


def _gen_lowrank(rng, L, H, cfg):
    """multiband의 짝 — 모든 horizon이 **같은** 구간을 참조 (설계 rank = 1).

    측정 하한을 확인하는 대조군. 여기서 rank_eff 가 1 근처로 나와야
    rank 지표가 제대로 작동한다는 뜻이다.
    """
    seg = max(2, L // 8)
    x_clean = rng.normal(0, 1.0, L)
    for i in range(1, L):
        x_clean[i] = 0.6 * x_clean[i - 1] + 0.8 * x_clean[i]
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    s = L - seg                                   # 항상 최근 구간만
    val = x_clean[s:].mean()
    decay = np.exp(-np.arange(H) / max(H / 3, 1))  # horizon마다 크기만 다름
    y = val * decay

    causal = np.zeros((L, H), dtype=bool)
    causal[s:, :] = True
    concept = np.full(L, CONCEPT_ID["noise"], dtype=np.int64)
    concept[s:] = CONCEPT_ID["trend"]
    return x, y, causal, concept, {"seg": seg, "start": int(s)}


def _gen_plantrank(rng, L, H, cfg):
    """★ Jacobian 을 **직접** 심는 생성기 — 계측기 검정용.

    왜 필요한가
    -----------
    다른 생성기는 "인과 마스크" 를 심는다. 마스크의 rank 와 모델이 실제로 쓰는
    Jacobian 의 rank 는 다를 수 있다. ``_gen_lagmix`` 의 주석이 말하듯 사인파는 두
    점이면 결정되므로, 마스크가 rank 22 라고 주장해도 모델이 rank 2 를 쓰는 것이
    맞다. 그 경우 낮은 rank 를 보고한 계측기가 아니라 **라벨이 틀린 것** 이다.

    여기서는 ``y = A x`` 로 정의한다. 참 Jacobian 이 곧 A 이므로 라벨이 정의상 옳다.

    왜 A 를 **비음수** 로 만드는가 (중요)
    ------------------------------------
    ``hrx_metrics`` 의 유효 rank 는 ``|E|`` 를 행 정규화한 뒤의 특이값으로 잰다.
    부호가 섞인 무작위 A 는 절댓값을 취하는 순간 rank 가 무너진다 (실측: 심은 8 이
    1.24 로 측정된다). 계측기가 재는 것은 **크기 지도의 rank** 이므로, 검정도 크기에
    rank 를 심어야 공정하다. 그래서 서로 떨어진 비음수 봉우리 r 개의 외적 합으로
    A 를 만든다. 각 봉우리는 "예측 시점 몇 개가 lookback 의 한 구간을 본다" 는 뜻이라
    현실적이기도 하다.

    ``cfg.extra["rank"]`` 로 r 을 준다 (기본 4).
    """
    r = int(cfg.extra.get("rank", 4))
    r = max(1, min(r, min(L, H)))
    x_clean = rng.normal(0, 1.0, L)
    for i in range(1, L):
        x_clean[i] = 0.6 * x_clean[i - 1] + 0.8 * x_clean[i]
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    # ★ A 는 **모든 표본이 공유** 해야 한다. 생성기는 창 하나마다 호출되므로
    #   여기서 rng 를 쓰면 창마다 다른 사상이 되어 회수할 대상 자체가 없어진다
    #   (실측: 최소자승 MSE 가 목표 분산의 74% 였다). 설정에서 결정되는 별도
    #   난수열로 A 를 만든다.
    arng = np.random.default_rng(abs(hash((int(cfg.seed), r, L, H))) % (2 ** 32))
    hh = np.arange(H)[:, None].astype(float)
    tt = np.arange(L)[None, :].astype(float)
    hc = np.linspace(0, H - 1, r + 2)[1:-1]          # 예측 시점 쪽 중심
    tc = arng.permutation(np.linspace(0, L - 1, r + 2)[1:-1])  # lookback 쪽 중심
    hs, ts = max(H / (3.0 * r), 1.0), max(L / (3.0 * r), 1.0)
    A = np.zeros((H, L))
    for i in range(r):
        u = np.exp(-0.5 * ((hh - hc[i]) / hs) ** 2)   # (H,1)
        v = np.exp(-0.5 * ((tt - tc[i]) / ts) ** 2)   # (1,L)
        A += u * v
    A /= np.maximum(A.sum(1, keepdims=True), 1e-12)   # 행 합 1
    # ★ 관측된 x 로 정의한다. x_clean 을 쓰면 모델이 보는 입력과 목표를 만든
    #   입력이 달라 errors-in-variables 가 되고, 최소자승조차 저계수로 수축한다
    #   (실측: 참 13.40 이 2.21 로 회수된다). 여기서는 계측기를 검정하는 것이
    #   목적이므로 사상이 정확히 식별되어야 한다.
    y = A @ x

    W = A.T                                           # (L, H), 이미 비음수
    causal = np.zeros_like(W, dtype=bool)
    for h in range(H):
        col = W[:, h]
        idx = np.argsort(-col)
        cum = np.cumsum(col[idx]) / max(col.sum(), 1e-12)
        causal[idx[: int(np.searchsorted(cum, 0.9) + 1)], h] = True
    concept = np.full(L, CONCEPT_ID["noise"], dtype=np.int64)
    concept[causal.any(1)] = CONCEPT_ID["trend"]
    sv = np.linalg.svd(A, compute_uv=False) ** 2
    rank_true = float(sv.sum() ** 2 / max((sv ** 2).sum(), 1e-24))
    return x, y, causal, concept, {"rank_set": r, "rank_true": rank_true}


def _gen_lagmix(rng, L, H, cfg):
    """★ 구성적 주기 신호 — seasonal/spike의 라벨 결함을 고친 대체 생성기.

    왜 필요한가 (중요):
        기존 ``seasonal`` 은 causal[t,h] = ((L+h-t) % P == 0) 으로 라벨했다.
        그런데 사인파는 진폭·위상 2개 파라미터로 결정되므로 lookback의 **아무 2점
        이상**이면 충분하다. 즉 그 라벨은 "주기 배수 시점만 원인"이라는 **주장**일 뿐
        최소충분통계량이 아니며, rank≈22 를 정답이라 우기게 된다.
        모델이 rank 2 를 쓰는 게 맞고 라벨이 틀린 것이다.

    여기서는 y 를 **지정한 소수의 lag 로부터 명시적으로 구성**한다.
    y[h] = sum_j w[h,j] * x_clean[pos[h,j]]  →  causal 이 정의상 정확하다.
    정답 rank 는 사용한 서로 다른 lag 집합의 구조로 결정된다.
    """
    n_lag = int(cfg.extra.get("n_lag", 3))
    P = int(cfg.extra.get("period", 24))

    # 주기 구조를 가진 배경 신호 (현실성 확보)
    amp = rng.uniform(0.8, 1.2)
    phase = rng.uniform(0, 2 * np.pi)
    t = np.arange(L)
    x_clean = amp * np.sin(2 * np.pi * t / P + phase) + rng.normal(0, 0.4, L)
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    # horizon 마다 "가장 가까운 주기 배수 lag" 를 포함해 n_lag 개를 고른다
    causal = np.zeros((L, H), dtype=bool)
    y = np.zeros(H)
    W = rng.dirichlet(np.ones(n_lag), size=H)
    for h in range(H):
        base = (L - 1) - ((h + 1) % P)                # 주기 정렬 lag
        pos = [int(np.clip(base - j * P, 0, L - 1)) for j in range(n_lag)]
        for j, pj in enumerate(pos):
            y[h] += W[h, j] * x_clean[pj]
            causal[pj, h] = True

    concept = np.full(L, CONCEPT_ID["seasonal"], dtype=np.int64)
    return x, y, causal, concept, {"period": P, "n_lag": n_lag}


def _gen_recency(rng, L, H, cfg):
    """구성적 최근성 신호 — horizon 이 길수록 더 넓은 최근 구간을 평균한다.

    y[h] = mean(x_clean[L-w(h) : L]),  w(h) = w0 * (1 + h/H * grow)
    정답 rank 는 w(h) 가 만드는 중첩 구조로 자연히 결정된다 (보통 2~4).
    """
    w0 = int(cfg.extra.get("w0", max(2, L // 24)))
    grow = float(cfg.extra.get("grow", 8.0))

    x_clean = rng.normal(0, 1.0, L)
    for i in range(1, L):
        x_clean[i] = 0.7 * x_clean[i - 1] + 0.7 * x_clean[i]
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    y = np.zeros(H)
    causal = np.zeros((L, H), dtype=bool)
    for h in range(H):
        w = int(np.clip(w0 * (1 + (h / max(H - 1, 1)) * grow), 1, L))
        y[h] = x_clean[L - w:].mean()
        causal[L - w:, h] = True

    concept = np.full(L, CONCEPT_ID["trend"], dtype=np.int64)
    return x, y, causal, concept, {"w0": w0, "grow": grow}


# ---------------------------------------------------------------------------
# 라벨 유효성 구분 — ★ 이 표가 분석의 신뢰성을 좌우한다
# ---------------------------------------------------------------------------
#  constructive : y 가 지정된 x 좌표의 **명시적 함수**로 만들어진다.
#                 → causal mask 가 정의상 정확하다. AUPRC 류 정답 대조에 사용 가능.
#  asserted     : y 를 만든 뒤 "이 시점들이 원인일 것"이라고 **규칙으로 단정**했다.
#                 → 최소충분통계량이 아닐 수 있다. 정답 대조에 쓰면 안 되고,
#                   faithfulness(deletion 등) 평가에만 쓴다.
#
#  실제로 asserted 생성기(seasonal/spike/regime)에서 측정 rank/AUPRC 가 크게
#  낮게 나왔는데, 확인해 보니 모델이 아니라 **라벨이 틀린 것**이었다.
# ---------------------------------------------------------------------------
LABEL_KIND: Dict[str, str] = {
    "sparsenull": "constructive",
    "sparsesplit": "constructive",
    "sparseband": "constructive",
    "sparseshift": "constructive",
    "multifreq": "constructive",   # y[h] 가 지정된 좌표 하나의 값이다
    "lowrank": "constructive",
    "plantrank": "constructive",
    "multiband": "constructive",
    "horizon_split": "constructive",
    "lagmix": "constructive",
    "recency": "constructive",
    "multiperiod": "constructive",
    "trend": "asserted",      # OLS 영향도 상위 40%로 임의 절단
    "seasonal": "asserted",   # 주기 배수 lag 만 원인이라 단정 (최소충분통계 아님)
    "spike": "asserted",
    "regime": "asserted",
    "mixed": "asserted",
}


def constructive_datasets() -> List[str]:
    """정답 대조(AUPRC)에 쓸 수 있는 생성기 목록."""
    return sorted(k for k, v in LABEL_KIND.items() if v == "constructive")




def _gen_multiperiod(rng, L, H, cfg):
    """★ 메커니즘 규명용 — **주기 개수만** 통제한 신호.

    가설: horizon 이득의 크기는 데이터의 주기 성분 **개수**로 결정된다.
    주기가 여러 개면 horizon 마다 정렬되는 성분이 달라져 근거가 갈라진다.

    ⚠️ 스케일 통제가 핵심이다 (초기 구현의 치명적 결함)
        처음에는 ``y[h] = c[pos] * n_p`` 로 타깃을 주기 개수에 비례해 키웠다.
        그러면 타깃 분산이 n_p² 로 커져 **MSE 기반 이득이 자동으로 커진다.**
        실측에서 절대 gain 은 주기수와 r=+0.90 이었지만, 분산으로 정규화한
        상대 gain 은 r=-0.33 으로 **부호가 뒤집혔다** — 인과가 아니라 눈금 효과였다.

        지금 구현은 n_p 와 무관하게
          * 입력 x 의 분산 ≈ 1  (성분 진폭을 1/sqrt(n_p) 로)
          * 타깃 y 의 분산 ≈ 1  (성분을 자기 진폭으로 나눠 표준화)
        을 유지한다. 따라서 남는 차이는 **주기 개수 하나뿐**이다.
    """
    n_p = int(cfg.extra.get("n_period", 2))
    base = int(cfg.extra.get("base_period", 12))
    periods = [base * (k + 1) + k for k in range(n_p)]   # 서로 배수 아님

    amp = 1.0 / np.sqrt(n_p)          # ← x 분산을 n_p 와 무관하게 고정
    t = np.arange(L)
    comps, x_clean = [], np.zeros(L)
    for P in periods:
        ph = rng.uniform(0, 2 * np.pi)
        c = amp * np.sin(2 * np.pi * t / P + ph)
        comps.append((P, c))
        x_clean = x_clean + c
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    y = np.zeros(H)
    causal = np.zeros((L, H), dtype=bool)
    for h in range(H):
        k = h % n_p                                   # horizon 이 성분 사이를 순환
        P, c = comps[k]
        pos = int(np.clip((L - 1) - ((h + 1) % P), 0, L - 1))
        y[h] = c[pos] / amp                           # ← y 분산도 고정 (표준화)
        causal[pos, h] = True

    concept = np.full(L, CONCEPT_ID["seasonal"], dtype=np.int64)
    return x, y, causal, concept, {"n_period": n_p, "periods": periods,
                                   "amp": amp}



def _gen_multifreq(rng, L, H, cfg):
    """★ 티저용 — 예측 구간마다 과거의 **연속 조각**을 그대로 읽는다.

    두 번의 실패를 거쳐 나온 설계다.

    1) ``multiband`` 는 각 구간의 목표를 ``x[s:s+seg].mean()`` 으로 두었다.
       미래가 계단 함수가 되어, 입력(잡음 섞인 계열)과 전혀 다른 신호로 보인다.
    2) 그것을 고치려고 반송파를 정현파 합으로 바꾸고 조각을 읽게 했더니,
       이번에는 **근거가 흩어졌다.** 정현파는 주기 구조 때문에 어느 위치에서든
       복원되므로, 정답 좌표 하나에 의존할 이유가 모델에게 없다.
       (``seasonal`` 라벨에서 겪은 것과 같은 함정이다.)

    그래서 두 요소를 분리한다.
        반송파   AR(1) 잡음. 다른 위치에서 복원할 수 없으므로 근거가 모인다.
        계절성   약한 정현파를 얹어 눈으로 시계열답게 보이게만 한다.
        목표     각 구간이 과거의 연속 조각을 그대로 읽는다. 미래가 곧 같은
                 신호의 한 토막이라 진폭과 질감이 입력과 같다.

    정답은 구간마다 하나씩, 서로 떨어진 **세 개의 대각선**이 된다.
    y[h] 가 지정된 좌표 하나의 값이므로 구성적 라벨이다.
    """
    n_band = int(cfg.extra.get("n_band", 3))
    rho = float(cfg.extra.get("rho", 0.55))          # AR 계수
    seas = float(cfg.extra.get("seasonal_amp", 0.35))

    # 반송파: AR(1). 예측 불가능해야 근거가 한 곳에 모인다.
    base = rng.normal(0, 1.0, L)
    for i in range(1, L):
        base[i] = rho * base[i - 1] + np.sqrt(1 - rho ** 2) * base[i]
    # 계절성은 **보이기 위한 것**이라 약하게만 얹는다.
    tt = np.arange(L)
    P = max(8, L // 8)
    x_clean = base + seas * np.sin(2 * np.pi * tt / P + rng.uniform(0, 2 * np.pi))
    x_clean = (x_clean - x_clean.mean()) / (x_clean.std() + 1e-9)
    x = x_clean + rng.normal(0, cfg.noise_std, L)

    edges = np.linspace(0, H, n_band + 1).round().astype(int)
    seg = int(max(edges[i + 1] - edges[i] for i in range(n_band)))
    if seg > L:
        raise ValueError(f"multifreq: 구간 길이 {seg} 가 lookback {L} 보다 깁니다.")
    # 뒤쪽 예측 구간일수록 더 먼 과거를 읽는다.
    starts = np.linspace(L - seg, 0, n_band).round().astype(int)

    y = np.zeros(H)
    causal = np.zeros((L, H), dtype=bool)
    for b in range(n_band):
        h0, h1 = edges[b], edges[b + 1]
        s = int(starts[b])
        for h in range(h0, h1):
            j = s + (h - h0)
            y[h] = x_clean[j]
            causal[j, h] = True

    concept = np.full(L, CONCEPT_ID["noise"], dtype=np.int64)
    return x, y, causal, concept, {"n_band": n_band, "rho": rho, "seg": seg,
                                   "starts": starts.tolist()}


# ---------------------------------------------------------------------------
# 희소 가중합 계열 (2026-08-03 추가) — 목표값이 시계열처럼 보이도록 다시 설계했다
# ---------------------------------------------------------------------------
#  왜 다시 만들었나 (실측)
#     기존 생성기는 대부분 y[h] 를 **구간 평균** 으로 정의했다. 평균을 내면 분산이
#     1/sqrt(k) 로 줄고 고주파가 죽어, 목표값이 입력의 "부드럽고 작아진 판" 이 된다.
#     실측 비율(y 표준편차 / x 표준편차)은 lowrank 0.018, plantrank 0.225,
#     recency 0.241, horizon_split 0.422, multiband 0.473 이었다. 그림으로 보면
#     예측 구간이 평평한 직선이나 2~4 단 계단이라 forecasting 과제로 보이지 않는다.
#     점 몇 개의 가중합인 lagmix 만 0.983 으로 정상이었다.
#
#  설계
#     y[h] = a[h] * ( w_S(h) · x[S(h)] )
#       * S(h): 그 스텝이 쓰는 소수의 lookback 좌표. causal 마스크가 정의상 정확하다.
#       * w: N(0,1) 을 L2 노름 1 로 맞춘다. 좌표를 흩어 놓으면 y 의 분산이 x 와 비슷해진다.
#       * a[h]: 부드러운 변조. 같은 블록 안에서도 y 가 변해 계단이 되지 않는다.
#
#  음성 대조가 성립하는 이유
#     S 와 w 를 모든 h 에서 같게 두고 a[h] 만 바꾸면 E[h] = a[h] * w 이므로 **행의
#     순서가 모든 h 에서 동일** 하다. 따라서 gain 이 정확히 0 이어야 하는데, y 는
#     a[h] 를 따라 변하므로 계열처럼 보인다. 예전 lowrank 는 a[h] 를 단조 감쇠로
#     두어 평평해 보였다.
# ---------------------------------------------------------------------------


def _fixed_rng(cfg, L, H, tag):
    """표본이 공유하는 난수열.

    ★ 좌표와 가중치는 **모든 표본이 같아야** 한다. 생성기는 창 하나마다 호출되므로
    거기서 표본용 rng 를 쓰면 창마다 다른 사상이 되어 회수할 대상 자체가 없어진다.
    ``_gen_plantrank`` 이 A 를 고정하는 것과 같은 이유이고, 실제로 이걸 빠뜨렸더니
    새 생성기 셋의 gain 이 모두 0 이었다 (2026-08-03 실측).

    ★ 씨앗은 ``hash()`` 로 만들면 안 된다. 파이썬의 문자열 해시는 프로세스마다
    salt 가 달라서 (PYTHONHASHSEED 미설정), 같은 설정으로 다시 돌려도 정답 좌표가
    바뀐다. 실제로 세 번 돌렸더니 step 0 의 좌표가 [4 8 19 95], [7 10 16 95],
    [7 15 17 95] 로 전부 달랐다 (2026-08-05 실측). 창 사이에서는 고정이라 gain 은
    정상으로 나왔지만 재현이 되지 않았다. crc32 는 프로세스와 파이썬 판을 가리지
    않고 같은 값을 준다.
    """
    key = f"{int(cfg.seed)}|{tag}|{int(L)}|{int(H)}".encode()
    return np.random.default_rng(zlib.crc32(key))


def _sparse_background(rng, L, cfg):
    """AR(1) 에 완만한 주기를 얹은 배경 신호."""
    x_clean = rng.normal(0, 1.0, L)
    for i in range(1, L):
        x_clean[i] = 0.55 * x_clean[i - 1] + 0.83 * x_clean[i]
    t = np.arange(L)
    x_clean = x_clean + 0.8 * np.sin(2 * np.pi * t / rng.uniform(18, 40)
                                     + rng.uniform(0, 2 * np.pi))
    x_clean = x_clean / (x_clean.std() + 1e-8)
    return x_clean, x_clean + rng.normal(0, cfg.noise_std, L)


def _unit_weights(rng, k):
    w = rng.normal(0, 1.0, k)
    return w / (np.linalg.norm(w) + 1e-8)


# 마지막 관측값의 몫. 실제 forecast 는 직전 값에서 이어지는데, 이것이 없으면
# 예측 구간이 과거와 무관한 높이에서 시작해 경계에서 끊긴 그림이 된다.
# 모든 스텝이 이 좌표를 공유하므로 causal 마스크에도 모든 h 에 대해 들어간다.
ANCHOR_W = 0.35


def _with_anchor(rng, L, k):
    """지지집합에 마지막 시점을 더하고 가중치를 함께 만든다.

    가중치 전체의 노름을 1 로 맞춰 y 의 분산이 x 와 비슷하게 유지된다.
    모든 스텝이 같은 가중치 벡터를 쓰되 a[h] 만 곱하는 생성기에서는 행이 서로
    비례하므로 음성 대조의 성질이 그대로 남는다.
    """
    w = _unit_weights(rng, k) * float(np.sqrt(max(1e-6, 1.0 - ANCHOR_W ** 2)))
    return np.concatenate([w, [ANCHOR_W]])


def _weights_over_h(rng, H, k):
    """스텝마다 부드럽게 변하는 단위 가중치 ``(H, k+1)``.

    왜 필요한가 (실측)
        가중치를 모든 스텝에서 고정하고 스칼라 a[h] 만 곱하면 y[h] = a[h] * s 가
        되어, 목표값의 **모양** 이 입력과 무관한 무작위 파형이 된다. 입력이 정하는
        것은 진폭 하나뿐이라 잡음 옆에 사인파를 붙인 그림이 됐다. 스텝마다 다른
        조합을 쓰면 모양이 데이터에서 나온다. lagmix 가 원래 이 형태였고 그래서
        혼자 정상으로 보였다.
    """
    h = np.arange(H)[:, None]
    W = np.zeros((H, k + 1))
    for _ in range(2):
        P = rng.uniform(H / 4.0, H / 1.2, size=(1, k + 1))
        W = W + rng.uniform(0.5, 1.0, size=(1, k + 1)) * np.sin(
            2 * np.pi * h / P + rng.uniform(0, 2 * np.pi, size=(1, k + 1)))
    W = W + rng.normal(0, 0.6, size=(1, k + 1))       # 스텝 간 공통 성분
    W[:, -1] = np.abs(W[:, -1]) + ANCHOR_W            # 앵커는 부호를 유지한다
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)


def _modulation(rng, H):
    """평균 0, 표준편차 1 의 부드러운 변조.

    평균을 0 으로 두는 것이 중요하다. 양수로만 두었더니 y = a[h] * s 가 부호를
    바꾸지 못해 예측 구간이 0 을 가로지르지 않는 혹처럼 보였고, 입력과 이어지지
    않는 그림이 됐다. 부호가 바뀌어도 |E[h]| = |a[h]| |w| 이므로 행의 순서는
    그대로이고, 따라서 음성 대조의 성질은 깨지지 않는다.
    """
    h = np.arange(H)
    a = np.zeros(H)
    # 저주파만 넣으면 매끄러운 사인파가 되어, 잡음인 입력 옆에서 다른 종류의
    # 신호처럼 보인다. 짧은 주기를 함께 넣어 계열처럼 거칠게 만든다.
    for P_lo, P_hi, amp in ((H / 4.5, H / 1.3, 1.0), (H / 14.0, H / 5.0, 0.55)):
        for _ in range(2):
            P = rng.uniform(P_lo, P_hi)
            a = a + amp * rng.uniform(0.5, 1.0) * np.sin(
                2 * np.pi * h / P + rng.uniform(0, 2 * np.pi))
    return a / (a.std() + 1e-8)


def _spread_positions(rng, L, k, lo=0, hi=None):
    """서로 충분히 떨어진 k 개 좌표. 가까이 붙으면 자기상관 때문에 분산이 준다."""
    hi = L if hi is None else hi
    edges = np.linspace(lo, hi, k + 1)
    return np.array([int(rng.integers(int(edges[j]) , max(int(edges[j]) + 1, int(edges[j + 1]))))
                     for j in range(k)]).clip(0, L - 1)


def _finish(x, y, causal, cfg, meta):
    concept = np.full(causal.shape[0], CONCEPT_ID["trend"], dtype=np.int64)
    return x, y, causal, concept, meta


def _gen_sparsenull(rng, L, H, cfg):
    """★ 음성 대조 — 모든 스텝이 **같은 좌표를 같은 방식으로** 쓴다.

    E[h] = a[h] * w 이므로 행끼리 비례하고, 따라서 horizon 축에 담긴 정보가 없다.
    gain 이 0 근처로 나와야 계측이 정상이다.
    """
    k = int(cfg.extra.get("k", 4))
    x_clean, x = _sparse_background(rng, L, cfg)
    frng = _fixed_rng(cfg, L, H, "sparsenull")
    pos = np.append(_spread_positions(frng, L, k), L - 1)
    w = _with_anchor(frng, L, k)
    a = _modulation(frng, H)
    y = a * float(w @ x_clean[pos])
    causal = np.zeros((L, H), dtype=bool)
    causal[pos, :] = True
    return _finish(x, y, causal, cfg, {"pos": pos.tolist(), "k": k})


def _gen_sparsesplit(rng, L, H, cfg):
    """단기 스텝과 장기 스텝이 **서로 다른 좌표 집합** 을 쓴다."""
    k = int(cfg.extra.get("k", 4))
    x_clean, x = _sparse_background(rng, L, cfg)
    frng = _fixed_rng(cfg, L, H, "sparsesplit")
    near = np.append(_spread_positions(frng, L, k, lo=L // 2, hi=L - 2), L - 1)
    far = np.append(_spread_positions(frng, L, k, lo=0, hi=L // 2), L - 1)
    Wn, Wf = _weights_over_h(frng, H, k), _weights_over_h(frng, H, k)
    half = H // 2
    y = np.empty(H)
    y[:half] = Wn[:half] @ x_clean[near]
    y[half:] = Wf[half:] @ x_clean[far]
    causal = np.zeros((L, H), dtype=bool)
    causal[near, :half] = True
    causal[far, half:] = True
    return _finish(x, y, causal, cfg, {"near": near.tolist(), "far": far.tolist()})


def _gen_sparseband(rng, L, H, cfg):
    """예측 구간을 B 블록으로 나누고 블록마다 다른 좌표 집합을 쓴다.

    설계상 설명 행렬의 계수가 최소 B 다. multiband 의 희소판이다.
    """
    B = int(cfg.extra.get("n_band", 4))
    k = int(cfg.extra.get("k", 3))
    x_clean, x = _sparse_background(rng, L, cfg)
    frng = _fixed_rng(cfg, L, H, "sparseband")
    edges = np.linspace(0, H, B + 1).round().astype(int)
    bnds = np.linspace(0, L, B + 1).round().astype(int)
    y = np.empty(H)
    causal = np.zeros((L, H), dtype=bool)
    for b in range(B):
        h0, h1 = edges[b], edges[b + 1]
        if h1 <= h0:
            continue
        pos = np.append(_spread_positions(frng, L, k, lo=bnds[b], hi=bnds[b + 1]), L - 1)
        W = _weights_over_h(frng, H, k)
        y[h0:h1] = W[h0:h1] @ x_clean[pos]
        causal[pos, h0:h1] = True
    return _finish(x, y, causal, cfg, {"n_band": B, "k": k})


def _gen_sparseshift(rng, L, H, cfg):
    """좌표 집합이 스텝을 따라 **천천히 미끄러진다** — 대각선 구조."""
    k = int(cfg.extra.get("k", 3))
    span = int(cfg.extra.get("span", L // 2))
    x_clean, x = _sparse_background(rng, L, cfg)
    frng = _fixed_rng(cfg, L, H, "sparseshift")
    base = _spread_positions(frng, L, k, lo=L - span, hi=L - 2)
    W = _weights_over_h(frng, H, k)
    y = np.empty(H)
    causal = np.zeros((L, H), dtype=bool)
    for h in range(H):
        shift = int(round(span * h / max(H - 1, 1)))
        pos = np.append(np.clip(base - shift, 0, L - 1), L - 1)
        y[h] = float(W[h] @ x_clean[pos])
        causal[pos, h] = True
    return _finish(x, y, causal, cfg, {"k": k, "span": span})


GENERATORS: Dict[str, Callable] = {
    "sparsenull": _gen_sparsenull,
    "sparsesplit": _gen_sparsesplit,
    "sparseband": _gen_sparseband,
    "sparseshift": _gen_sparseshift,
    "multiperiod": _gen_multiperiod,
    "multifreq": _gen_multifreq,
    "multiband": _gen_multiband,
    "lowrank": _gen_lowrank,
    "plantrank": _gen_plantrank,
    "lagmix": _gen_lagmix,
    "recency": _gen_recency,
    "seasonal": _gen_seasonal,
    "trend": _gen_trend,
    "spike": _gen_spike,
    "horizon_split": _gen_horizon_split,
    "regime": _gen_regime,
    "mixed": _gen_mixed,
}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SynthDataset(Dataset):
    """정답 설명을 동반한 합성 forecasting 데이터셋.

    ``__getitem__`` 은 ``(x, y)`` 만 반환해 일반 학습 루프와 호환된다.
    정답 설명은 :meth:`ground_truth` 로 별도 조회한다.
    """

    def __init__(self, cfg: SynthConfig):
        self.cfg = cfg
        L, H, C = cfg.seq_len, cfg.pred_len, cfg.n_channels
        if cfg.name not in GENERATORS:
            raise KeyError(
                f"알 수 없는 생성기 '{cfg.name}'. 사용 가능: {sorted(GENERATORS)}")
        gen = GENERATORS[cfg.name]

        rng = np.random.default_rng(cfg.seed)
        X = np.empty((cfg.n_samples, L, C), dtype=np.float32)
        Y = np.empty((cfg.n_samples, H, C), dtype=np.float32)
        # causal/concept은 채널별로 다를 수 있으나 univariate 우선이므로 (N, L, H) 저장
        CA = np.empty((cfg.n_samples, L, H), dtype=bool)
        CO = np.empty((cfg.n_samples, L), dtype=np.int64)
        self.params: List[dict] = []

        for i in range(cfg.n_samples):
            per_ch = [gen(rng, L, H, cfg) for _ in range(C)]
            X[i] = np.stack([p[0] for p in per_ch], axis=-1)
            Y[i] = np.stack([p[1] for p in per_ch], axis=-1)
            CA[i] = per_ch[0][2]          # 채널 0 기준 (univariate에서 정확)
            CO[i] = per_ch[0][3]
            self.params.append(per_ch[0][4])

        self.x = torch.from_numpy(X)
        self.y = torch.from_numpy(Y)
        self.causal = torch.from_numpy(CA)
        self.concept = torch.from_numpy(CO)

    def __len__(self) -> int:
        return self.cfg.n_samples

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    def ground_truth(self, i):
        """샘플 i의 정답 설명.

        Returns:
            ``(causal[L, H] bool, concept[L] int, params dict)``
        """
        return self.causal[i], self.concept[i], self.params[i]

    # 편의 -----------------------------------------------------------------

    @property
    def causal_density(self) -> float:
        """전체 (t, h) 쌍 중 인과적인 비율 — 설명의 sparsity 상한 참고값."""
        return self.causal.float().mean().item()

    def summary(self) -> str:
        return (f"SynthDataset(name={self.cfg.name}, N={len(self)}, "
                f"L={self.cfg.seq_len}, H={self.cfg.pred_len}, "
                f"C={self.cfg.n_channels}, causal_density={self.causal_density:.4f})")


def make_dataset(
    name: str,
    n_samples: int = 4000,
    seq_len: int = 96,
    pred_len: int = 48,
    n_channels: int = 1,
    noise_std: float = 0.1,
    seed: int = 2024,
    **extra,
) -> SynthDataset:
    """생성기 이름으로 데이터셋을 만든다."""
    return SynthDataset(SynthConfig(
        name=name, n_samples=n_samples, seq_len=seq_len, pred_len=pred_len,
        n_channels=n_channels, noise_std=noise_std, seed=seed, extra=extra,
    ))
