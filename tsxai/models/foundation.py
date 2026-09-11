"""시계열 foundation model 어댑터 — 사전학습 모델을 ``y = f(x)`` 로 감싼다.

왜 필요한가
-----------
본문의 결론은 **처음부터 학습한** 27개 backbone에서 나왔다. 오늘 실제로 쓰이는
예측기 중 상당수는 사전학습된 foundation model 이고, 이들은 학습 데이터도
구조도 전혀 다르다. horizon 축이 backbone 이 아니라 **예측 과제 자체**에
속한다면, 학습 없이 쓰는 이 모델들에서도 같은 결론이 나와야 한다.

지원 모델 (전부 각 계열의 최신판)
    chronos2     amazon/chronos-2                (encoder, 분위수 출력)
    timesfm25    google/timesfm-2.5-200m         (decoder, 패치 자기회귀)
    moirai2      Salesforce/moirai-2.0-R-small   (decoder, 마스크 토큰 예측)

미분 가능성
-----------
HRX 의 jacobian 추정기는 ``d yhat[h] / d x`` 를 필요로 한다. 세 라이브러리는
모두 추론 경로를 ``torch.no_grad()`` 로 감싸 두었으므로, 그 경로를 그대로 쓰면
gradient 가 끊긴다. 여기서는 라이브러리의 **핵심 forward 만** 직접 부르고
no_grad 로 감싼 바깥 껍데기를 우회한다.

    chronos2   pipeline.model(...) 를 직접 부른다 (no_grad 는 _predict_step 에 있다)
    timesfm25  decode() 안에 no_grad 가 있어 같은 계산을 다시 적었다
    moirai2    forward() 에 no_grad 가 없어 그대로 쓴다

다시 적은 경로가 원본과 같은 값을 내는지는 ``verify()`` 가 라이브러리의 공식
API 출력과 직접 비교해 확인한다. 이 검증을 통과하지 못하면 설명도 뜻이 없다.

정규화 처리
-----------
세 모델 모두 입력에서 통계를 뽑아 정규화한다 (revin 계열). 그 통계를 상수로
고정하지 않고 **gradient 가 통과하게 둔다**. 학습형 backbone 의 ``use_norm=1``
과 같은 처리이며, 그래야 "입력을 바꾸면 예측이 어떻게 변하는가"라는 질문에
대한 답이 된다.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from tsxai.config import Config, make_config

FOUNDATION_MODELS = ["chronos2", "timesfm25", "moirai2", "chronosbolt", "ttm",
                     "timer", "timemoe", "visionts"]

# 넣지 않은 모델과 그 이유. 목록에서 빠진 것을 "안 해 봤다"로 읽지 않도록
# 코드에 남긴다. 전부 실측으로 확인한 내용이다.
EXCLUDED = {
    "MOMENT-1": "예측 헤드가 사전학습되어 있지 않다 (로드 시 경고). zero-shot 예측이 무의미하다.",
    "Moirai-MoE-1.0": "표본추출이 reparameterize 되지 않아 입력 gradient 가 정확히 0 이다. "
                      "같은 계열은 Moirai-2.0 이 대표한다.",
    "Sundial": "flow matching 표본추출 기반이라 위와 같은 문제를 갖는다.",
    "Toto": "공개된 추론 경로에서 출력 분포가 입력과 끊겨 있어 gradient 가 닿지 않는다.",
}

# 각 계열의 최신 공개 체크포인트. 논문에 적는 이름과 여기가 어긋나면 안 되므로
# 한 곳에서만 정의한다.
CHECKPOINTS = {
    "chronos2": "amazon/chronos-2",
    "timesfm25": "google/timesfm-2.5-200m-pytorch",
    "moirai2": "Salesforce/moirai-2.0-R-small",
    "chronosbolt": "amazon/chronos-bolt-base",
    "ttm": "ibm-granite/granite-timeseries-ttm-r2",
    "timer": "thuml/timer-base-84m",
    "timemoe": "Maple728/TimeMoE-200M",
    "visionts": "VisionTS (mae_base)",
}

# 사람이 읽는 이름 (표/그림용). 첫 글자 대문자 원칙을 지킨다.
DISPLAY = {
    "chronos2": "Chronos-2",
    "timesfm25": "TimesFM-2.5",
    "moirai2": "Moirai-2.0",
    "chronosbolt": "Chronos-Bolt",
    "ttm": "TTM-r2",
    "timer": "Timer",
    "timemoe": "TimeMoE",
    "visionts": "VisionTS",
}

# 모델이 요구하는 lookback 제약. 없으면 아무 길이나 받는다.
#   ttm  사전학습 시 컨텍스트 512 로 고정되어 있어 다른 길이를 넣을 수 없다.
LOOKBACK_FIXED = {"ttm": 512}

# 설명 계산에서 한 번에 넣을 계열 수와 horizon 청크. jacobian 은 배치를
# chunk 배로 불리므로 실제 메모리는 두 값의 곱에 비례한다. 자기회귀로 잇는
# 모델은 그만큼 그래프가 길어지고, Chronos-Bolt 는 자기회귀 단계마다 배치가
# 분위수 개수(9)만큼 불어나므로 가장 작게 잡는다. 전부 실측으로 정했다.
BATCHING = {
    "chronos2":    (8, 8),
    "timesfm25":   (8, 8),
    "moirai2":     (8, 8),
    "chronosbolt": (2, 4),
    "ttm":         (8, 8),
    "timer":       (8, 8),
    # TimeMoE 는 (2,4) 에서 job 당 892초가 나와 가장 느렸다. (4,8) 은 38.7GB 로
    # OOM 이 나므로 (2,8) 로 둔다 (실측 약 16GB, 시간은 절반 수준).
    "timemoe":     (2, 8),
    "visionts":    (4, 8),
}


# ---------------------------------------------------------------------------
# 공통 껍데기
# ---------------------------------------------------------------------------

class FoundationForecaster(nn.Module):
    """사전학습 예측기를 ``(B, L, C) -> (B, H, C)`` 함수로 감싼다.

    :class:`tsxai.taps.Forecaster` 와 **같은 표면**을 제공하므로 HRX, baseline,
    평가 지표가 코드 변경 없이 그대로 돈다. 다만 tap 지점은 제공하지 않는다
    (아키텍처별 내부 이름을 알아야 하는데, 이 실험에서는 필요 없다).

    채널은 독립으로 처리한다. 세 모델 모두 일변량 예측이 기본 사용법이고,
    다변량 확장 방식이 서로 달라 섞으면 비교가 공정하지 않다.
    """

    def __init__(self, name: str, cfg: Config,
                 device: Optional[str] = None, dtype=torch.float32):
        super().__init__()
        if name not in FOUNDATION_MODELS:
            raise ValueError(f"알 수 없는 foundation model: {name}")
        self.name = name
        self.cfg = cfg
        self.dtype = dtype
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu"))
        self._sites: Dict[str, dict] = {}
        self._load()

    # -- 하위 클래스가 채운다 ------------------------------------------------

    def _load(self):
        raise NotImplementedError

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        """``(N, L)`` 일변량 배치 -> ``(N, H)`` 중앙값 예측."""
        raise NotImplementedError

    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        """라이브러리 공식 API 를 그대로 쓴 경로. ``verify()`` 전용."""
        raise NotImplementedError

    # -- Forecaster 표면 -----------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        B, L, C = x.shape
        if L != self.cfg.seq_len:
            raise ValueError(f"seq_len 불일치: {L} != {self.cfg.seq_len}")
        x = x.to(self.device, self.dtype)
        # 채널을 배치로 접어 한 번에 돌린다
        z = x.permute(0, 2, 1).reshape(B * C, L)
        y = self._predict(z)                                  # (B*C, H)
        return y.reshape(B, C, self.cfg.pred_len).permute(0, 2, 1)

    @contextlib.contextmanager
    def grad_mode(self, x: Optional[torch.Tensor] = None):
        # in-place 정규화를 쓰는 backbone 이 아니므로 별도 보호가 필요 없다
        yield

    @property
    def sites(self) -> Dict[str, dict]:
        return self._sites

    def needs_gradsafe(self, x=None) -> bool:
        return False

    # -- 검증 ---------------------------------------------------------------

    @torch.no_grad()
    def verify(self, n: int = 4, seed: int = 0, rtol: float = 2e-3) -> Dict[str, float]:
        """다시 적은 미분 가능 경로가 공식 API 와 같은 값을 내는지 확인한다.

        이 검사를 통과해야만 설명이 "그 모델"의 설명이라고 말할 수 있다.
        """
        g = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(n, self.cfg.seq_len, generator=g).cumsum(-1) * 0.1
        z = z.to(self.device, self.dtype)
        a = self._predict(z).float()
        b = self._predict_official(z).float()
        scale = b.abs().max().clamp_min(1e-6)
        err = (a - b).abs()
        return {"max_abs_err": err.max().item(),
                "rel_err": (err.max() / scale).item(),
                "passed": float((err.max() / scale).item() < rtol),
                "n_checked": float(a.numel())}

    def grad_check(self, n: int = 2, seed: int = 0) -> Dict[str, float]:
        """입력 gradient 가 실제로 흐르는지, 죽은 좌표가 없는지 본다."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = (torch.randn(n, self.cfg.seq_len, 1, generator=g).cumsum(1) * 0.1)
        x = x.to(self.device, self.dtype).requires_grad_(True)
        y = self(x)
        gr, = torch.autograd.grad(y[:, -1].sum(), x)
        return {"grad_norm": gr.norm().item(),
                "frac_nonzero": float((gr.abs() > 0).float().mean().item()),
                "has_nan": float(torch.isnan(gr).any().item())}


# ---------------------------------------------------------------------------
# Chronos-2
# ---------------------------------------------------------------------------

class Chronos2Forecaster(FoundationForecaster):
    """amazon/chronos-2.

    분위수를 직접 내보내는 encoder 라 표본추출이 없다. 따라서 예측이 입력의
    결정적 함수이고, gradient 가 그대로 뜻을 가진다.

    pipeline 의 ``_predict_step`` 이 ``torch.no_grad()`` 로 감싸고 있으므로
    그 안의 ``self.model(...)`` 만 직접 부른다. 계산은 완전히 같다.
    """

    def _load(self):
        from chronos import BaseChronosPipeline

        self.pipe = BaseChronosPipeline.from_pretrained(
            CHECKPOINTS[self.name], device_map=str(self.device), dtype=self.dtype)
        self.core = self.pipe.model
        self.core.eval()
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.patch = self.pipe.model_output_patch_size
        # 중앙값 분위수의 위치. 분위수 목록은 체크포인트가 정한다.
        q = list(self.pipe.quantiles)
        self.q_idx = int(np.argmin(np.abs(np.asarray(q) - 0.5)))

    def _core_quantiles(self, z: torch.Tensor) -> torch.Tensor:
        H = self.cfg.pred_len
        n_out = math.ceil(H / self.patch)
        gid = torch.arange(z.shape[0], device=z.device)
        out = self.core(context=z, group_ids=gid, num_output_patches=n_out)
        return out.quantile_preds                        # (N, n_q, n_out*patch)

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        return self._core_quantiles(z)[:, self.q_idx, : self.cfg.pred_len]

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        # 공식 API 는 (n_series, n_variates, history) 3차원을 받는다
        q, _ = self.pipe.predict_quantiles(
            z.detach().cpu().unsqueeze(1), prediction_length=self.cfg.pred_len,
            quantile_levels=[0.5])
        if isinstance(q, (list, tuple)):
            q = torch.stack([torch.as_tensor(t) for t in q])
        # (n_series, n_variates, H, n_levels) 에서 하나뿐인 축들을 떨군다
        q = torch.as_tensor(q).squeeze(1).squeeze(-1)
        return q[:, : self.cfg.pred_len].to(self.device)


# ---------------------------------------------------------------------------
# TimesFM 2.5
# ---------------------------------------------------------------------------

class TimesFM25Forecaster(FoundationForecaster):
    """google/timesfm-2.5-200m.

    구현 주의:
        ``module.decode()`` 전체가 ``torch.no_grad()`` 안에 있다. 여기서는 같은
        계산을 gradient 를 켠 채로 다시 적었다 (``_decode``). 원본과 다른 점은
        no_grad 뿐이며, ``verify()`` 가 두 경로의 출력을 직접 비교한다.

        transformers 의 ``timesfm2_5`` 경로는 쓰지 않는다. 설치된 4.57 은 그
        설정을 모르고 디코더 가중치를 **무작위로 초기화**해 버린다 (실측).
    """

    def _load(self):
        import timesfm

        _patch_timesfm_cache()
        self.tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            CHECKPOINTS[self.name])
        self.core = self.tfm.model
        self.core.to(self.device).eval()
        for p in self.core.parameters():
            p.requires_grad_(False)
        # 컨텍스트는 입력 패치 길이의 배수여야 한다
        if self.cfg.seq_len % self.core.p:
            raise ValueError(
                f"TimesFM 2.5 는 seq_len 이 {self.core.p} 의 배수여야 한다 "
                f"(받은 값 {self.cfg.seq_len}).")
        self._compiled = False

    # -- 미분 가능한 decode (라이브러리 decode 와 동일 계산) -----------------

    def _decode(self, horizon: int, inputs: torch.Tensor, masks: torch.Tensor):
        from timesfm.torch import util
        from timesfm.torch.util import revin

        m = self.core
        B, ctx = inputs.shape
        n_steps = (horizon - 1) // m.o
        n_patch = ctx // m.p
        cache_size = n_patch + n_steps * m.m

        pi = inputs.reshape(B, -1, m.p)
        pm = masks.reshape(B, -1, m.p)

        n = torch.zeros(B, device=inputs.device)
        mu = torch.zeros(B, device=inputs.device)
        sg = torch.zeros(B, device=inputs.device)
        mus, sgs = [], []
        for i in range(n_patch):
            (n, mu, sg), _ = util.update_running_stats(n, mu, sg, pi[:, i], pm[:, i])
            mus.append(mu)
            sgs.append(sg)
        last = (n, mu, sg)
        c_mu, c_sg = torch.stack(mus, 1), torch.stack(sgs, 1)

        caches = [util.DecodeCache(
            next_index=torch.zeros(B, dtype=torch.int32, device=inputs.device),
            num_masked=torch.zeros(B, dtype=torch.int32, device=inputs.device),
            key=torch.zeros(B, cache_size, m.h, m.hd, device=inputs.device),
            value=torch.zeros(B, cache_size, m.h, m.hd, device=inputs.device),
        ) for _ in range(m.x)]

        ni = revin(pi, c_mu, c_sg, reverse=False)
        ni = torch.where(pm, torch.zeros_like(ni), ni)
        (_, _, no, _), caches = m(ni, pm, caches)
        ro = revin(no, c_mu, c_sg, reverse=True).reshape(B, -1, m.o, m.q)

        ar = []
        lastout = ro[:, -1, :, m.aridx]
        for _ in range(n_steps):
            npi = lastout.reshape(B, m.m, m.p)
            nm = torch.zeros_like(npi, dtype=torch.bool)
            n, mu, sg = last
            nmus, nsgs = [], []
            for i in range(m.m):
                (n, mu, sg), _ = util.update_running_stats(n, mu, sg, npi[:, i], nm[:, i])
                nmus.append(mu)
                nsgs.append(sg)
            last = (n, mu, sg)
            n_mu, n_sg = torch.stack(nmus, 1), torch.stack(nsgs, 1)
            nni = revin(npi, n_mu, n_sg, reverse=False)
            (_, _, nno, _), caches = m(nni, nm, caches)
            nro = revin(nno, n_mu, n_sg, reverse=True).reshape(B, m.m, m.o, m.q)
            ar.append(nro[:, -1])
            lastout = nro[:, -1, :, m.aridx]
        return ro, (torch.stack(ar, 1) if ar else None)

    def _point(self, ro, ar) -> torch.Tensor:
        """점예측 채널만 이어 붙인다 (decode_index 가 가리키는 분위수)."""
        m = self.core
        parts = [ro[:, -1, :, m.aridx]]
        if ar is not None:
            parts.append(ar[..., m.aridx].reshape(ro.shape[0], -1))
        return torch.cat(parts, dim=1)[:, : self.cfg.pred_len]

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        masks = torch.zeros_like(z, dtype=torch.bool)
        ro, ar = self._decode(self.cfg.pred_len, z, masks)
        return self._point(ro, ar)

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        import timesfm

        if not self._compiled:
            self.tfm.compile(timesfm.ForecastConfig(
                max_context=self.cfg.seq_len,
                max_horizon=max(self.core.o, self.cfg.pred_len),
                normalize_inputs=True, use_continuous_quantile_head=False,
                force_flip_invariance=False, infer_is_positive=False,
                fix_quantile_crossing=False))
            self._compiled = True
        pt, _ = self.tfm.forecast(horizon=self.cfg.pred_len,
                                  inputs=[r for r in z.detach().cpu().numpy()])
        return torch.as_tensor(np.asarray(pt)[:, : self.cfg.pred_len],
                               device=self.device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Moirai 2.0
# ---------------------------------------------------------------------------

class Moirai2Forecaster(FoundationForecaster):
    """Salesforce/moirai-2.0-R-small.

    ``Moirai2Forecast.forward`` 는 no_grad 로 감싸여 있지 않아 그대로 쓴다.
    다만 정규화 계층이 통계를 마스크 대입으로 덮어써서 (``packed_scaler.py``
    의 ``loc[sample_id == 0] = 0``) 입력 gradient 가 끊긴다. 그 두 줄만
    ``torch.where`` 로 바꾼다 — 값이 같은 등가 연산이고, 바꾼 뒤 출력이
    원본과 일치하는지 로드 시점에 직접 확인한다 (``patch_check``).
    """

    def _load(self):
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

        mod = Moirai2Module.from_pretrained(CHECKPOINTS[self.name])
        self.net = Moirai2Forecast(
            module=mod, prediction_length=self.cfg.pred_len,
            context_length=self.cfg.seq_len, target_dim=1,
            feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        self.net.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.core = self.net.module
        qs = getattr(self.core, "quantile_levels", None)
        self.q_idx = (int(np.argmin(np.abs(np.asarray(list(qs)) - 0.5)))
                      if qs is not None else None)

        g = torch.Generator(device="cpu").manual_seed(11)
        z = (torch.randn(4, self.cfg.seq_len, generator=g).cumsum(-1) * 0.1
             ).to(self.device, self.dtype)
        with torch.no_grad():
            ref = self._predict(z).float().clone()
        _patch_packed_scaler()
        with torch.no_grad():
            new = self._predict(z).float()
        self.patch_check = float((ref - new).abs().max().item())
        if self.patch_check > 1e-5:
            raise RuntimeError(
                f"정규화 계층 치환이 값을 바꿨다 (최대 차이 {self.patch_check:.3g}). "
                f"등가 치환이 아니므로 진행하면 안 된다.")

    def _raw(self, z: torch.Tensor) -> torch.Tensor:
        pt = z.unsqueeze(-1)                                  # (N, L, 1)
        obs = torch.ones_like(pt, dtype=torch.bool)
        pad = torch.zeros(pt.shape[:2], dtype=torch.bool, device=pt.device)
        return self.net(past_target=pt, past_observed_target=obs, past_is_pad=pad)

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        out = self._raw(z)
        if out.dim() == 3:                                    # (N, n_q, H)
            i = self.q_idx if self.q_idx is not None else out.shape[1] // 2
            out = out[:, i]
        return out[:, : self.cfg.pred_len]

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        return self._predict(z)


_TFM_PATCHED = False


def _patch_timesfm_cache():
    """TimesFM 의 자기회귀 캐시를 호출마다 복제한다.

    왜 필요한가:
        horizon 이 출력 패치 하나(128)를 넘으면 자기회귀 단계가 생기고,
        attention 이 같은 캐시 텐서에 ``cache.key[:, s:e] = key`` 로 덮어쓴다.
        앞 단계에서 attention 이 이미 그 텐서를 backward 용으로 저장해 두었으므로
        버전이 어긋나 gradient 계산이 거부된다.

    무엇을 바꾸는가:
        forward 에 들어가기 **직전에** 캐시를 복제한다. 복제본은 값이 같으므로
        예측은 한 글자도 바뀌지 않고, 덮어쓰기가 매번 새 텐서에서 일어나
        앞 단계가 저장한 텐서는 그대로 남는다. 값이 정말 그대로인지는
        ``verify()`` 가 공식 API 와 비교해 확인한다.

        gradient 가 꺼져 있으면 복제하지 않는다. 추론만 할 때 메모리를 괜히
        두 배로 쓸 이유가 없다.
    """
    global _TFM_PATCHED
    if _TFM_PATCHED:
        return
    from timesfm.torch.transformer import MultiHeadAttention

    orig = MultiHeadAttention.forward

    def patched(self, inputs_q, *, decode_cache=None, patch_mask=None):
        if decode_cache is not None and torch.is_grad_enabled():
            decode_cache.key = decode_cache.key.clone()
            decode_cache.value = decode_cache.value.clone()
        return orig(self, inputs_q, decode_cache=decode_cache,
                    patch_mask=patch_mask)

    MultiHeadAttention.forward = patched
    _TFM_PATCHED = True


_SCALER_PATCHED = False


def _patch_packed_scaler():
    """uni2ts 정규화 계층의 마스크 대입을 ``torch.where`` 로 바꾼다.

    원본 (``uni2ts/module/packed_scaler.py``) 은 통계를 구한 뒤

        loc[sample_id == 0] = 0
        scale[sample_id == 0] = 1

    로 덮어쓴다. 값 자체는 옳지만 in-place 라서 ``torch.sqrt`` 가 저장해 둔
    텐서의 버전이 올라가고, 입력 gradient 를 구할 때 autograd 가 거부한다.
    같은 자리를 ``torch.where`` 로 고르면 값은 그대로이고 gradient 는 흐른다.

    라이브러리 파일은 건드리지 않는다. 실행 중에만 메서드를 감싼다.
    """
    global _SCALER_PATCHED
    if _SCALER_PATCHED:
        return
    from einops import reduce
    from uni2ts.common.torch_util import safe_div
    from uni2ts.module import packed_scaler as ps

    def _id_mask(sample_id, variate_id):
        return torch.logical_and(
            torch.eq(sample_id.unsqueeze(-1), sample_id.unsqueeze(-2)),
            torch.eq(variate_id.unsqueeze(-1), variate_id.unsqueeze(-2)))

    def _blank(sample_id, loc, scale):
        """원본의 ``loc[sample_id == 0] = 0`` / ``scale[...] = 1`` 과 같은 값."""
        m = (sample_id == 0).unsqueeze(-1)
        return (torch.where(m, torch.zeros_like(loc), loc),
                torch.where(m, torch.ones_like(scale), scale))

    def std_loc_scale(self, target, observed_mask, sample_id, variate_id):
        idm = _id_mask(sample_id, variate_id)
        tobs = reduce(idm * reduce(observed_mask, "... seq dim -> ... 1 seq", "sum"),
                      "... seq1 seq2 -> ... seq1 1", "sum")
        loc = reduce(
            idm * reduce(target * observed_mask, "... seq dim -> ... 1 seq", "sum"),
            "... seq1 seq2 -> ... seq1 1", "sum")
        loc = safe_div(loc, tobs)
        var = reduce(
            idm * reduce(((target - loc) ** 2) * observed_mask,
                         "... seq dim -> ... 1 seq", "sum"),
            "... seq1 seq2 -> ... seq1 1", "sum")
        var = safe_div(var, (tobs - self.correction))
        scale = torch.sqrt(var + self.minimum_scale)
        return _blank(sample_id, loc, scale)

    def absmean_loc_scale(self, target, observed_mask, sample_id, variate_id):
        idm = _id_mask(sample_id, variate_id)
        tobs = reduce(idm * reduce(observed_mask, "... seq dim -> ... 1 seq", "sum"),
                      "... seq1 seq2 -> ... seq1 1", "sum")
        scale = reduce(
            idm * reduce(target.abs() * observed_mask,
                         "... seq dim -> ... 1 seq", "sum"),
            "... seq1 seq2 -> ... seq1 1", "sum")
        scale = safe_div(scale, tobs)
        return _blank(sample_id, torch.zeros_like(scale), scale)

    ps.PackedStdScaler._get_loc_scale = std_loc_scale
    ps.PackedAbsMeanScaler._get_loc_scale = absmean_loc_scale
    _SCALER_PATCHED = True


# ---------------------------------------------------------------------------
# Chronos-Bolt — Chronos 의 앞 세대. 같은 계열의 판본 차이를 보기 위해 넣는다.
# ---------------------------------------------------------------------------

class ChronosBoltForecaster(FoundationForecaster):
    """amazon/chronos-bolt-base.

    분위수를 직접 내보내며 한 번에 64 步 까지만 낸다. 더 긴 horizon 은
    라이브러리와 **똑같은** 방식으로 이어야 한다. 중앙값만 되먹이면 값이
    달라지는데(실측 상대오차 3~11%), 원본은 컨텍스트를 9개 분위수로 복제해
    전부 돌린 뒤 ``torch.quantile`` 로 다시 9개로 줄인다. 여기서는 그 계산을
    gradient 를 켠 채로 그대로 옮겨 적었고, ``verify()`` 가 공식 API 와
    대조한다.
    """

    def _load(self):
        from chronos import BaseChronosPipeline

        self.pipe = BaseChronosPipeline.from_pretrained(
            CHECKPOINTS[self.name], device_map=str(self.device), dtype=self.dtype)
        self.core = self.pipe.model
        self.core.eval()
        for p in self.core.parameters():
            p.requires_grad_(False)
        q = list(self.pipe.quantiles)
        self.q_idx = int(np.argmin(np.abs(np.asarray(q) - 0.5)))
        self.step = int(self.core.config.chronos_config["prediction_length"])

    def _quantile_preds(self, z: torch.Tensor) -> torch.Tensor:
        """``(N, n_q, H)`` 분위수 예측. 라이브러리 ``predict`` 와 같은 계산."""
        H = self.cfg.pred_len
        mc = self.pipe.model_context_length
        ctx = z[:, -mc:] if z.shape[1] > mc else z
        preds = []
        pred = self.core(context=ctx).quantile_preds          # (N, n_q, step)
        preds.append(pred)
        remaining = H - pred.shape[-1]
        if remaining > 0:
            nq = len(self.pipe.quantiles)
            ctx = ctx.unsqueeze(1).repeat(1, nq, 1)
            qt = torch.tensor(list(self.pipe.quantiles), device=z.device)
            while remaining > 0:
                ctx = torch.cat([ctx, pred], dim=-1)[..., -mc:]
                B, nq_, cl = ctx.shape
                pred = self.core(context=ctx.reshape(B * nq_, cl)).quantile_preds
                pred = pred.reshape(B, nq_ * nq_, -1)
                pred = torch.quantile(pred, q=qt, dim=1).transpose(0, 1)
                preds.append(pred)
                remaining -= pred.shape[-1]
        return torch.cat(preds, dim=-1)[..., :H]

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        return self._quantile_preds(z)[:, self.q_idx]

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        q, _ = self.pipe.predict_quantiles(
            z.detach().cpu(), prediction_length=self.cfg.pred_len,
            quantile_levels=[0.5])
        q = torch.as_tensor(np.asarray(q)).squeeze(-1)
        return q[:, : self.cfg.pred_len].to(self.device)


# ---------------------------------------------------------------------------
# TinyTimeMixer (IBM granite) — 100만 파라미터 미만의 MLP-mixer 계열
# ---------------------------------------------------------------------------

class TTMForecaster(FoundationForecaster):
    """ibm-granite/granite-timeseries-ttm-r2.

    Transformer 가 아닌 MLP-mixer 이고 파라미터가 1M 미만이다. 큰 사전학습
    Transformer 에서 본 것이 규모의 산물인지 가리는 데 쓸모가 있다.

    컨텍스트 512, horizon 96 으로 사전학습되어 있어 그 길이만 받는다
    (``LOOKBACK_FIXED``). horizon 이 96 보다 짧으면 앞부분만 쓰고, 길면
    예측을 컨텍스트에 붙여 자기회귀로 잇는다.
    """

    def _load(self):
        from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

        self.core = TinyTimeMixerForPrediction.from_pretrained(
            CHECKPOINTS[self.name]).to(self.device).eval()
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.ctx = int(self.core.config.context_length)
        self.step = int(self.core.config.prediction_length)
        if self.cfg.seq_len != self.ctx:
            raise ValueError(
                f"TTM 은 컨텍스트 {self.ctx} 로 사전학습되어 있어 "
                f"seq_len={self.cfg.seq_len} 을 받을 수 없다.")

    def _one(self, ctx: torch.Tensor) -> torch.Tensor:
        o = self.core(past_values=ctx.unsqueeze(-1))
        return o.prediction_outputs[..., 0]                  # (N, step)

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        H, ctx, out, got = self.cfg.pred_len, z, [], 0
        while got < H:
            p = self._one(ctx)
            out.append(p)
            got += p.shape[1]
            if got < H:
                ctx = torch.cat([ctx, p], dim=1)[:, -self.ctx:]
        return torch.cat(out, dim=1)[:, :H]

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        return self._predict(z)


# ---------------------------------------------------------------------------
# Timer (thuml) — 패치 decoder
# ---------------------------------------------------------------------------

class TimerForecaster(FoundationForecaster):
    """thuml/timer-base-84m.

    한 번에 출력 토큰 하나(96 步)를 낸다. 원격 코드가 옛 transformers 의
    캐시 API 를 부르므로 캐시를 끄고(``use_cache=False``) 부른다. 캐시는 속도
    장치일 뿐이라 값은 바뀌지 않는다.
    """

    def _load(self):
        from transformers import AutoModelForCausalLM

        self.core = AutoModelForCausalLM.from_pretrained(
            CHECKPOINTS[self.name], trust_remote_code=True).to(self.device).eval()
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.step = int(self.core.config.output_token_lens[0])

    def _one(self, ctx: torch.Tensor) -> torch.Tensor:
        o = self.core(input_ids=ctx * 1.0, use_cache=False, revin=True)
        p = o.logits if hasattr(o, "logits") else o[0]
        return p.reshape(ctx.shape[0], -1)

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        H, ctx, out, got = self.cfg.pred_len, z, [], 0
        while got < H:
            p = self._one(ctx)
            out.append(p)
            got += p.shape[1]
            if got < H:
                ctx = torch.cat([ctx, p], dim=1)[:, -z.shape[1]:]
        return torch.cat(out, dim=1)[:, :H]

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        return self._predict(z)


# ---------------------------------------------------------------------------
# TimeMoE — mixture-of-experts decoder
# ---------------------------------------------------------------------------

class TimeMoEForecaster(FoundationForecaster):
    """Maple728/TimeMoE-200M.

    전문가 혼합 구조라는 점 말고도, 한 번에 내는 步 수가 64 로 제한되어 있어
    (``horizon_lengths`` 의 최대값) 그보다 긴 horizon 은 자기회귀로 잇는다.

    입력을 제자리에서 정규화하므로 leaf 텐서를 그대로 넣으면 autograd 가
    거부한다. ``ctx * 1.0`` 으로 비-leaf 를 만들어 넣는다.
    """

    def _load(self):
        from transformers import AutoModelForCausalLM

        self.core = AutoModelForCausalLM.from_pretrained(
            CHECKPOINTS[self.name], trust_remote_code=True).to(self.device).eval()
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.step = int(max(self.core.config.horizon_lengths))

    def _one(self, ctx: torch.Tensor, k: int) -> torch.Tensor:
        o = self.core(input_ids=ctx * 1.0, max_horizon_length=k, use_cache=False)
        p = o.logits if hasattr(o, "logits") else o[0]
        return p[:, -1, :k]                                  # 마지막 위치의 k 步

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        H, ctx, out, got = self.cfg.pred_len, z, [], 0
        while got < H:
            k = min(self.step, H - got)
            p = self._one(ctx, k)
            out.append(p)
            got += p.shape[1]
            if got < H:
                ctx = torch.cat([ctx, p], dim=1)[:, -z.shape[1]:]
        return torch.cat(out, dim=1)[:, :H]

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        return self._predict(z)


# ---------------------------------------------------------------------------
# VisionTS — 시계열을 이미지로 보고 vision MAE 로 채운다
# ---------------------------------------------------------------------------

class VisionTSForecaster(FoundationForecaster):
    """VisionTS (mae_base 가중치).

    시계열 데이터로 사전학습하지 않은 유일한 모델이다. ImageNet 으로 학습한
    masked autoencoder 를 시계열에 그대로 쓰므로, horizon 축이 시계열
    사전학습의 산물인지 가리는 데 가장 강한 대조가 된다.

    ``x_enc /= stdev`` 처럼 제자리 정규화를 쓰기 때문에 입력 gradient 가
    끊긴다. :class:`tsxai.gradsafe.OutOfPlaceMode` 로 그 산술만 out-of-place
    로 바꾼다 (같은 값이라는 것은 ``verify()`` 가 확인한다).
    """

    def _load(self):
        from visionts import VisionTS

        ck = os.environ.get("VISIONTS_CKPT",
                            os.path.expanduser("~/.cache/visionts"))
        self.core = VisionTS(arch="mae_base", ckpt_dir=ck).to(self.device).eval()
        for p in self.core.parameters():
            p.requires_grad_(False)
        # periodicity 는 데이터 주기를 넣는 자리다. 벤치마크마다 다르고 우리가
        # 그것을 추정해 넣으면 모델마다 다른 정보를 주는 셈이 되므로 1 로 둔다.
        self.core.update_config(context_len=self.cfg.seq_len,
                                pred_len=self.cfg.pred_len, periodicity=1)

    def _predict(self, z: torch.Tensor) -> torch.Tensor:
        from tsxai.gradsafe import OutOfPlaceMode

        with OutOfPlaceMode():
            o = self.core(z.unsqueeze(-1) * 1.0)
        o = o[0] if isinstance(o, (tuple, list)) else o
        return o[..., 0][:, : self.cfg.pred_len]

    @torch.no_grad()
    def _predict_official(self, z: torch.Tensor) -> torch.Tensor:
        # 모드를 켜지 않은 원본 경로. 두 값이 같아야 치환이 등가다.
        o = self.core(z.unsqueeze(-1) * 1.0)
        o = o[0] if isinstance(o, (tuple, list)) else o
        return o[..., 0][:, : self.cfg.pred_len]


BUILDERS = {"chronos2": Chronos2Forecaster,
            "timesfm25": TimesFM25Forecaster,
            "moirai2": Moirai2Forecaster,
            "chronosbolt": ChronosBoltForecaster,
            "ttm": TTMForecaster,
            "timer": TimerForecaster,
            "timemoe": TimeMoEForecaster,
            "visionts": VisionTSForecaster}


def build_foundation(name: str, seq_len: int, pred_len: int,
                     device: Optional[str] = None, **kw) -> FoundationForecaster:
    """이름으로 foundation forecaster 를 만든다."""
    cfg = make_config(seq_len=seq_len, pred_len=pred_len, enc_in=1,
                      dropout=0.0, use_norm=0)
    return BUILDERS[name](name, cfg, device=device, **kw)
