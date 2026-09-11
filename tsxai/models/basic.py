"""대표 기본 아키텍처 3종 — Linear / CNN / Transformer.

설계 원칙 (해석성 연구용):
  * **투명성 우선.** 트릭(패치, 역전치, 분해)을 넣지 않는다. 최신 모델의 성질이
    아키텍처 계열 때문인지 그 모델 고유의 트릭 때문인지 구분할 기준선이 필요하다.
  * **channel-independent.** 각 채널을 독립적으로 처리한다(공유 가중치).
    입력 시점 t와 채널 c의 기여를 혼동하지 않기 위함이며,
    TSR(NeurIPS'20)이 지적한 time-feature conflation을 구조적으로 피한다.
  * **명시적 hidden 축.** CNN/Transformer는 뉴런(feature) 축이 분명해야
    model-side 설명(TRACE의 f 축)을 정의할 수 있다.
  * **정규화는 out-of-place.** in-place 정규화는 입력에 대한 gradient를 깨뜨린다
    (TSLib 여러 모델의 실제 문제). 여기서는 처음부터 피한다.

세 모델 모두 동일한 계약:
    forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None) -> (B, pred_len, c_out)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 공통: instance normalization (RevIN 스타일, out-of-place)
# ---------------------------------------------------------------------------

class InstanceNorm(nn.Module):
    """채널별 평균/표준편차로 정규화하고, 예측을 역변환한다.

    ``use_norm=0``이면 항등 함수가 된다.
    통계량은 detach하지 않는다 — gradient가 정규화 경로로도 흐르는 것이
    "입력이 예측에 미치는 총 효과"의 정의에 맞다.
    """

    def __init__(self, enabled: bool = True, eps: float = 1e-5):
        super().__init__()
        self.enabled = enabled
        self.eps = eps

    def forward(self, x):
        """x: (B, L, C) -> (x_norm, stats)"""
        if not self.enabled:
            return x, None
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        return (x - mean) / std, (mean, std)

    def inverse(self, y, stats):
        """y: (B, H, C)"""
        if stats is None:
            return y
        mean, std = stats
        return y * std + mean


class _Base(nn.Module):
    """TSLib 호환 forward 래퍼."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out
        self.norm = InstanceNorm(bool(getattr(configs, "use_norm", 1)))

    def forecast(self, x_enc):  # pragma: no cover - 서브클래스가 구현
        raise NotImplementedError

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        out = self.forecast(x_enc)
        return out[:, -self.pred_len:, :]


# ---------------------------------------------------------------------------
# 1) Linear
# ---------------------------------------------------------------------------

class BasicLinear(_Base):
    """가장 단순한 forecaster: 채널 공유 선형 사상 ``R^L -> R^H``.

    설명 관점에서 특별한 이유:
        정규화를 끄면(``use_norm=0``) 이 모델은 **정확히 선형**이며
        ``proj.weight`` 가 곧 (H, L) horizon-resolved 설명 행렬이다.
        → HRX(IDEA-2) 공리 A1의 **closed-form ground truth**.
    """

    def __init__(self, configs):
        super().__init__(configs)
        self.proj = nn.Linear(self.seq_len, self.pred_len)
        # DLinear와 동일한 초기화 (평균 필터) — 학습 안정성
        with torch.no_grad():
            self.proj.weight.fill_(1.0 / self.seq_len)
            self.proj.bias.zero_()

    def forecast(self, x_enc):
        z, stats = self.norm(x_enc)              # (B, L, C)
        z = self.proj(z.transpose(1, 2))         # (B, C, H)
        y = z.transpose(1, 2)                    # (B, H, C)
        return self.norm.inverse(y, stats)

    # -- HRX 정답 --------------------------------------------------------
    @torch.no_grad()
    def true_weight(self) -> torch.Tensor:
        """정규화가 꺼져 있을 때의 정확한 (H, L) 설명 행렬."""
        return self.proj.weight.detach().clone()


# ---------------------------------------------------------------------------
# 2) CNN — dilated causal TCN
# ---------------------------------------------------------------------------

class _TCNBlock(nn.Module):
    """causal dilated conv + GELU + residual. 뉴런 축은 channel 축(dim=1)."""

    def __init__(self, d_model, kernel_size, dilation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, dilation=dilation)
        self.activation = F.gelu          # registry.promote_activations 대상
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(d_model)

    def forward(self, x):                  # (B, d_model, L)
        h = F.pad(x, (self.pad, 0))        # 왼쪽만 패딩 → causal
        h = self.conv(h)
        h = self.activation(h)             # ← FFN post-activation tap 지점
        h = self.dropout(h)
        return self.norm(x + h)


class BasicCNN(_Base):
    """Dilated causal TCN forecaster.

    구조: 채널별 1×1 lift -> [causal dilated conv block] × e_layers -> flatten head

    설명 관점:
        각 block의 post-activation이 (B, d_model, L) 이므로
        **뉴런(d_model) × 시점(L)** 이 모두 노출된다.
        수용영역(receptive field)이 dilation으로 정확히 계산 가능해
        ``alpha(t, f)`` 의 **해석적 정답**을 얻을 수 있다 (TRACE 검증용).
    """

    def __init__(self, configs):
        super().__init__(configs)
        d_model = configs.d_model
        n_layers = configs.e_layers
        k = getattr(configs, "cnn_kernel_size", 3)
        dropout = configs.dropout

        self.lift = nn.Conv1d(1, d_model, kernel_size=1)   # 채널 독립 (C를 배치로)
        self.blocks = nn.ModuleList([
            _TCNBlock(d_model, k, dilation=2 ** i, dropout=dropout)
            for i in range(n_layers)
        ])
        self.head = nn.Linear(d_model * self.seq_len, self.pred_len)

        self.kernel_size = k
        self.n_layers = n_layers

    @property
    def receptive_field(self) -> int:
        """마지막 시점이 실제로 보는 과거 길이 (해석적 상한)."""
        return 1 + sum((self.kernel_size - 1) * (2 ** i) for i in range(self.n_layers))

    def forecast(self, x_enc):
        B, L, C = x_enc.shape
        z, stats = self.norm(x_enc)
        # 채널 독립: (B, L, C) -> (B*C, 1, L)
        h = z.permute(0, 2, 1).reshape(B * C, 1, L)
        h = self.lift(h)                               # (B*C, d_model, L)
        for blk in self.blocks:
            h = blk(h)
        h = self.head(h.reshape(B * C, -1))            # (B*C, H)
        y = h.reshape(B, C, self.pred_len).permute(0, 2, 1)
        return self.norm.inverse(y, stats)


# ---------------------------------------------------------------------------
# 3) Transformer — 시점 토큰 encoder (patch 없음)
# ---------------------------------------------------------------------------

class _SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):                       # (B, L, d_model)
        return x + self.pe[:, : x.size(1)]


class _EncoderLayer(nn.Module):
    """표준 post-LN transformer encoder layer.

    tap 규약을 위해 ``activation``을 별도 속성으로 둔다
    (registry.promote_activations가 Module로 승격시켜 post-activation을 노출).
    """

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.activation = F.gelu               # ← post-activation tap 지점
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        a, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(a))
        h = self.activation(self.fc1(x))       # (B, L, d_ff)
        h = self.fc2(self.dropout(h))
        return self.norm2(x + self.dropout(h))


class BasicTransformer(_Base):
    """시점 하나 = 토큰 하나인 표준 encoder-only transformer.

    설명 관점:
        토큰이 곧 시점이므로 ``alpha(t, f)`` 의 t 축이 입력 시점과
        **1:1 대응**한다. patch(PatchTST)나 variate token(iTransformer)처럼
        시점이 뭉개지지 않아, TRACE의 입력→내부 경로를 모호함 없이 정의할 수 있다.
    """

    def __init__(self, configs):
        super().__init__(configs)
        d_model = configs.d_model
        self.embed = nn.Linear(1, d_model)      # 채널 독립
        self.pos = _SinusoidalPE(d_model)
        self.layers = nn.ModuleList([
            _EncoderLayer(d_model, configs.n_heads, configs.d_ff, configs.dropout)
            for _ in range(configs.e_layers)
        ])
        self.head = nn.Linear(d_model * self.seq_len, self.pred_len)

    def forecast(self, x_enc):
        B, L, C = x_enc.shape
        z, stats = self.norm(x_enc)
        h = z.permute(0, 2, 1).reshape(B * C, L, 1)
        h = self.pos(self.embed(h))                  # (B*C, L, d_model)
        for layer in self.layers:
            h = layer(h)
        h = self.head(h.reshape(B * C, -1))
        y = h.reshape(B, C, self.pred_len).permute(0, 2, 1)
        return self.norm.inverse(y, stats)
