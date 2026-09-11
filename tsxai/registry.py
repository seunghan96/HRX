"""모델 생성 + 아키텍처별 tap 지점 레지스트리.

`tap_sites()`가 이 파일에서 유일하게 아키텍처를 아는 부분이다.
설명 알고리즘(methods/) 쪽 코드는 tap 이름만 받고 아키텍처를 전혀 모른다
→ 이것이 (3) backbone-agnostic plug-in의 구현 방식.

tap 지점은 모두 ``nn.Module`` 경로 문자열로 표현하며,
`taps.TapManager`가 forward hook으로 읽고/치환한다.
"""

from __future__ import annotations

import importlib
from typing import Dict, List, Optional

import torch.nn as nn

from tsxai.config import Config, ensure_tslib_on_path


# ---------------------------------------------------------------------------
# 모델 생성
# ---------------------------------------------------------------------------

def list_models(local_only: bool = False) -> List[str]:
    """사용 가능한 모델 이름 목록 (tsxai 자체 모델 + TSLib 모델)."""
    import os

    from tsxai.models import LOCAL_MODELS

    names = list(LOCAL_MODELS)
    if local_only:
        return sorted(names)
    root = ensure_tslib_on_path()
    d = os.path.join(root, "models")
    names += [
        f[:-3] for f in os.listdir(d)
        if f.endswith(".py") and f != "__init__.py"
    ]
    return sorted(set(names))


# ---------------------------------------------------------------------------
# 모델별 필수 설정 — 없으면 생성/실행이 실패한다 (실측으로 확인한 것들)
# ---------------------------------------------------------------------------
#   TimeMixer  down_sampling 없이는 "not enough values to unpack"
#   SegRNN     seg_len 이 seq_len·pred_len 을 나누지 못하면 reshape 실패
#              (pred_len=24 에 seg_len=96 → shape '[-1,3,96]' invalid)
# ---------------------------------------------------------------------------

def _model_overrides(name: str, cfg: Config) -> dict:
    ov: dict = {}
    if name == "TimeMixer":
        ov.update(down_sampling_layers=1, down_sampling_window=2,
                  down_sampling_method="avg", d_layers=1)
    if name == "SegRNN":
        # seq_len 과 pred_len 을 모두 나누는 가장 큰 후보를 고른다
        cand = [c for c in (48, 24, 16, 12, 8, 6, 4, 2, 1)
                if cfg.seq_len % c == 0 and cfg.pred_len % c == 0]
        ov["seg_len"] = cand[0] if cand else 1
        ov["d_layers"] = 1
    if name in ("MSGNet", "TimeXer", "MultiPatchFormer"):
        ov["d_layers"] = 1
    return ov


MODEL_OVERRIDES = _model_overrides


def build_model(name: str, cfg: Config) -> nn.Module:
    """모델을 이름으로 생성한다.

    tsxai 자체 기본 모델(``BasicLinear`` / ``BasicCNN`` / ``BasicTransformer``)을
    먼저 조회하고, 없으면 TSLib ``models/``에서 찾는다.

    Args:
        name: 모델 이름. 예: ``"BasicLinear"``, ``"DLinear"``.
        cfg: :class:`tsxai.config.Config`.

    Returns:
        ``nn.Module`` (아직 device로 옮기지 않은 상태).
    """
    from tsxai.models import LOCAL_MODELS

    ov = _model_overrides(name, cfg)
    if ov:
        cfg = cfg.replace(**ov)

    if name in LOCAL_MODELS:
        return LOCAL_MODELS[name](cfg)

    ensure_tslib_on_path()

    # NFS 공유 site-packages 에서 간헐적으로 ModuleNotFoundError 가 난다
    # (실측: 1096 job 중 27건, 전부 PatchTST → reformer_pytorch).
    # 패키지는 실제로 존재하므로 짧게 재시도하면 해결된다.
    import time as _time
    last = None
    for attempt in range(8):
        try:
            module = importlib.import_module(f"models.{name}")
            break
        except ImportError as e:
            last = e
            importlib.invalidate_caches()
            _time.sleep(0.4 * (attempt + 1) ** 1.5)
    else:
        raise ImportError(
            f"모델 [{name}] import 실패 (8회 재시도). 원인: {last}"
        ) from last

    if hasattr(module, "Model"):
        model_cls = module.Model
    elif hasattr(module, name):
        model_cls = getattr(module, name)
    else:
        raise AttributeError(f"models.{name} 에 'Model' 클래스가 없습니다.")

    return model_cls(cfg)


# ---------------------------------------------------------------------------
# Activation wrapper — 함수형 activation을 hook 가능한 Module로 승격
# ---------------------------------------------------------------------------

class ActivationModule(nn.Module):
    """``F.gelu`` 같은 **함수**를 forward hook이 가능한 Module로 감싼다.

    TSLib ``EncoderLayer``는 ``self.activation = F.gelu`` 처럼 함수를 필드에 담아
    두므로 그대로는 hook을 걸 수 없다. 이 래퍼로 교체하면 FFN **post-activation**
    지점(=SAE 문헌의 표준 tap 위치)을 읽고 치환할 수 있게 된다.

    수치적으로 완전히 동일한 연산이므로 모델 출력은 바뀌지 않는다.
    """

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)

    def extra_repr(self) -> str:
        return getattr(self.fn, "__name__", repr(self.fn))


def promote_activations(model: nn.Module) -> List[str]:
    """모델 안의 함수형 ``.activation`` 필드를 :class:`ActivationModule`로 교체.

    Returns:
        승격된 모듈 경로 목록.
    """
    promoted: List[str] = []
    for path, mod in model.named_modules():
        act = getattr(mod, "activation", None)
        if act is None:
            continue
        if isinstance(act, nn.Module):
            continue  # 이미 Module (또는 이미 승격됨)
        if not callable(act):
            continue  # 'gelu' 같은 문자열 필드
        setattr(mod, "activation", ActivationModule(act))
        promoted.append(f"{path}.activation" if path else "activation")
    return promoted


# ---------------------------------------------------------------------------
# Tap 지점 정의
# ---------------------------------------------------------------------------
#
# 각 항목: tap 이름 -> dict(
#     module : 모듈 경로 (named_modules 기준)
#     kind   : 'ffn' | 'embed' | 'block' | 'head' | 'attn_out'
#     feat_dim: activation 텐서에서 "feature(뉴런)" 축의 인덱스.
#               음수 인덱스 사용 (배치 shape 변화에 강건)
#     note   : 사람이 읽는 설명
# )
#
# feat_dim 규약이 중요하다. TRACE의 feature 축 f는 이 축을 가리킨다.
# ---------------------------------------------------------------------------

def _encoderlayer_sites(prefix: str, n_layers: int, ffn_dim: int = -2) -> Dict[str, dict]:
    """TSLib ``Encoder(attn_layers=[EncoderLayer, ...])`` 공통 tap 생성.

    EncoderLayer.forward:
        new_x = attention(x,x,x)          -> (B, S, d_model)
        x = norm1(x + drop(new_x))
        y = activation(conv1(x^T))        -> (B, d_ff, S)   ← FFN post-activation
        y = conv2(y)^T
        out = norm2(x + y)                -> (B, S, d_model)

    conv1은 Conv1d이므로 channel 축이 dim=-2 (즉 d_ff 축)이다.
    """
    sites: Dict[str, dict] = {}
    for i in range(n_layers):
        base = f"{prefix}.attn_layers.{i}"
        sites[f"L{i}.ffn"] = dict(
            module=f"{base}.activation",
            kind="ffn",
            feat_dim=ffn_dim,        # (B, d_ff, S) -> d_ff
            note=f"encoder layer {i} FFN post-activation (d_ff neurons)",
        )
        sites[f"L{i}.attn_out"] = dict(
            module=f"{base}.attention",
            kind="attn_out",
            feat_dim=-1,             # (B, S, d_model) -> d_model
            note=f"encoder layer {i} attention output",
        )
        sites[f"L{i}.out"] = dict(
            module=base,
            kind="block",
            feat_dim=-1,             # (B, S, d_model)
            note=f"encoder layer {i} block output (residual stream)",
        )
    return sites


def tap_sites(model_name: str, cfg: Config, model: Optional[nn.Module] = None) -> Dict[str, dict]:
    """아키텍처별 tap 지점 사전을 반환한다.

    ``model``을 주면 실제 모듈 존재 여부를 검증해 없는 tap은 제거한다.
    """
    name = model_name
    sites: Dict[str, dict] = {}

    # ---- tsxai 기본 아키텍처 (Linear / CNN / Transformer) ----
    if name == "BasicLinear":
        # 은닉층 없음. 선형 사상 자체가 설명이다 (HRX ground truth).
        sites = {
            "proj.out": dict(module="proj", kind="head", feat_dim=-1,
                             note="선형 예측 출력 (B, C, H)"),
        }

    elif name == "BasicCNN":
        sites = {
            "lift": dict(module="lift", kind="embed", feat_dim=-2,
                         note="1x1 lift 출력 (B*C, d_model, L)"),
        }
        for i in range(cfg.e_layers):
            sites[f"L{i}.act"] = dict(
                module=f"blocks.{i}.activation", kind="ffn", feat_dim=-2,
                note=f"TCN block {i} post-activation (B*C, d_model, L)")
            sites[f"L{i}.out"] = dict(
                module=f"blocks.{i}", kind="block", feat_dim=-2,
                note=f"TCN block {i} 출력 (B*C, d_model, L)")

    elif name == "BasicTransformer":
        sites = {
            "embed": dict(module="embed", kind="embed", feat_dim=-1,
                          note="시점 토큰 embedding (B*C, L, d_model)"),
        }
        for i in range(cfg.e_layers):
            sites[f"L{i}.ffn"] = dict(
                module=f"layers.{i}.activation", kind="ffn", feat_dim=-1,
                note=f"encoder layer {i} FFN post-activation (B*C, L, d_ff)")
            sites[f"L{i}.attn_out"] = dict(
                module=f"layers.{i}.attention", kind="attn_out", feat_dim=-1,
                note=f"encoder layer {i} attention 출력 (B*C, L, d_model)")
            sites[f"L{i}.out"] = dict(
                module=f"layers.{i}", kind="block", feat_dim=-1,
                note=f"encoder layer {i} 블록 출력 / residual stream")

    elif name == "DLinear":
        # DLinear는 은닉층이 없다. 분해 성분과 두 선형 출력이 유일한 내부 상태.
        # → model-side 설명 대상으로는 빈약하지만, HRX의 closed-form 검증에 쓰인다.
        sites = {
            "seasonal.out": dict(
                module="Linear_Seasonal", kind="head", feat_dim=-1,
                note="seasonal 선형 출력 (B, C, pred_len)"),
            "trend.out": dict(
                module="Linear_Trend", kind="head", feat_dim=-1,
                note="trend 선형 출력 (B, C, pred_len)"),
        }

    elif name in ("iTransformer",):
        sites = {
            "embed": dict(
                module="enc_embedding", kind="embed", feat_dim=-1,
                note="variate token embedding (B, N, d_model)"),
        }
        sites.update(_encoderlayer_sites("encoder", cfg.e_layers))

    elif name in ("PatchTST",):
        sites = {
            "embed": dict(
                module="patch_embedding.value_embedding", kind="embed", feat_dim=-1,
                note="patch value embedding (B*N, P, d_model)"),
        }
        sites.update(_encoderlayer_sites("encoder", cfg.e_layers))

    elif name in ("Transformer", "Informer", "Reformer", "Nonstationary_Transformer"):
        sites = {
            "embed": dict(
                module="enc_embedding", kind="embed", feat_dim=-1,
                note="encoder input embedding"),
        }
        sites.update(_encoderlayer_sites("encoder", cfg.e_layers))

    elif name == "TimesNet":
        sites = {
            "embed": dict(
                module="enc_embedding", kind="embed", feat_dim=-1,
                note="input embedding (B, L, d_model)"),
        }
        for i in range(cfg.e_layers):
            sites[f"B{i}.out"] = dict(
                module=f"model.{i}", kind="block", feat_dim=-1,
                note=f"TimesBlock {i} output (B, L, d_model)")

    elif name in ("TiDE",):
        sites = {
            "enc.out": dict(
                module="encoders", kind="block", feat_dim=-1,
                note="TiDE dense encoder output"),
        }

    else:
        # 미등록 아키텍처: 휴리스틱으로 대표 지점을 자동 발견한다.
        # (3) plug-in 요구사항 — 등록되지 않은 backbone에서도 동작해야 한다.
        if model is not None:
            sites = _auto_sites(model)

    # 실제 존재하는 모듈만 남긴다
    if model is not None:
        present = dict(model.named_modules())
        sites = {k: v for k, v in sites.items() if v["module"] in present}

    return sites


def _auto_sites(model: nn.Module, max_sites: int = 8) -> Dict[str, dict]:
    """미등록 아키텍처용 자동 tap 발견.

    전략: ActivationModule(=FFN post-activation)을 우선 채택하고,
    없으면 Linear/Conv1d 출력을 균등 간격으로 고른다.
    """
    acts = [p for p, m in model.named_modules() if isinstance(m, ActivationModule)]
    if acts:
        chosen = _evenly_spaced(acts, max_sites)
        return {
            f"auto.{i}": dict(module=p, kind="ffn", feat_dim=-1,
                              note=f"auto-discovered activation: {p}")
            for i, p in enumerate(chosen)
        }

    cands = [
        p for p, m in model.named_modules()
        if isinstance(m, (nn.Linear, nn.Conv1d)) and p
    ]
    chosen = _evenly_spaced(cands, max_sites)
    return {
        f"auto.{i}": dict(module=p, kind="block", feat_dim=-1,
                          note=f"auto-discovered linear/conv: {p}")
        for i, p in enumerate(chosen)
    }


def _evenly_spaced(items: List[str], k: int) -> List[str]:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]
