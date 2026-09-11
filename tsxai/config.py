"""TSLib 모델 생성용 config.

TSLib의 ``run.py`` argparse Namespace와 동일한 필드를 갖는 dataclass.
모델 코드는 ``configs.xxx`` 형태로 속성 접근만 하므로 dataclass로 대체 가능하다.
기본값은 ``Time-Series-Library/run.py``의 argparse default와 일치시켰다.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, asdict, replace
from typing import List, Optional

# ---------------------------------------------------------------------------
# TSLib을 import 가능하게 만든다 (TSLib 모델은 `from layers...` 절대 import 사용)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
TSLIB_ROOT = os.path.join(PROJECT_ROOT, "Time-Series-Library")


def ensure_tslib_on_path() -> str:
    """TSLib 루트를 ``sys.path`` 앞에 추가하고 그 경로를 반환한다 (idempotent)."""
    if not os.path.isdir(TSLIB_ROOT):
        raise FileNotFoundError(
            f"TSLib을 찾을 수 없습니다: {TSLIB_ROOT}\n"
            f"  git clone https://github.com/thuml/Time-Series-Library.git"
        )
    if TSLIB_ROOT not in sys.path:
        sys.path.insert(0, TSLIB_ROOT)
    return TSLIB_ROOT


@dataclass
class Config:
    """TSLib 모델 생성자에 넘기는 설정.

    forecasting에 필요한 필드만 노출하고 나머지는 TSLib 기본값을 따른다.
    """

    # --- task ---
    task_name: str = "long_term_forecast"

    # --- forecasting shape ---
    seq_len: int = 96          # lookback L
    label_len: int = 48        # decoder start token (encoder-decoder 모델용)
    pred_len: int = 96         # horizon H

    # --- data shape ---
    enc_in: int = 1            # 입력 채널 수 C
    dec_in: int = 1
    c_out: int = 1
    features: str = "M"
    freq: str = "h"
    embed: str = "timeF"

    # --- architecture ---
    d_model: int = 64
    n_heads: int = 4
    e_layers: int = 2
    d_layers: int = 1
    d_ff: int = 128
    moving_avg: int = 25
    factor: int = 1
    dropout: float = 0.1
    activation: str = "gelu"
    distil: bool = True
    output_attention: bool = False

    # --- 모델별 추가 필드 ---
    top_k: int = 5             # TimesNet
    num_kernels: int = 6       # TimesNet Inception
    channel_independence: int = 1
    decomp_method: str = "moving_avg"
    use_norm: int = 1
    down_sampling_layers: int = 0
    down_sampling_window: int = 1
    down_sampling_method: Optional[str] = None
    seg_len: int = 96
    expand: int = 2            # Mamba
    d_conv: int = 4            # Mamba
    p_hidden_dims: List[int] = field(default_factory=lambda: [128, 128])
    p_hidden_layers: int = 2
    num_class: int = 2         # classification 전용 (미사용이지만 일부 모델이 참조)

    # --- 일부 TSLib 모델이 요구하는 추가 필드 -----------------------------
    # 없으면 AttributeError 로 모델 생성 자체가 실패한다.
    # 값은 TSLib run.py / 각 모델 기본값을 따랐다.
    data: str = "custom"           # Koopa, TemporalFusionTransformer
    patch_len: int = 16            # TimeXer, TimeFilter
    conv_channel: int = 32         # MSGNet
    skip_channel: int = 32         # MSGNet
    gcn_depth: int = 2             # MSGNet
    propalpha: float = 0.05        # MSGNet
    tanhalpha: int = 3             # MSGNet
    node_dim: int = 10             # MSGNet
    dynamic_dim: int = 128         # Koopa
    hidden_dim: int = 64           # Koopa / TiDE
    hidden_layers: int = 2         # Koopa
    num_blocks: int = 3            # Koopa
    multistep: bool = False        # Koopa
    wavelet: str = "db2"           # WPMixer
    level: int = 1                 # WPMixer
    tfactor: int = 5               # WPMixer
    dfactor: int = 5               # WPMixer
    no_decomposition: bool = False # WPMixer
    use_amp: bool = False
    batch_size: int = 128          # Koopa, WPMixer (모델 내부에서 참조)
    individual: bool = False       # MSGNet
    alpha: float = 0.5             # TimeFilter
    top_p: float = 0.9             # TimeFilter
    root_path: str = "./data/"     # Koopa
    data_path: str = "ETTh1.csv"   # Koopa
    device: str = "cuda"           # WPMixer

    # --- runtime (모델 생성에는 미사용, 실험 스크립트 편의용) ---
    seed: int = 2024
    use_gpu: bool = True
    gpu: int = 0
    gpu_type: str = "cuda"
    use_multi_gpu: bool = False
    devices: str = "0,1"

    def replace(self, **kwargs) -> "Config":
        """일부 필드만 바꾼 새 Config를 반환한다."""
        unknown = set(kwargs) - set(asdict(self))
        if unknown:
            raise KeyError(f"Config에 없는 필드입니다: {sorted(unknown)}")
        return replace(self, **kwargs)

    def to_dict(self) -> dict:
        return asdict(self)


def make_config(
    seq_len: int = 96,
    pred_len: int = 96,
    enc_in: int = 1,
    **kwargs,
) -> Config:
    """자주 쓰는 인자를 앞에 둔 Config 생성 헬퍼.

    ``enc_in``을 주면 ``dec_in``/``c_out``도 함께 맞춰준다 (명시적으로 덮어쓰지 않는 한).
    """
    kwargs.setdefault("dec_in", enc_in)
    kwargs.setdefault("c_out", enc_in)
    # label_len이 seq_len보다 길면 안 된다
    kwargs.setdefault("label_len", min(48, seq_len // 2))
    return Config(seq_len=seq_len, pred_len=pred_len, enc_in=enc_in, **kwargs)
