"""
tsxai — Explainable Time Series Forecasting.

TSLib(thuml/Time-Series-Library)를 **수정하지 않고** forward hook만으로
설명을 추출하는 backbone-agnostic 패키지.

핵심 설계 원칙 (RESEARCH_PLAN.md §1):
    (2) explainability method는 임의의 ``nn.Module``에서 얻을 수 있는 것
        — 입력 / 출력 / 임의 지점 hidden activation / gradient — 만으로 정의한다.
        특정 아키텍처 내부 구조(attention 행렬, patch 경계)에 필수 의존하면
        (3) backbone-agnostic plug-in이 원천 차단된다.
"""

from tsxai.config import Config, make_config
from tsxai.registry import build_model, tap_sites, list_models
from tsxai.taps import TapManager, Forecaster

__all__ = [
    "Config",
    "make_config",
    "build_model",
    "tap_sites",
    "list_models",
    "TapManager",
    "Forecaster",
]

__version__ = "0.1.0"
