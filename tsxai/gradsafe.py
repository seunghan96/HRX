"""In-place 정규화로 깨지는 입력 gradient를 복구하는 실행 모드.

문제
----
TSLib 여러 모델(iTransformer, PatchTST, TiDE, ...)이 다음 패턴을 쓴다::

    x_enc = x_enc - means
    stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, ...) + 1e-5)
    x_enc /= stdev                      # ← in-place

``stdev``가 ``x_enc``에서 계산되므로 VarBackward가 ``x_enc``를 저장하는데,
바로 다음 줄에서 in-place로 덮어써 버린다. 학습 시에는 입력이 grad를 요구하지
않아 문제가 없지만, **입력에 대한 gradient**(saliency / IG / HRX)를 구하려는
순간 다음 오류가 난다::

    RuntimeError: one of the variables needed for gradient computation
    has been modified by an inplace operation

해결
----
TSLib 소스를 고치지 않고, ``TorchFunctionMode``로 in-place 산술 연산을
out-of-place 등가 연산으로 바꾼다. 파이썬의 증강 대입 ``x /= y`` 는
``x = x.__itruediv__(y)`` 이므로, 새 텐서를 반환하면 **호출자의 지역 변수가
자동으로 재바인딩**되어 의미가 보존된다.

안전장치
--------
증강 대입이 아니라 ``t.add_(v)`` 처럼 반환값을 버리고 부수효과에 의존하는
코드가 있다면 이 변환은 조용히 no-op이 되어 위험하다. 그래서
:func:`verify_equivalence` 로 **모드 적용 전/후 출력이 동일한지 실제로 검증**한다.
:class:`~tsxai.taps.Forecaster`는 gradient가 필요해질 때 이 검증을 자동 수행하고,
불일치하면 예외를 던진다 — 조용히 틀린 결과를 내지 않는다.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch.overrides import TorchFunctionMode

# in-place -> out-of-place 대응표
_INPLACE_TO_OUT = {
    torch.Tensor.add_: torch.Tensor.add,
    torch.Tensor.sub_: torch.Tensor.sub,
    torch.Tensor.mul_: torch.Tensor.mul,
    torch.Tensor.div_: torch.Tensor.div,
}


class OutOfPlaceMode(TorchFunctionMode):
    """in-place 산술을 out-of-place로 치환하는 실행 모드.

    Attributes:
        hits: 치환된 연산 이름 목록 (디버깅용).
    """

    def __init__(self, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.hits: list[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.enabled and func in _INPLACE_TO_OUT:
            self.hits.append(getattr(func, "__name__", str(func)))
            return _INPLACE_TO_OUT[func](*args, **kwargs)
        return func(*args, **kwargs)


def needs_gradsafe(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> bool:
    """``fn``이 입력 gradient 계산 시 in-place 오류를 내는지 확인한다."""
    xg = x.detach().clone().requires_grad_(True)
    try:
        y = fn(xg)
        y.sum().backward()
    except RuntimeError as e:
        if "inplace operation" in str(e) or "version" in str(e):
            return True
        raise
    return False


def verify_equivalence(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> tuple[bool, float]:
    """모드 적용 전/후 forward 출력이 같은지 확인한다.

    Returns:
        ``(동일 여부, 최대 절대 오차)``
    """
    with torch.no_grad():
        y0 = fn(x)
        with OutOfPlaceMode():
            y1 = fn(x)
    diff = (y0 - y1).abs().max().item()
    return bool(torch.allclose(y0, y1, atol=atol, rtol=rtol)), diff


class GradSafeError(RuntimeError):
    """out-of-place 치환이 모델 의미를 바꿨을 때."""


def assert_gradsafe(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    name: str = "model",
    atol: float = 1e-5,
) -> None:
    ok, diff = verify_equivalence(fn, x, atol=atol)
    if not ok:
        raise GradSafeError(
            f"[{name}] out-of-place 치환이 forward 출력을 바꿨습니다 (max|Δ|={diff:.3e}).\n"
            f"이 모델은 in-place 부수효과에 의존하는 코드를 포함할 수 있어 "
            f"gradient 기반 설명을 신뢰할 수 없습니다."
        )


__all__ = [
    "OutOfPlaceMode",
    "needs_gradsafe",
    "verify_equivalence",
    "assert_gradsafe",
    "GradSafeError",
]
