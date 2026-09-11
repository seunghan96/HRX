"""Backbone-agnostic hook 인프라 — (3) plug-in의 핵심.

두 가지만 제공한다.

* :class:`Forecaster` — TSLib의 4-인자 ``forward(x_enc, x_mark, x_dec, x_mark_dec)``를
  ``f(x) -> y`` 라는 단순 함수로 감싼다. 설명 알고리즘은 이 인터페이스만 본다.
* :class:`TapManager` — 지정한 모듈 경로에서 activation을 **읽고**(read),
  **치환한다**(patch). activation patching / ablation이 전부 여기서 나온다.

이 파일에는 아키텍처별 분기가 **하나도 없다.** 아키텍처 지식은 registry.py에만 있다.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from tsxai.config import Config
from tsxai.registry import build_model, promote_activations, tap_sites

# eval 모드에서 cudnn RNN backward 가 금지된 모델
# (RuntimeError: cudnn RNN backward can only be called in training mode)
# gradient 기반 설명을 쓰려면 이 모델에서만 cudnn 을 끈다. 수치 결과는 동일하다.
CUDNN_UNSAFE = {"SegRNN"}

# 'timeF' 시간 특징 차원 (TSLib layers/Embed.py TimeFeatureEmbedding.freq_map)
_FREQ_MAP = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}


def _get_module(root: nn.Module, path: str) -> nn.Module:
    """``named_modules()`` 경로 문자열로 하위 모듈을 가져온다."""
    if path == "":
        return root
    mod = root
    for part in path.split("."):
        if part.isdigit():
            mod = mod[int(part)]
        else:
            mod = getattr(mod, part)
    return mod


def _first_tensor(obj):
    """모듈 출력이 tuple일 수 있으므로 첫 Tensor를 꺼낸다."""
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (tuple, list)):
        for o in obj:
            if torch.is_tensor(o):
                return o
    return None


def _replace_first_tensor(obj, new):
    """``_first_tensor``가 꺼낸 자리에 ``new``를 도로 넣는다."""
    if torch.is_tensor(obj):
        return new
    if isinstance(obj, (tuple, list)):
        out, done = [], False
        for o in obj:
            if not done and torch.is_tensor(o):
                out.append(new)
                done = True
            else:
                out.append(o)
        return tuple(out) if isinstance(obj, tuple) else out
    raise TypeError(f"치환할 수 없는 모듈 출력 타입: {type(obj)}")


# ---------------------------------------------------------------------------
# Forecaster
# ---------------------------------------------------------------------------

class Forecaster(nn.Module):
    """TSLib forecasting 모델을 ``y = f(x)`` 로 감싼 어댑터.

    Args:
        model: TSLib ``nn.Module``.
        cfg: :class:`~tsxai.config.Config`.
        name: 모델 이름 (tap 레지스트리 조회용).
        device: 옮길 device.
        promote_act: True면 함수형 activation을 hook 가능한 Module로 승격
            (FFN post-activation tap을 쓰려면 필요). 수치 결과는 불변.

    입력/출력:
        ``x``: ``(B, seq_len, enc_in)`` → ``y``: ``(B, pred_len, c_out)``
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: Config,
        name: str = "unknown",
        device: Optional[Union[str, torch.device]] = None,
        promote_act: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.name = name
        if promote_act:
            promote_activations(model)
        self.model = model
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        if name in CUDNN_UNSAFE:
            torch.backends.cudnn.enabled = False
        self.mark_dim = _FREQ_MAP.get(cfg.freq, 4)
        # 마크를 None으로 넘겨도 되는 모델인지 1회 probe로 결정한다.
        self._use_marks = self._probe_needs_marks()
        self._sites = tap_sites(name, cfg, self.model)
        # in-place 정규화로 입력 gradient가 깨지는 모델인지 (lazy 판정)
        self._gradsafe: Optional[bool] = None

    # -- 내부 -------------------------------------------------------------

    def _make_dec(self, x: torch.Tensor):
        """encoder-decoder 계열용 ``x_dec`` 구성 (TSLib 표준 방식).

        ``[x의 마지막 label_len | zeros(pred_len)]``.
        x로부터 만들어지므로 gradient가 정상적으로 x까지 흐른다.
        """
        cfg = self.cfg
        B = x.shape[0]
        label = x[:, -cfg.label_len:, :] if cfg.label_len > 0 else \
            x.new_zeros(B, 0, x.shape[-1])
        # dec_in 채널 수 맞추기
        if label.shape[-1] != cfg.dec_in:
            if label.shape[-1] > cfg.dec_in:
                label = label[..., :cfg.dec_in]
            else:
                pad = label.new_zeros(B, label.shape[1], cfg.dec_in - label.shape[-1])
                label = torch.cat([label, pad], dim=-1)
        zeros = x.new_zeros(B, cfg.pred_len, cfg.dec_in)
        return torch.cat([label, zeros], dim=1)

    def _marks(self, x: torch.Tensor):
        cfg = self.cfg
        B = x.shape[0]
        me = x.new_zeros(B, cfg.seq_len, self.mark_dim)
        md = x.new_zeros(B, cfg.label_len + cfg.pred_len, self.mark_dim)
        return me, md

    def _probe_needs_marks(self) -> bool:
        """마크 없이(None) 동작하는지 더미 forward로 확인."""
        was_training = self.model.training
        self.model.eval()
        x = torch.zeros(
            1, self.cfg.seq_len, self.cfg.enc_in,
            device=self.device, dtype=torch.float32,
        )
        try:
            with torch.no_grad():
                out = self.model(x, None, self._make_dec(x), None)
            ok = torch.is_tensor(out) and torch.isfinite(out).all()
        except Exception:
            ok = False
        finally:
            self.model.train(was_training)
        return not ok

    # -- 공개 API ----------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, seq_len, enc_in)`` -> ``(B, pred_len, c_out)``."""
        if x.dim() != 3:
            raise ValueError(f"x는 (B, L, C) 3차원이어야 합니다. 받은 shape: {tuple(x.shape)}")
        if x.shape[1] != self.cfg.seq_len:
            raise ValueError(
                f"seq_len 불일치: cfg={self.cfg.seq_len}, x={x.shape[1]}")
        x = x.to(self.device)
        x_dec = self._make_dec(x)
        if self._use_marks:
            me, md = self._marks(x)
        else:
            me, md = None, None
        out = self.model(x, me, x_dec, md)
        if out is None:
            raise RuntimeError(
                f"{self.name}이 None을 반환했습니다. task_name='{self.cfg.task_name}' 확인 필요.")
        return out[:, -self.cfg.pred_len:, :]

    # -- gradient 안전 실행 -------------------------------------------------

    def _raw_forward(self, x: torch.Tensor) -> torch.Tensor:
        """hook/모드 없이 순수 forward (내부용)."""
        return nn.Module.__call__(self, x)

    def needs_gradsafe(self, x: Optional[torch.Tensor] = None) -> bool:
        """이 모델이 in-place 정규화 때문에 gradient가 깨지는지 (1회 판정 후 캐시)."""
        from tsxai import gradsafe as _gs

        if self._gradsafe is None:
            if x is None:
                x = torch.zeros(2, self.cfg.seq_len, self.cfg.enc_in, device=self.device)
            probe = x[:2].detach()
            was_training = self.model.training
            self.model.eval()
            try:
                self._gradsafe = _gs.needs_gradsafe(self._raw_forward, probe)
                if self._gradsafe:
                    # 치환이 forward 의미를 바꾸지 않는지 반드시 검증
                    _gs.assert_gradsafe(self._raw_forward, probe, name=self.name)
            finally:
                self.model.train(was_training)
        return self._gradsafe

    @contextmanager
    def grad_mode(self, x: Optional[torch.Tensor] = None):
        """입력 gradient가 필요한 구간을 감싸는 context manager.

        필요한 모델에서만 :class:`~tsxai.gradsafe.OutOfPlaceMode`를 켠다.
        """
        from tsxai.gradsafe import OutOfPlaceMode

        if self.needs_gradsafe(x):
            with OutOfPlaceMode():
                yield
        else:
            yield

    @property
    def sites(self) -> Dict[str, dict]:
        """사용 가능한 tap 지점 사전."""
        return self._sites

    def taps(self, names: Optional[Sequence[str]] = None) -> "TapManager":
        """이 forecaster에 대한 :class:`TapManager`를 만든다."""
        return TapManager(self, names)

    @classmethod
    def create(
        cls,
        name: str,
        cfg: Config,
        device: Optional[Union[str, torch.device]] = None,
        **kw,
    ) -> "Forecaster":
        """이름으로 모델을 만들고 바로 감싼다."""
        return cls(build_model(name, cfg), cfg, name=name, device=device, **kw)


# ---------------------------------------------------------------------------
# TapManager
# ---------------------------------------------------------------------------

class TapManager:
    """지정 tap 지점의 activation을 읽고 치환한다.

    Example:
        >>> fc = Forecaster.create("iTransformer", cfg)
        >>> tm = fc.taps(["L0.ffn", "L1.ffn"])
        >>> acts, y = tm.read(x)                  # activation 수집
        >>> y2 = tm.run_patched(x, {"L0.ffn": fn})  # 개입 후 forward
    """

    def __init__(self, fc: Forecaster, names: Optional[Sequence[str]] = None):
        self.fc = fc
        all_sites = fc.sites
        if names is None:
            names = list(all_sites)
        missing = [n for n in names if n not in all_sites]
        if missing:
            raise KeyError(
                f"등록되지 않은 tap: {missing}\n사용 가능: {sorted(all_sites)}")
        self.names: List[str] = list(names)
        self.sites: Dict[str, dict] = {n: all_sites[n] for n in self.names}

    # -- 정보 -------------------------------------------------------------

    def feat_dim(self, name: str) -> int:
        return self.sites[name]["feat_dim"]

    def describe(self) -> str:
        lines = [f"{self.fc.name} taps ({len(self.names)}):"]
        for n in self.names:
            s = self.sites[n]
            lines.append(f"  {n:<16} module={s['module']:<40} feat_dim={s['feat_dim']}  {s['note']}")
        return "\n".join(lines)

    # -- 읽기 -------------------------------------------------------------

    @contextmanager
    def _capture(self, store: Dict[str, torch.Tensor], detach: bool = True):
        handles = []
        try:
            for n in self.names:
                mod = _get_module(self.fc.model, self.sites[n]["module"])

                def mk(nm):
                    def hook(_m, _i, out):
                        t = _first_tensor(out)
                        if t is not None:
                            store[nm] = t.detach() if detach else t
                    return hook

                handles.append(mod.register_forward_hook(mk(n)))
            yield
        finally:
            for h in handles:
                h.remove()

    def read(self, x: torch.Tensor, detach: bool = True):
        """forward를 1회 실행하며 activation을 수집한다.

        Returns:
            ``(acts, y)`` — ``acts``는 ``{tap_name: Tensor}``.
        """
        store: Dict[str, torch.Tensor] = {}
        with self._capture(store, detach=detach):
            y = self.fc(x)
        return store, y

    # -- 치환(patching) ----------------------------------------------------

    @contextmanager
    def _intervene(self, edits: Dict[str, Callable[[torch.Tensor], torch.Tensor]]):
        """각 tap의 출력 텐서에 ``edits[name]``를 적용한다."""
        unknown = set(edits) - set(self.names)
        if unknown:
            raise KeyError(f"이 TapManager에 없는 tap: {sorted(unknown)}")
        handles = []
        try:
            for n, fn in edits.items():
                mod = _get_module(self.fc.model, self.sites[n]["module"])

                def mk(f):
                    def hook(_m, _i, out):
                        t = _first_tensor(out)
                        if t is None:
                            return out
                        return _replace_first_tensor(out, f(t))
                    return hook

                handles.append(mod.register_forward_hook(mk(fn)))
            yield
        finally:
            for h in handles:
                h.remove()

    def run_patched(
        self,
        x: torch.Tensor,
        edits: Dict[str, Callable[[torch.Tensor], torch.Tensor]],
    ) -> torch.Tensor:
        """activation을 치환한 상태로 forward를 실행한다."""
        with self._intervene(edits):
            return self.fc(x)

    # -- 자주 쓰는 개입 헬퍼 ------------------------------------------------

    def ablate(
        self,
        x: torch.Tensor,
        tap: str,
        feats: Union[int, Sequence[int], torch.Tensor],
        value: Union[float, torch.Tensor] = 0.0,
    ) -> torch.Tensor:
        """tap의 특정 feature(뉴런)를 ``value``로 고정하고 forward.

        Args:
            feats: feature 축 인덱스 (int 또는 인덱스 목록).
            value: 대입할 값. 스칼라이거나, feature별 값을 담은 1-D 텐서.
                mean-ablation을 하려면 해당 feature의 평균 activation을 넘긴다.
        """
        idx = _as_index_tensor(feats)
        d = self.feat_dim(tap)

        def fn(t: torch.Tensor) -> torch.Tensor:
            t = t.clone()
            sl = [slice(None)] * t.dim()
            sl[d] = idx.to(t.device)
            if torch.is_tensor(value):
                v = value.to(t.device, t.dtype)
                # (k,) -> feature 축에만 broadcast 되도록 shape 조정
                shape = [1] * t.dim()
                shape[d] = -1
                v = v.reshape(shape)
                t[tuple(sl)] = v.expand_as(t[tuple(sl)])
            else:
                t[tuple(sl)] = value
            return t

        return self.run_patched(x, {tap: fn})

    def restore(
        self,
        x: torch.Tensor,
        tap: str,
        feats: Union[int, Sequence[int], torch.Tensor],
        source: torch.Tensor,
    ) -> torch.Tensor:
        """특정 feature만 다른 실행(source)의 activation으로 되돌리고 forward.

        :meth:`ablate` 가 상수로 덮어쓰는 것과 달리, 여기서는 **다른 실행의
        해당 슬라이스를 그대로** 이식한다. path patching의 기본 연산이다.

        Args:
            source: 같은 tap에서 :meth:`read` 로 얻은 activation 텐서
                (shape이 현재 실행과 같아야 한다).
        """
        idx = _as_index_tensor(feats)
        d = self.feat_dim(tap)

        def fn(t: torch.Tensor) -> torch.Tensor:
            if source.shape != t.shape:
                raise ValueError(
                    f"restore shape 불일치: source={tuple(source.shape)} "
                    f"target={tuple(t.shape)}")
            t = t.clone()
            dd = d % t.dim()
            sl = [slice(None)] * t.dim()
            sl[dd] = idx.to(t.device)
            t[tuple(sl)] = source.to(t.device, t.dtype)[tuple(sl)]
            return t

        return self.run_patched(x, {tap: fn})

    def patch_from(
        self,
        x: torch.Tensor,
        source_acts: Dict[str, torch.Tensor],
        taps: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        """다른 실행(source)의 activation을 통째로 이식하고 forward.

        activation patching의 기본 형태. ``source_acts``는 :meth:`read`의 결과.
        """
        taps = list(source_acts) if taps is None else list(taps)
        edits = {}
        for n in taps:
            src = source_acts[n]

            def mk(s):
                def fn(t):
                    if s.shape != t.shape:
                        raise ValueError(
                            f"patch shape 불일치: source={tuple(s.shape)} target={tuple(t.shape)}")
                    return s.to(t.device, t.dtype)
                return fn

            edits[n] = mk(src)
        return self.run_patched(x, edits)


def _as_index_tensor(feats) -> torch.Tensor:
    if torch.is_tensor(feats):
        return feats.long().flatten()
    if isinstance(feats, int):
        return torch.tensor([feats], dtype=torch.long)
    return torch.tensor(list(feats), dtype=torch.long)
