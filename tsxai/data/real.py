"""실제 벤치마크 데이터 로더 (univariate).

합성 데이터와 **동일한 인터페이스**를 제공해 실험 코드를 그대로 쓸 수 있게 한다.
다만 결정적 차이가 하나 있다:

    실데이터에는 **정답 설명(causal mask)이 없다.**

따라서 ``ground_truth()`` 는 None을 반환하고, 평가는 faithfulness 계열
(deletion curve, horizon-resolved deletion gain)만 가능하다.
AUPRC 류 정답 대조 지표는 합성 데이터에서만 의미가 있다.

전처리는 TSLib 관례를 따른다:
    * 시간 순 7:1:2 분할 (train/val/test)
    * **train 구간 통계로만** 표준화 (누수 방지)
    * 슬라이딩 윈도우 (stride 1)
    * univariate 우선 정책에 따라 기본 target 컬럼은 ``OT``
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data")

# TSLib 표준 분할 경계 (ETT는 월 단위 고정 분할이 관례)
_ETT_HOUR = dict(train=12 * 30 * 24, val=4 * 30 * 24, test=4 * 30 * 24)
_ETT_MIN = dict(train=12 * 30 * 24 * 4, val=4 * 30 * 24 * 4, test=4 * 30 * 24 * 4)

REAL_DATASETS: Dict[str, dict] = {
    "ETTh1": dict(file="ETTh1.csv", target="OT", freq="h", split=_ETT_HOUR),
    "ETTh2": dict(file="ETTh2.csv", target="OT", freq="h", split=_ETT_HOUR),
    "ETTm1": dict(file="ETTm1.csv", target="OT", freq="t", split=_ETT_MIN),
    "ETTm2": dict(file="ETTm2.csv", target="OT", freq="t", split=_ETT_MIN),
    "weather": dict(file="weather.csv", target="OT", freq="t", split=None),
    "electricity": dict(file="electricity.csv", target="OT", freq="h", split=None),
    "exchange": dict(file="exchange_rate.csv", target="OT", freq="d", split=None),
    "traffic": dict(file="traffic.csv", target="OT", freq="h", split=None),
    # Yahoo Finance 상위 100종목 (2018-01-02 ~ 2025-12-31, 거래일 격자).
    # 한 파일에 종목이 컬럼으로 들어 있으므로 "finance:AAPL" 처럼 종목을
    # 이름 뒤에 붙여 고른다. experiments/fetch_finance.py 로 만든다.
    "finance": dict(file="finance.csv", target="AAPL", freq="d", split=None),
    "finance_ret": dict(file="finance_ret.csv", target="AAPL", freq="d", split=None),
    # iTransformer 벤치마크 중 CSV 가 없는 것들. 계열 수가 많고 길이도 길어
    # CSV 로 두면 job 마다 수백 MB 를 파싱하게 되므로 .npy 로 둔다.
    # experiments/prep_itransformer_data.py 로 만든다.
    "solar": dict(file="solar.npy", target="s0", freq="t", split=None),
    "PEMS03": dict(file="PEMS03.npy", target="n0", freq="t", split=None),
    "PEMS04": dict(file="PEMS04.npy", target="n0", freq="t", split=None),
    "PEMS07": dict(file="PEMS07.npy", target="n0", freq="t", split=None),
    "PEMS08": dict(file="PEMS08.npy", target="n0", freq="t", split=None),
}

# 한 파일 안에 여러 계열이 컬럼으로 들어 있는 데이터셋.
# 이런 것은 "이름:컬럼" 문법으로 계열을 고른다.
MULTI_COLUMN = {"finance", "finance_ret", "solar",
                "PEMS03", "PEMS04", "PEMS07", "PEMS08"}

# 논문에서 쓰는 두 갈래.
#   general    iTransformer 계열 표준 벤치마크
#   financial  Yahoo Finance 상위 100종목
DOMAIN = {
    "general": ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity",
                "exchange", "traffic", "solar",
                "PEMS03", "PEMS04", "PEMS07", "PEMS08"],
    "financial": ["finance", "finance_ret"],
    # GIFT-Eval. 사전학습 예측기를 재학습 없이 평가할 때 쓰는 벤치마크로,
    # experiments/prep_gift_data.py 가 만든 목록에서 자동으로 채운다.
    "gift": [],
}

# GIFT-Eval 세부 도메인 (에너지/교통/기후/...). 표에서 계열을 묶을 때 쓴다.
GIFT_DOMAIN: Dict[str, str] = {}


def _register_gift(data_dir: str = None) -> None:
    """``data/gift_manifest.json`` 에 적힌 설정을 데이터셋 목록에 넣는다.

    손으로 항목을 적으면 prep 스크립트를 다시 돌릴 때마다 어긋난다. 파일이
    없으면 아무 것도 하지 않으므로, GIFT-Eval 을 받지 않은 환경에서도
    import 가 실패하지 않는다.
    """
    d = data_dir or DATA_DIR
    mp = os.path.join(d, "gift_manifest.json")
    if not os.path.exists(mp):
        return
    try:
        man = json.load(open(mp))
    except Exception:
        return
    for tag, info in man.items():
        if tag in REAL_DATASETS:
            continue
        cols_path = os.path.join(d, tag + ".cols.json")
        first = "c0"
        if os.path.exists(cols_path):
            try:
                first = json.load(open(cols_path))[0]
            except Exception:
                pass
        REAL_DATASETS[tag] = dict(file=tag + ".npy", target=first,
                                  freq="h", split=None)
        MULTI_COLUMN.add(tag)
        DOMAIN["gift"].append(tag)
        GIFT_DOMAIN[tag] = info.get("domain", "other")


_register_gift()


def domain_of(name: str) -> str:
    base = parse_name(name)[0]
    for k, v in DOMAIN.items():
        if base in v:
            return k
    return "other"


def series_names(name: str, data_dir: str = DATA_DIR) -> List[str]:
    """다계열 파일 안의 계열 이름 목록. 단일 계열이면 기본 target 하나."""
    base = parse_name(name)[0]
    if base not in REAL_DATASETS:
        return []
    spec = REAL_DATASETS[base]
    path = os.path.join(data_dir, spec["file"])
    if not os.path.exists(path):
        return []
    if base not in MULTI_COLUMN:
        return [spec["target"]]
    if spec["file"].endswith(".npy"):
        cols_path = path[:-4] + ".cols.json"
        if os.path.exists(cols_path):
            import json as _json
            return _json.load(open(cols_path))
        return [f"c{i}" for i in range(np.load(path, mmap_mode="r").shape[1])]
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    return [c for c in cols if c.lower() not in ("date", "unnamed: 0")]


def parse_name(name: str):
    """``"finance:AAPL"`` 을 ``("finance", "AAPL")`` 로 나눈다.

    실행 스크립트들이 데이터셋을 이름 하나로만 넘기기 때문에, 종목을 따로
    넘기는 인자를 새로 만들기보다 이름 안에 담는 편이 호출부를 안 건드린다.
    """
    if ":" in name:
        base, col = name.split(":", 1)
        return base, col
    return name, None


def finance_tickers(base: str = "finance", data_dir: str = DATA_DIR) -> List[str]:
    """finance 파일에 들어 있는 종목 목록 (series_names 의 별칭)."""
    return series_names(base, data_dir)


def available_real() -> List[str]:
    """파일이 실제로 존재하는 데이터셋 목록."""
    return sorted(k for k, v in REAL_DATASETS.items()
                  if os.path.exists(os.path.join(DATA_DIR, v["file"])))


class RealDataset(Dataset):
    """실제 벤치마크의 univariate 슬라이딩 윈도우 데이터셋.

    Args:
        name: :data:`REAL_DATASETS` 의 키.
        seq_len / pred_len: lookback / horizon.
        split: ``train`` | ``val`` | ``test``.
        target: 사용할 컬럼. None이면 데이터셋 기본값(보통 ``OT``).
        max_samples: 윈도우 상한 (설명 계산 비용 제어용, 균등 간격 서브샘플).
    """

    def __init__(
        self,
        name: str,
        seq_len: int = 96,
        pred_len: int = 96,
        split: str = "train",
        target: Optional[str] = None,
        max_samples: Optional[int] = None,
        data_dir: str = DATA_DIR,
    ):
        full_name = name
        name, col = parse_name(name)
        if name not in REAL_DATASETS:
            raise KeyError(f"알 수 없는 데이터셋 '{name}'. 사용 가능: {sorted(REAL_DATASETS)}")
        spec = REAL_DATASETS[name]
        if col is not None:
            target = col
        elif name in MULTI_COLUMN and target is None:
            target = spec["target"]
        path = os.path.join(data_dir, spec["file"])
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} 없음. data/ 에 링크했는지 확인하세요.")

        self.name = full_name
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.split = split
        self.target = target or spec["target"]
        self.freq = spec["freq"]

        if spec["file"].endswith(".npy"):
            # 필요한 열 하나만 읽는다. 전체를 메모리에 올리면 PEMS07 은 100MB 다.
            cols = series_names(name, data_dir)
            if self.target not in cols:
                raise KeyError(f"{name}에 '{self.target}' 계열이 없습니다. "
                               f"예: {cols[:5]}")
            mm = np.load(path, mmap_mode="r")
            series = np.asarray(mm[:, cols.index(self.target)], dtype=np.float64)
            del mm
        else:
            df = pd.read_csv(path)
            if self.target not in df.columns:
                raise KeyError(f"{name}에 '{self.target}' 컬럼이 없습니다.")
            series = df[self.target].to_numpy(dtype=np.float64)

        # --- 결측 센티널 처리 -------------------------------------------
        # ⚠️ 실제로 weather.csv 의 OT 컬럼에는 -9999.0 센티널이 섞여 있다.
        #    그대로 두면 train 통계가 오염되어(std 20 → 384) 표준화가 무너지고,
        #    test R² 가 음수로 나오는 등 결과 전체가 무효가 된다.
        #    (이 버그를 잡기 전 weather 실험 결과는 전부 폐기했다.)
        bad = ~np.isfinite(series) | (series <= -9990) | (series >= 9.9e18)
        self.n_missing = int(bad.sum())
        if self.n_missing:
            idx = np.arange(len(series))
            good = ~bad
            if good.sum() < 2:
                raise ValueError(f"{name}/{self.target}: 유효값이 거의 없습니다.")
            series[bad] = np.interp(idx[bad], idx[good], series[good])
        series = series.astype(np.float32)
        n = len(series)

        # --- 시간 순 분할 -------------------------------------------------
        if spec["split"] is not None:
            b = spec["split"]
            bounds = {"train": (0, b["train"]),
                      "val": (b["train"], b["train"] + b["val"]),
                      "test": (b["train"] + b["val"],
                               b["train"] + b["val"] + b["test"])}
        else:
            n_tr, n_te = int(n * 0.7), int(n * 0.2)
            n_va = n - n_tr - n_te
            bounds = {"train": (0, n_tr),
                      "val": (n_tr, n_tr + n_va),
                      "test": (n_tr + n_va, n)}
        if split not in bounds:
            raise ValueError(f"split은 train/val/test 중 하나여야 합니다: {split}")

        # --- 표준화: train 통계만 사용 (누수 방지) -------------------------
        tr0, tr1 = bounds["train"]
        mu = float(series[tr0:tr1].mean())
        sd = float(series[tr0:tr1].std()) or 1.0
        self.scaler = (mu, sd)
        z = (series - mu) / sd

        # --- 윈도우 생성: 경계를 넘지 않도록 lookback을 앞에서 확보 ---------
        s, e = bounds[split]
        s = max(s - seq_len, 0) if split != "train" else s
        seg = z[s:min(e, n)]
        n_win = len(seg) - seq_len - pred_len + 1
        if n_win <= 0:
            raise ValueError(
                f"{name}/{split}: 윈도우를 만들 수 없습니다 "
                f"(구간 길이 {len(seg)} < L+H = {seq_len + pred_len}).")

        starts = np.arange(n_win)
        if max_samples and n_win > max_samples:
            starts = np.linspace(0, n_win - 1, max_samples).round().astype(int)

        X = np.stack([seg[i:i + seq_len] for i in starts]).astype(np.float32)
        Y = np.stack([seg[i + seq_len:i + seq_len + pred_len]
                      for i in starts]).astype(np.float32)
        self.x = torch.from_numpy(X).unsqueeze(-1)      # (N, L, 1)
        self.y = torch.from_numpy(Y).unsqueeze(-1)      # (N, H, 1)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    # --- 합성 데이터와의 인터페이스 호환 ---------------------------------

    def ground_truth(self, i):
        """실데이터에는 정답 설명이 없다. 항상 None."""
        return None, None, {}

    @property
    def causal(self):
        return None

    @property
    def has_ground_truth(self) -> bool:
        return False

    def summary(self) -> str:
        return (f"RealDataset(name={self.name}, split={self.split}, N={len(self)}, "
                f"L={self.seq_len}, H={self.pred_len}, target={self.target}, "
                f"missing_fixed={self.n_missing})")


@dataclass
class RealBundle:
    """train/val/test 3분할 묶음."""
    train: RealDataset
    val: RealDataset
    test: RealDataset

    def __len__(self):
        return len(self.train)

    def summary(self) -> str:
        return (f"{self.train.name}: train={len(self.train)} "
                f"val={len(self.val)} test={len(self.test)}")


def make_real_dataset(
    name: str,
    seq_len: int = 96,
    pred_len: int = 96,
    max_train: Optional[int] = 20000,
    max_eval: Optional[int] = 4000,
    **kw,
) -> RealBundle:
    """train/val/test 3분할을 한 번에 만든다."""
    return RealBundle(
        train=RealDataset(name, seq_len, pred_len, "train", max_samples=max_train, **kw),
        val=RealDataset(name, seq_len, pred_len, "val", max_samples=max_eval, **kw),
        test=RealDataset(name, seq_len, pred_len, "test", max_samples=max_eval, **kw),
    )
