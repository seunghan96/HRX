"""합성 데이터용 경량 학습 루프.

TSLib의 ``Exp_*`` 는 파일 기반 데이터셋을 전제하므로, 합성 데이터에는
이 최소 학습기를 쓴다. 목적은 SOTA 성능이 아니라
**설명을 붙일 수 있을 만큼 제대로 학습된 모델**을 얻는 것이다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from tsxai.config import Config
from tsxai.synth import SynthDataset
from tsxai.taps import Forecaster


@dataclass
class TrainResult:
    train_loss: float
    val_loss: float
    test_loss: float
    epochs_run: int
    seconds: float
    history: list


def split_dataset(ds: SynthDataset, ratios=(0.7, 0.15, 0.15)):
    """시간 순서 무관한 i.i.d. 합성 샘플이므로 인덱스 순 분할로 충분하다."""
    n = len(ds)
    n_tr = int(n * ratios[0])
    n_va = int(n * ratios[1])
    idx = list(range(n))
    return (Subset(ds, idx[:n_tr]),
            Subset(ds, idx[n_tr:n_tr + n_va]),
            Subset(ds, idx[n_tr + n_va:]))


@torch.no_grad()
def evaluate(fc: Forecaster, loader: DataLoader) -> float:
    fc.eval()
    crit = nn.MSELoss(reduction="sum")
    tot, cnt = 0.0, 0
    for x, y in loader:
        x = x.to(fc.device)
        y = y.to(fc.device)
        pred = fc(x)
        tot += crit(pred, y).item()
        cnt += y.numel()
    return tot / max(cnt, 1)


def train_model(
    fc: Forecaster,
    ds: SynthDataset,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 5,
    num_workers: int = 0,
    verbose: bool = True,
    log_every: int = 5,
) -> TrainResult:
    """모델을 학습하고 best-val 가중치를 복원한다."""
    tr, va, te = split_dataset(ds)
    dl = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=False)
    tl = DataLoader(tr, shuffle=True, drop_last=False, **dl)
    vl = DataLoader(va, shuffle=False, **dl)
    xl = DataLoader(te, shuffle=False, **dl)

    opt = torch.optim.Adam(fc.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    crit = nn.MSELoss()

    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad, history = 0, []
    t0 = time.time()
    ep = 0

    for ep in range(1, epochs + 1):
        fc.train()
        tot, nb = 0.0, 0
        for x, y in tl:
            x = x.to(fc.device)
            y = y.to(fc.device)
            opt.zero_grad(set_to_none=True)
            loss = crit(fc(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fc.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        train_loss = tot / max(nb, 1)
        val_loss = evaluate(fc, vl)
        sched.step(val_loss)
        history.append({"epoch": ep, "train": train_loss, "val": val_loss})

        if verbose and (ep % log_every == 0 or ep == 1):
            print(f"    ep{ep:3d}  train={train_loss:.5f}  val={val_loss:.5f}")

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in fc.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"    early stop @ep{ep}")
                break

    if best_state is not None:
        fc.load_state_dict(best_state)
    test_loss = evaluate(fc, xl)

    return TrainResult(
        train_loss=history[-1]["train"] if history else float("nan"),
        val_loss=best_val,
        test_loss=test_loss,
        epochs_run=ep,
        seconds=time.time() - t0,
        history=history,
    )


def build_and_train(
    model_name: str,
    cfg: Config,
    ds: SynthDataset,
    device: str = "cuda",
    **train_kw,
) -> Tuple[Forecaster, TrainResult]:
    """모델 생성 → 학습 → (forecaster, 결과) 반환."""
    fc = Forecaster.create(model_name, cfg, device=device)
    res = train_model(fc, ds, **train_kw)
    return fc, res
