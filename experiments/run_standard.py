#!/usr/bin/env python3
"""선행연구 표준 지표로도 같은 결론이 나오는지 확인하는 실행기.

왜 필요한가:
    우리 주 지표(horizon-resolved deletion gain)는 **우리가 새로 정의한 것**이다.
    기존 TS XAI 지표가 전부 classification 을 전제해 예측 시점 하나를 채점할 수
    없기 때문에 피할 수 없었지만, 자가 정의 지표는 "유리한 자를 골랐다"는
    반론을 부른다.

    그래서 ERASER 계열의 Comprehensiveness / Sufficiency, Samek 계열의 AOPC,
    그리고 Insertion 을 forecasting 으로 옮겨(정의는 tsxai/eval/standard.py 에
    명시) **같은 self-vs-cross 논리**로 horizon 축의 이득을 잰다.
    네 지표가 모두 같은 방향을 가리키면 결론은 지표 선택에 기대지 않는다.

합성 데이터에서는 정답이 있으므로 Dynamask 의 AUP/AUR 과 TimeX 계열의
AUPRC/AUROC 도 함께 잰다.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tsxai import Forecaster, make_config
from tsxai.data import make_real_dataset
from tsxai.synth import make_dataset
from tsxai.methods import HRX
from tsxai.eval import (standard_horizon_gain, horizon_resolved_deletion,
                        horizon_shuffle_control, aup_aur, auroc,
                        horizon_agnostic_control)
from tsxai.train import train_model
from experiments.run_real import train_real, jsonable


def main():
    ap = argparse.ArgumentParser()
    # 큐가 만드는 명령에 항상 --idea 가 붙는다. 받아만 두고 쓰지는 않는다.
    ap.add_argument("--idea", default="std")
    ap.add_argument("--model", default="PatchTST")
    ap.add_argument("--dataset", default="ETTh1")
    ap.add_argument("--synth", default="")
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--pred_len", type=int, default=96)
    ap.add_argument("--e_layers", type=int, default=2)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--d_ff", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--use_norm", type=int, default=1)
    ap.add_argument("--max_train", type=int, default=12000)
    ap.add_argument("--n_explain", type=int, default=32)
    ap.add_argument("--n_band", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_std"))
    ap.add_argument("--tag", default="STD")
    a = ap.parse_args()

    ds_name = a.synth or a.dataset
    jid = (f"std__{a.model}__{str(ds_name).replace(':','-')}"
           f"__L{a.seq_len}_H{a.pred_len}_D{a.e_layers}_s{a.seed}__{a.tag}")
    os.makedirs(a.out, exist_ok=True)
    rec = {"job_id": jid, "args": vars(a), "host": socket.gethostname(),
           "is_synth": bool(a.synth)}

    try:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        cfg = make_config(seq_len=a.seq_len, pred_len=a.pred_len, enc_in=1,
                          d_model=a.d_model, d_ff=a.d_ff, e_layers=a.e_layers,
                          n_heads=a.n_heads, dropout=0.0,
                          use_norm=0 if a.synth else a.use_norm)
        fc = Forecaster.create(a.model, cfg, device=dev)

        if a.synth:
            ds = make_dataset(a.synth, n_samples=6000, seq_len=a.seq_len,
                              pred_len=a.pred_len, n_channels=1,
                              **({"n_band": a.n_band} if a.synth == "multiband" else {}))
            rec["train"] = train_model(fc, ds, epochs=40, batch_size=128,
                                       lr=a.lr, patience=8, verbose=False)
            x = ds.x[: a.n_explain].to(dev)
            causal = ds.causal[0].numpy()
        else:
            b = make_real_dataset(a.dataset, a.seq_len, a.pred_len,
                                  max_train=a.max_train)
            rec["train"] = train_real(fc, b, a.epochs, a.batch_size, a.lr, patience=6)
            xt = b.test.x[:, :, 0].numpy(); yt = b.test.y[:, :, 0].numpy()
            rec["data"] = {"summary": b.summary(),
                           "naive_mean_mse": float((yt ** 2).mean()),
                           "naive_last_mse": float(((yt - xt[:, -1:]) ** 2).mean())}
            x = b.test.x[: a.n_explain].to(dev)
            causal = None
        fc.eval()

        E = HRX(fc).explain(x)

        # 1) 선행연구 표준 지표 (같은 self-vs-cross 논리)
        rec["standard"] = standard_horizon_gain(fc, x, E, n_steps=6)

        # 2) 우리 주 지표 (같은 자료에서 나란히)
        with torch.no_grad():
            pv = float(fc(x).var().item())
        d = horizon_resolved_deletion(fc, x, E, n_steps=8)
        rec["ours"] = {"gain_norm": d["gain_mean"] / max(pv, 1e-12),
                       "gain_mean": d["gain_mean"], "pred_var": pv}
        sh = horizon_shuffle_control(fc, x, E, n_steps=6)
        rec["ours"]["shuffle_margin_norm"] = sh["margin"] / max(pv, 1e-12)

        # 3) 정답이 있을 때만 가능한 지표
        if causal is not None:
            M = E.abs().mean(0)[..., 0].cpu().numpy()          # (H, L)
            C = causal.T.astype(bool)                          # (H, L)
            flat = np.broadcast_to(M.mean(0), M.shape)
            rec["ground_truth"] = {
                **{f"resolved_{k}": v for k, v in aup_aur(M, C).items()},
                **{f"agnostic_{k}": v for k, v in aup_aur(flat, C).items()},
                "resolved_auroc": auroc(M, C),
                "agnostic_auroc": auroc(flat, C),
                **horizon_agnostic_control(M, causal),
            }
        rec["status"] = "ok"
        del fc, E, x
        torch.cuda.empty_cache()
    except Exception as e:
        rec["status"] = "fail"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]

    with open(os.path.join(a.out, jid + ".json"), "w") as f:
        json.dump(jsonable(rec), f, ensure_ascii=False)
    print(f"[{rec['status']}] {jid}")


if __name__ == "__main__":
    main()
