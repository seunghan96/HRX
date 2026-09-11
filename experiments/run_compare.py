#!/usr/bin/env python3
"""★ 전면 비교 실험 — 기존 SOTA 포함, marginal vs horizon-resolved 양쪽.

이 스크립트가 답하려는 두 질문:

  Q1 (과제1) 기존 SOTA 시계열 XAI 대비 우리가 어디에 서는가?
             — Dynamask / ExtremalMask / ContraLSP 를 같은 프로토콜로 비교.

  Q2 (핵심 주장) 이득의 출처가 **추정기**인가 **horizon 축**인가?
             — 모든 방법에 horizon 축을 부여했을 때도 이득이 남는지 본다.
               남으면 축이 기여이고, 사라지면 추정기 문제다.

부수적으로 과제2(효과크기 조건)를 위해 데이터셋 통계도 함께 기록한다.

지표는 **MoRF − LeRF gap**을 쓴다. MoRF AUC 단독은 끝점이 공통이라 변별력이 없다
(실측: 서로 다른 마스크 4종이 0.0180±0.0001로 수렴).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tsxai import Forecaster, make_config
from tsxai.data import make_real_dataset
from tsxai.methods import HRX
from tsxai.methods.baselines import run_baseline, horizon_resolved
from tsxai.methods.sota import run_sota, sota_horizon_resolved
from tsxai.eval import (deletion_gap, horizon_resolved_deletion,
                        horizon_shuffle_control)
from experiments.run_real import train_real, jsonable

# marginal 비교 대상
MARGINAL = ["HRX", "saliency", "grad_x_input", "ig", "occlusion", "tsr",
            "dynamask", "extremal_mask", "contralsp"]
# horizon 축 부여가 가능한 대상
HORIZON = ["HRX", "saliency", "grad_x_input", "ig", "occlusion",
           "dynamask", "extremal_mask", "contralsp"]
SOTA = {"dynamask", "extremal_mask", "contralsp"}


def dataset_stats(bundle) -> dict:
    """과제2용 — 효과크기가 어느 조건에서 커지는지 볼 설명변수들."""
    x = bundle.test.x[:, :, 0].numpy()
    y = bundle.test.y[:, :, 0].numpy()
    z = x - x.mean(axis=1, keepdims=True)

    # 지배 주기의 스펙트럼 집중도
    sp = np.abs(np.fft.rfft(z, axis=1))
    sp = sp[:, 1:] if sp.shape[1] > 1 else sp
    conc = (sp.max(axis=1) / np.maximum(sp.sum(axis=1), 1e-9)).mean()

    # lag-1 자기상관
    a, b = z[:, :-1], z[:, 1:]
    ac1 = np.mean((a * b).sum(1) /
                  np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9))

    # 마지막 값 유지(naive) 대비 예측 난이도
    naive = np.repeat(x[:, -1:], y.shape[1], axis=1)
    naive_mse = float(((naive - y) ** 2).mean())

    # horizon 간 목표값 상관 — 낮을수록 horizon 별로 다른 정보가 필요
    yc = y - y.mean(axis=0, keepdims=True)
    with np.errstate(invalid="ignore"):
        cm = np.corrcoef(yc.T)
    off = cm[~np.eye(cm.shape[0], dtype=bool)]
    return {
        "spec_concentration": float(conc),
        "autocorr1": float(ac1),
        "naive_mse": naive_mse,
        "target_var": float(y.var()),
        "y_horizon_corr_mean": float(np.nanmean(off)),
        "y_horizon_corr_first_last": float(cm[0, -1]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--d_ff", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--use_norm", type=int, default=1)
    p.add_argument("--n_explain", type=int, default=32)
    p.add_argument("--max_train", type=int, default=12000)
    p.add_argument("--sota_iter", type=int, default=150)
    p.add_argument("--n_horizons", type=int, default=6)
    p.add_argument("--out", default="results_compare")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _ds = str(args.dataset).replace(":", "-")
    jid = (f"cmp__{args.model}__{_ds}__L{args.seq_len}_H{args.pred_len}"
           f"_D{args.e_layers}_s{args.seed}" + (f"__{args.tag}" if args.tag else ""))
    os.makedirs(args.out, exist_ok=True)
    rec = {"job_id": jid, "args": vars(args), "host": socket.gethostname(),
           "status": "running"}

    try:
        bundle = make_real_dataset(args.dataset, args.seq_len, args.pred_len,
                                   max_train=args.max_train)
        rec["data"] = {"summary": bundle.summary(), **dataset_stats(bundle)}

        cfg = make_config(seq_len=args.seq_len, pred_len=args.pred_len, enc_in=1,
                          d_model=args.d_model, d_ff=args.d_ff,
                          e_layers=args.e_layers, n_heads=args.n_heads,
                          dropout=0.0, use_norm=args.use_norm)
        fc = Forecaster.create(args.model, cfg, device=dev)
        tr = train_real(fc, bundle, args.epochs, args.batch_size, args.lr, patience=6)
        rec["train"] = {**tr, "naive_ratio":
                        tr["test_mse"] / max(rec["data"]["naive_mse"], 1e-12)}

        x = bundle.test.x[: args.n_explain].to(dev)
        H = args.pred_len
        hs = np.unique(np.linspace(0, H - 1, min(args.n_horizons, H))
                       .round().astype(int)).tolist()

        # ---------- Q1: marginal 비교 ----------
        marg = {}
        for name in MARGINAL:
            try:
                if name == "HRX":
                    imp = HRX(fc).explain(x).abs().sum(dim=1)
                elif name in SOTA:
                    imp = run_sota(name, fc, x, n_iter=args.sota_iter)
                else:
                    imp = run_baseline(name, fc, x)
                marg[name] = deletion_gap(fc, x, imp, n_steps=10)
            except Exception as e:
                marg[name] = {"error": f"{type(e).__name__}: {e}"}
        rec["marginal"] = marg

        # ---------- Q2: horizon 축 부여 후 비교 ----------
        # 스케일 불변화용 예측 분산
        with torch.no_grad():
            _pv = float(fc(x).var().item())
        rec["pred_var"] = _pv
        hor = {}
        for name in HORIZON:
            try:
                if name == "HRX":
                    E = HRX(fc).explain(x)                       # (B,H,L,C)
                    Ef = E.abs()
                else:
                    if name in SOTA:
                        Eb, _ = sota_horizon_resolved(
                            name, fc, x, horizons=hs, n_iter=args.sota_iter)
                    else:
                        Eb, _ = horizon_resolved(name, fc, x, horizons=hs)
                    Ef = torch.zeros(Eb.shape[0], H, Eb.shape[2], Eb.shape[3],
                                     device=Eb.device)
                    for i, h in enumerate(hs):
                        Ef[:, h] = Eb[:, i].abs()
                d = horizon_resolved_deletion(fc, x, Ef, n_steps=6, horizons=hs)
                hor[name] = {"gain_mean": d["gain_mean"],
                             "gain_norm": d["gain_mean"] / max(_pv, 1e-12),
                             "gain_rel": d["gain_rel"],
                             "frac_h_positive": float(np.mean(np.asarray(d["gain"]) > 0)),
                             "auc_self": d["auc_self"], "auc_cross": d["auc_cross"]}
                # 2026-08-10: 추정기별로도 shuffle 대조군을 잰다.
                #   지금까지 g_shuffled 와 g_margin 은 우리 기본 추정기에서만
                #   측정했다. 그런데 §3.3 은 g_own 이 "행이 성기다" 는 이유만으로도
                #   양수가 될 수 있어 margin 이 결정적이라고 논증한다. 추정기별
                #   표에 margin 이 없으면 그 논증이 우리 것에만 적용된다.
                #   auc_cross 는 shuffled 행이 아니라 horizon 평균 벡터이므로
                #   여기서 따로 구해야 한다.
                sc = horizon_shuffle_control(fc, x, Ef, n_steps=6, horizons=hs,
                                             n_repeat=1)
                hor[name].update({
                    "shuffle_real": sc["real"],
                    "shuffle_shuffled": sc["shuffled"],
                    "shuffle_margin": sc["margin"],
                    "shuffle_margin_norm": sc["margin"] / max(_pv, 1e-12),
                    "shuffled_norm": sc["shuffled"] / max(_pv, 1e-12),
                })
            except Exception as e:
                hor[name] = {"error": f"{type(e).__name__}: {e}"}
            finally:
                for _v in ("E", "Ef", "Eb"):
                    if _v in dir():
                        pass
                try:
                    del Ef
                except NameError:
                    pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        rec["horizon"] = hor
        rec["horizons"] = hs
        rec["status"] = "ok"

    except Exception as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()

    rec["total_seconds"] = time.time() - t0
    with open(os.path.join(args.out, jid + ".json"), "w") as f:
        json.dump(jsonable(rec), f, indent=1)
    print(f"[{rec['status']}] {jid} ({rec['total_seconds']:.1f}s)")
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
