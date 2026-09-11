#!/usr/bin/env python3
"""① 메커니즘 — horizon 이득이 **언제** 나타나는지 예측할 수 있는가.

문제:
    실데이터에서 이득이 electricity(+0.182)·weather(+0.120)에 몰려 있고
    ETTm1(+0.001)·exchange(+0.002)에서는 거의 없다. "2개 데이터에서만 되는 것"으로
    보이면 논문이 약해진다.

가설:
    이득의 크기는 데이터의 **주기 구조 다중성**으로 결정된다.
    주기가 여러 개면 horizon 마다 어느 주기에 정렬되는지가 달라져 근거가 갈라진다.
    electricity 는 일간+주간 이중 주기를 갖는 유일한 데이터다.

두 갈래로 검증한다:
    (a) 관찰  실데이터의 풍부한 성질을 재고 gain 과의 관계를 회귀로 본다.
    (b) 인과  합성 ``multiperiod`` 생성기로 **주기 개수만** 1→4 로 바꾸며
             gain 이 따라 오르는지 본다. 다른 조건은 전부 고정.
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
from tsxai.synth import make_dataset
from tsxai.methods import HRX, hrx_metrics
from tsxai.eval import horizon_resolved_deletion, horizon_shuffle_control
from tsxai.train import train_model
from experiments.run_real import train_real, jsonable


def rich_stats(x: np.ndarray) -> dict:
    """가설 검증에 필요한 데이터 성질. ``x``: (N, L)"""
    z = x - x.mean(axis=1, keepdims=True)
    L = z.shape[1]
    sp = np.abs(np.fft.rfft(z, axis=1))
    sp = sp[:, 1:] if sp.shape[1] > 1 else sp
    p = sp / np.maximum(sp.sum(axis=1, keepdims=True), 1e-12)

    # ★ 핵심 가설 변수: 유의한 주파수 봉우리가 몇 개인가
    #   스펙트럼 엔트로피의 지수 = "실효 주파수 개수"
    ent = -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1)
    n_eff_freq = float(np.exp(ent).mean())

    # 상위 봉우리 몇 개가 에너지의 절반을 담는가
    srt = np.sort(p, axis=1)[:, ::-1]
    cum = np.cumsum(srt, axis=1)
    n_half = float((cum < 0.5).sum(axis=1).mean() + 1)

    # 다중 스케일성: 저/중/고 주파수 대역 에너지 분포의 균등도
    b = np.array_split(np.arange(p.shape[1]), 3)
    band = np.stack([p[:, i].sum(axis=1) for i in b], axis=1)
    band = band / np.maximum(band.sum(axis=1, keepdims=True), 1e-12)
    band_entropy = float(np.exp(-(band * np.log(np.maximum(band, 1e-12))).sum(axis=1)).mean())

    # ★ 핵심 재설계: 엔트로피는 "스펙트럼이 퍼진 정도"이지 "뚜렷한 주기 개수"가 아니다.
    #   노이즈가 많으면 엔트로피가 커져 부호가 뒤집힌다(실측 r=-0.10).
    #   여기서는 **국소 최대이면서 주변보다 충분히 두드러진** 봉우리를 직접 센다.
    def n_prominent(pp, k_ratio=3.0, min_share=0.02):
        """이웃보다 k_ratio 배 이상 높고 전체 에너지의 min_share 이상인 봉우리 수."""
        cnt = []
        for row in pp:
            n = len(row)
            if n < 5:
                cnt.append(0.0); continue
            med = np.median(row) + 1e-12
            loc = (row[1:-1] > row[:-2]) & (row[1:-1] > row[2:])
            strong = (row[1:-1] > k_ratio * med) & (row[1:-1] > min_share)
            cnt.append(float((loc & strong).sum()))
        return float(np.mean(cnt))

    n_prom = n_prominent(p)

    # ACF 기반 주기 개수 — 자기상관의 유의한 봉우리 (주기성의 직접 증거)
    def n_acf_peaks(zz, max_lag=None, thr=0.2):
        L2 = zz.shape[1]
        ml = max_lag or min(L2 // 2, 200)
        cnt = []
        for row in zz:
            v = row - row.mean()
            d = float((v * v).sum()) + 1e-12
            ac = np.array([float((v[:-l] * v[l:]).sum()) / d for l in range(1, ml)])
            if len(ac) < 3:
                cnt.append(0.0); continue
            loc = (ac[1:-1] > ac[:-2]) & (ac[1:-1] > ac[2:]) & (ac[1:-1] > thr)
            cnt.append(float(loc.sum()))
        return float(np.mean(cnt))

    n_acf = n_acf_peaks(z[: min(len(z), 128)])

    a, bb = z[:, :-1], z[:, 1:]
    ac1 = float(np.mean((a * bb).sum(1) /
                np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(bb, axis=1), 1e-12)))
    top_frac = float(srt[:, 0].mean())
    return {
        "n_prominent_peaks": n_prom,        # ← 재설계된 주 가설 변수
        "n_acf_peaks": n_acf,               # ← 주기성의 직접 증거
        "n_eff_freq": n_eff_freq,
        "n_peaks_half_energy": n_half,
        "band_entropy": band_entropy,       # ← 다중 스케일성
        "spec_top_frac": top_frac,
        "autocorr1": ac1,
        "series_std": float(z.std()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["real", "synth"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n_period", type=int, default=0, help="synth multiperiod 전용")
    p.add_argument("--rank", type=int, default=0, help="synth plantrank 전용")
    p.add_argument("--seq_len", type=int, default=192)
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
    p.add_argument("--n_samples", type=int, default=6000)
    p.add_argument("--noise_std", type=float, default=0.1)
    p.add_argument("--n_explain", type=int, default=64)
    p.add_argument("--max_train", type=int, default=12000)
    p.add_argument("--out", default="results_mech")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nm = args.dataset + (f"P{args.n_period}" if args.n_period else "") \
         + (f"R{args.rank}" if args.rank else "")
    jid = (f"mech__{args.mode}__{args.model}__{nm}__L{args.seq_len}_H{args.pred_len}"
           f"_s{args.seed}" + (f"__{args.tag}" if args.tag else ""))
    os.makedirs(args.out, exist_ok=True)
    rec = {"job_id": jid, "args": vars(args), "host": socket.gethostname(),
           "status": "running"}

    try:
        cfg = make_config(seq_len=args.seq_len, pred_len=args.pred_len, enc_in=1,
                          d_model=args.d_model, d_ff=args.d_ff,
                          e_layers=args.e_layers, n_heads=args.n_heads,
                          dropout=0.0, use_norm=args.use_norm)
        fc = Forecaster.create(args.model, cfg, device=dev)

        if args.mode == "real":
            b = make_real_dataset(args.dataset, args.seq_len, args.pred_len,
                                  max_train=args.max_train)
            rec["train"] = train_real(fc, b, args.epochs, args.batch_size,
                                      args.lr, patience=6)
            xb = b.test.x[: args.n_explain].to(dev)
            rec["stats"] = rich_stats(b.test.x[:, :, 0].numpy())
            rec["gt_rank"] = None
        else:
            extra = {}
            if args.n_period:
                extra["n_period"] = args.n_period
            if args.rank:
                extra["rank"] = args.rank
            ds = make_dataset(args.dataset, n_samples=args.n_samples,
                              seq_len=args.seq_len, pred_len=args.pred_len,
                              n_channels=1, noise_std=args.noise_std,
                              seed=args.seed, **extra)
            tr = train_model(fc, ds, epochs=args.epochs,
                             batch_size=args.batch_size, lr=args.lr,
                             patience=8, verbose=False)
            rec["train"] = {"test_mse": tr.test_loss, "val_mse": tr.val_loss,
                            "epochs": tr.epochs_run, "seconds": tr.seconds}
            xb = ds.x[: args.n_explain].to(dev)
            rec["stats"] = rich_stats(ds.x[:, :, 0].numpy())
            # 참 rank 를 생성기가 직접 준다면 그것을 쓴다. 인과 마스크는 이진화
            # 되어 있어 rank 정보를 잃는다 (실측: 설계 4/12/24 가 마스크 기준으로
            # 2.09/2.20/2.27 로 뭉개진다).
            _p = (ds.params[0] if getattr(ds, "params", None) else {}) or {}
            if _p.get("rank_true") is not None:
                rec["gt_rank"] = float(_p["rank_true"])
                rec["gt_rank_source"] = "jacobian"
            else:
                c = ds.causal[0].numpy().T.astype(float)
                c = c / np.maximum(c.sum(axis=1, keepdims=True), 1e-9)
                sv = np.linalg.svd(c, compute_uv=False) ** 2
                rec["gt_rank"] = float(sv.sum() ** 2 / max((sv ** 2).sum(), 1e-24))
                rec["gt_rank_source"] = "mask"

        E = HRX(fc).explain(xb)
        met = hrx_metrics(E)
        d = horizon_resolved_deletion(fc, xb, E, n_steps=8)
        sc = horizon_shuffle_control(fc, xb, E, n_steps=8)
        with torch.no_grad():
            pv = float(fc(xb).var().item())
        rec["result"] = {
            "gain_mean": d["gain_mean"], "gain_rel": d["gain_rel"],
            # ★ 스케일 불변 지표 — 절대 gain 은 타깃 분산에 비례해 커지므로
            #   생성기/데이터 간 비교에는 반드시 정규화된 값을 써야 한다.
            "gain_norm": d["gain_mean"] / max(pv, 1e-12),
            "shuffle_margin_norm": sc["margin"] / max(pv, 1e-12),
            "pred_var": pv,
            "frac_h_positive": float(np.mean(np.asarray(d["gain"]) > 0)),
            "rank_eff": met["rank_eff"], "row_corr_mean": met["row_corr_mean"],
            "el_first": met["el_first"], "el_last": met["el_last"],
            "shuffle_real": sc["real"], "shuffle_shuffled": sc["shuffled"],
            "shuffle_margin": sc["margin"],
        }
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
