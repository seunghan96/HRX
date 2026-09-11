#!/usr/bin/env python3
"""설명 비용 측정 — 논문 비용 표용.

측정 대상은 **설명 1회를 만드는 데 드는 시간**이다. 학습 시간은 뺀다.
기준선은 forward 1회다. 모든 방법을 같은 배치, 같은 GPU, 같은 예열 조건에서 잰다.

주의:
    GPU 는 비동기라 `torch.cuda.synchronize()` 없이 재면 커널 대기열만 잰다.
    또한 첫 호출은 커널 컴파일과 메모리 할당이 섞여 실제보다 몇 배 느리다.
    따라서 예열 2회를 버리고 3회 반복의 중앙값을 쓴다.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tsxai import Forecaster, make_config
from tsxai.data import make_real_dataset
from tsxai.methods import HRX
from tsxai.methods.baselines import horizon_resolved
from tsxai.methods.sota import sota_horizon_resolved
from experiments.run_real import train_real, jsonable

# 비교표의 비용 열을 최대한 채운다. 별도 학습이 필요 없는 방법은 전부 잰다.
# 논문의 비용 표(table_methods_cost)에 실리는 여덟 가지만 잰다
# (2026-08-11). 예전에는 smoothgrad, tsr, wintsr, window_shap, ts_lime 과 축을
# 부여한 *_hr 판본까지 쟀는데, 어느 것도 논문에 나오지 않으면서 한 job 시간의
# 대부분을 차지했다 (window_shap 만 forward 의 828배, dynamask_hr 은 1450배).
# 되살리려면 --all-methods 를 준다.
GRAD = ["HRX", "saliency", "grad_x_input", "ig", "occlusion"]
GRAD_EXTRA = ["smoothgrad", "tsr", "wintsr", "window_shap", "ts_lime"]
SOTA = ["dynamask", "extremal_mask", "contralsp"]


def timed(fn, warmup=2, reps=3):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="PatchTST")
    ap.add_argument("--dataset", default="ETTh1")
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--pred_len", type=int, default=96)
    ap.add_argument("--e_layers", type=int, default=2)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--d_ff", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--use_norm", type=int, default=1)
    ap.add_argument("--max_train", type=int, default=6000)
    ap.add_argument("--n_explain", type=int, default=32)
    ap.add_argument("--n_horizons", type=int, default=6)
    ap.add_argument("--sota_iter", type=int, default=150)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_cost"))
    ap.add_argument("--tag", default="COST")
    ap.add_argument("--all-methods", action="store_true",
                    help="논문에 안 실리는 방법과 *_hr 판본까지 전부 잰다")
    a = ap.parse_args()

    jid = f"cost__{a.model}__{a.dataset}__L{a.seq_len}_H{a.pred_len}_s{a.seed}__{a.tag}"
    os.makedirs(a.out, exist_ok=True)
    rec = {"job_id": jid, "args": vars(a), "host": socket.gethostname()}

    try:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        bundle = make_real_dataset(a.dataset, a.seq_len, a.pred_len,
                                   max_train=a.max_train)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = make_config(seq_len=a.seq_len, pred_len=a.pred_len, enc_in=1,
                          d_model=a.d_model, d_ff=a.d_ff, e_layers=a.e_layers,
                          n_heads=a.n_heads, dropout=0.0, use_norm=a.use_norm)
        fc = Forecaster.create(a.model, cfg, device=dev)
        rec["train"] = train_real(fc, bundle, a.epochs, a.batch_size, a.lr, patience=6)
        x = bundle.test.x[: a.n_explain].to(dev)

        hs = np.linspace(0, a.pred_len - 1, a.n_horizons).astype(int).tolist()
        cost = {}

        with torch.no_grad():
            cost["forward"] = timed(lambda: fc(x))

        hrx = HRX(fc, method="jacobian")
        cost["HRX_full"] = timed(lambda: hrx.explain(x))

        # 공정 비교: 기존 방법들은 hs 안의 6개 시점만 설명한다.
        # HRX 는 기본이 전 시점(H=96)이므로 같은 6개만 뽑는 판본도 함께 잰다.
        def hrx_subset():
            with fc.grad_mode(x):
                for h in hs:
                    xr = x.detach().requires_grad_(True)
                    torch.autograd.grad(fc(xr)[:, h].sum(), xr)
        cost["HRX"] = timed(hrx_subset)

        # ★ 각 방법이 **원래 내놓는 것**을 만드는 비용을 잰다.
        #   선행 방법은 벡터 하나(marginal)를, HRX 는 행렬 전체를 내놓는다.
        #   선행 방법에만 horizon 축을 억지로 부여해 재면 6배로 부풀려져,
        #   "우리가 싸다"는 결론이 측정 방식 때문에 생긴 것이 된다.
        from tsxai.methods.baselines import run_baseline
        from tsxai.methods.sota import run_sota
        for m in GRAD[1:] + (GRAD_EXTRA if a.all_methods else []):
            cost[m] = timed(lambda m=m: run_baseline(m, fc, x))
        for m in SOTA:
            cost[m] = timed(lambda m=m: run_sota(m, fc, x, n_iter=a.sota_iter))

        # 참고: horizon 축까지 부여했을 때의 비용. 논문에 싣지 않으므로 기본은 끈다.
        if a.all_methods:
            for m in ("saliency", "grad_x_input", "ig", "occlusion"):
                cost[m + "_hr"] = timed(
                    lambda m=m: horizon_resolved(m, fc, x, horizons=hs))
            for m in SOTA:
                cost[m + "_hr"] = timed(lambda m=m: sota_horizon_resolved(
                    m, fc, x, horizons=hs, n_iter=a.sota_iter))

        base = cost["forward"]
        rec["cost_seconds"] = cost
        rec["cost_rel_forward"] = {k: v / base for k, v in cost.items()}
        rec["n_explain"] = a.n_explain
        rec["status"] = "ok"

        # 무거운 것은 남기지 않는다 (weight/예측값 저장 금지)
        del fc, hrx, x
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        rec["status"] = "fail"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]

    with open(os.path.join(a.out, jid + ".json"), "w") as f:
        json.dump(jsonable(rec), f, ensure_ascii=False)
    print(json.dumps({k: rec.get(k) for k in ("job_id", "status", "cost_rel_forward")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
