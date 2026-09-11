#!/usr/bin/env python3
"""사전학습 예측기(foundation model) 실험 — 학습 없이 설명만 본다.

run_real.py 와 다른 점
----------------------
학습 단계가 없다. 모델은 받은 그대로 쓰고, 예측 성능도 zero-shot 으로 잰다.
그래서 이 실험이 답하는 질문이 다르다.

    run_real.py   이 데이터로 **학습한** 모델이 horizon 마다 다른 근거를 쓰는가
    run_fm.py     **한 번도 이 데이터를 못 본** 모델도 그러한가

두 번째가 참이면 horizon 축은 특정 학습 절차의 부산물이 아니라 예측 과제
자체에 속한다는 뜻이 된다. 본문의 주장을 가장 크게 넓히는 실험이다.

주의
----
사전학습 모델은 성능이 좋을 것이라고 가정하면 안 된다. zero-shot 이라 어떤
계열에서는 평균 예측만도 못하다. 그래서 여기서도 순진한 기준선(평균/마지막
값)을 함께 재고, 기준선을 못 이긴 경우를 따로 표시한다. 기준선을 못 이기는
모델의 설명은 잡음을 설명하는 것이다.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tsxai.data.real import (GIFT_DOMAIN, RealDataset, domain_of,
                             parse_name)
from tsxai.eval import (deletion_curve, horizon_resolved_deletion,
                        horizon_shuffle_control)
from tsxai.eval.standard import standard_horizon_gain, standard_suite
from tsxai.methods import HRX, hrx_metrics
from tsxai.methods.baselines import run_baseline
from tsxai.models.foundation import (BATCHING, DISPLAY, FOUNDATION_MODELS,
                                     build_foundation)


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bool, int, float, str)) or o is None:
        return o
    return str(o)


@torch.no_grad()
def zero_shot_error(fc, ds, batch: int = 64, max_n: int = 512) -> dict:
    """zero-shot 예측 오차와 순진한 기준선을 함께 잰다."""
    n = min(len(ds), max_n)
    se, se_mean, se_last, cnt = 0.0, 0.0, 0.0, 0
    for i in range(0, n, batch):
        x = ds.x[i:i + batch].to(fc.device)
        y = ds.y[i:i + batch].to(fc.device)
        p = fc(x)
        se += (p - y).pow(2).sum().item()
        se_mean += y.pow(2).sum().item()               # 표준화되어 평균은 0
        se_last += (y - x[:, -1:]).pow(2).sum().item()
        cnt += y.numel()
    mse = se / cnt
    return {"test_mse": mse, "naive_mean_mse": se_mean / cnt,
            "naive_last_mse": se_last / cnt, "n_eval": n,
            "beats_naive": bool(mse < min(se_mean, se_last) / cnt),
            "skill": 1.0 - mse / max(se_mean / cnt, 1e-12)}


def explain_batched(fc, xb, chunk: int, batch: int) -> torch.Tensor:
    """설명을 작은 배치로 나눠 구한다.

    jacobian 은 배치를 ``chunk`` 배로 불려 한 번에 backward 하므로, 실제
    메모리는 ``batch x chunk`` 개 계열에 비례한다. 사전학습 모델은 backbone 이
    커서 이 곱을 제한하지 않으면 L=512, H=192 에서 바로 OOM 이 난다.
    나눠서 구한 결과를 이어 붙인 값은 한 번에 구한 것과 같다.
    """
    hx = HRX(fc, method="jacobian", chunk=chunk)
    parts = []
    for i in range(0, xb.shape[0], batch):
        parts.append(hx.explain(xb[i:i + batch]).cpu())
        torch.cuda.empty_cache()
    return torch.cat(parts, dim=0)


def analyze(fc, xb, args) -> dict:
    """본 실험(run_real.analyze_hrx)과 **같은 지표**를 같은 순서로 잰다."""
    out = {}
    E = explain_batched(fc, xb, args.chunk, args.explain_batch)   # (B,H,L,C)
    out["structure"] = {k: v for k, v in hrx_metrics(E).items()
                        if k in ("rank_eff", "rank_ratio", "row_corr_mean",
                                 "el_first", "el_last", "el_mean",
                                 "horizon_decay", "effective_lookback")}

    nb = args.n_metric
    with torch.no_grad():
        pv = float(fc(xb[:nb]).var().item())
    out["pred_var"] = pv

    d = horizon_resolved_deletion(fc, xb[:nb], E[:nb], n_steps=args.n_steps)
    out["horizon_deletion"] = {
        "gain_norm": d["gain_mean"] / max(pv, 1e-12),
        "gain_mean": d["gain_mean"], "gain_rel": d["gain_rel"],
        "horizons": d["horizons"], "auc_self": d["auc_self"],
        "auc_cross": d["auc_cross"],
        "frac_h_positive": float(np.mean(np.asarray(d["gain"]) > 0)),
    }
    sc = horizon_shuffle_control(fc, xb[:nb], E[:nb], n_steps=args.n_steps)
    sc["margin_norm"] = sc["margin"] / max(pv, 1e-12)
    sc["real_norm"] = sc["real"] / max(pv, 1e-12)
    out["shuffle_control"] = sc

    # 선행연구가 쓰던 지표로도 같은 대조를 한다
    out["standard"] = standard_horizon_gain(fc, xb[:nb], E[:nb],
                                            n_steps=args.n_steps)

    imp = E.abs().sum(dim=1)
    out["deletion"] = {
        "morf": deletion_curve(fc, xb[:nb], imp[:nb], n_steps=args.n_steps,
                               order="morf")["auc"],
        "lerf": deletion_curve(fc, xb[:nb], imp[:nb], n_steps=args.n_steps,
                               order="lerf")["auc"],
    }

    out["baseline_deletion"] = {}
    for b in ["saliency", "grad_x_input", "ig", "occlusion"]:
        try:
            s = run_baseline(b, fc, xb[:nb])
            out["baseline_deletion"][b] = {
                "morf": deletion_curve(fc, xb[:nb], s, n_steps=args.n_steps,
                                       order="morf")["auc"],
                "lerf": deletion_curve(fc, xb[:nb], s, n_steps=args.n_steps,
                                       order="lerf")["auc"]}
        except Exception as e:
            out["baseline_deletion"][b] = {"error": f"{type(e).__name__}: {e}"}
    out["baseline_deletion"]["HRX"] = out["deletion"]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=FOUNDATION_MODELS)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_explain", type=int, default=64)
    p.add_argument("--n_metric", type=int, default=32)
    p.add_argument("--n_steps", type=int, default=8)
    p.add_argument("--chunk", type=int, default=8,
                   help="한 backward 로 처리할 horizon 수 (메모리 조절)")
    p.add_argument("--explain_batch", type=int, default=8,
                   help="설명을 구할 때 한 번에 넣는 계열 수")
    p.add_argument("--max_eval", type=int, default=2000)
    p.add_argument("--out", default="results_fm")
    p.add_argument("--tag", default="")
    a = p.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 계열 이름에 공백이나 콜론이 들어 있는 데이터가 있다. 큐의 job_id
    # (cluster.fm_job_id) 와 **같은 규칙**으로 바꿔야 "이미 끝났는지" 검사가 맞는다.
    _ds = re.sub(r"\s+", "_", str(a.dataset).replace(":", "-"))
    jid = (f"fm__{a.model}__{_ds}__L{a.seq_len}_H{a.pred_len}_s{a.seed}"
           + (f"__{a.tag}" if a.tag else ""))
    os.makedirs(a.out, exist_ok=True)
    rec = {"job_id": jid, "args": vars(a), "host": socket.gethostname(),
           "foundation": True, "display": DISPLAY[a.model],
           "domain": domain_of(a.dataset),
           "gift_domain": GIFT_DOMAIN.get(parse_name(a.dataset)[0], ""),
           "status": "running"}

    try:
        # 학습을 하지 않으므로 test 분할만 만든다. 3분할을 다 만들면 val 이
        # 전체의 10% 밖에 안 되어, 짧은 계열에서 창을 못 만들고 job 전체가
        # 실패한다. test 는 train 통계로 표준화되므로 값은 그대로다.
        test = RealDataset(a.dataset, a.seq_len, a.pred_len, "test",
                           max_samples=a.max_eval)
        rec["data"] = {"summary": test.summary(), "n_test": len(test)}

        fc = build_foundation(a.model, a.seq_len, a.pred_len, device=dev)
        # 어댑터가 공식 API 와 같은 값을 내는지 매 job 마다 확인한다.
        # 이 검사를 통과하지 못한 결과는 그 모델의 설명이 아니다.
        rec["adapter"] = fc.verify()
        if not rec["adapter"]["passed"]:
            raise RuntimeError(f"어댑터 검증 실패: {rec['adapter']}")
        if hasattr(fc, "patch_check"):
            rec["adapter"]["patch_check"] = fc.patch_check

        rec["zero_shot"] = zero_shot_error(fc, test)

        # 모델마다 그래프 크기가 크게 달라 배치를 고정하면 어떤 모델은 OOM 이
        # 나고 어떤 모델은 GPU 를 놀린다. 실측값을 모델별로 둔다.
        eb, ch = BATCHING.get(a.model, (a.explain_batch, a.chunk))
        a.explain_batch, a.chunk = eb, ch
        rec["batching"] = {"explain_batch": eb, "chunk": ch}

        xb = test.x[: a.n_explain].to(dev)
        rec["n_explain_used"] = int(xb.shape[0])
        te = time.time()
        rec["result"] = analyze(fc, xb, a)
        rec["explain_seconds"] = time.time() - te
        rec["status"] = "ok"
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()

    rec["total_seconds"] = time.time() - t0
    with open(os.path.join(a.out, jid + ".json"), "w") as f:
        json.dump(jsonable(rec), f, indent=1)
    print(f"[{rec['status']}] {jid} ({rec['total_seconds']:.1f}s)")
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
