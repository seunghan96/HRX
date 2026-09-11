#!/usr/bin/env python3
"""실제 벤치마크 실험 — 정답 설명이 없는 조건에서의 평가.

합성 실험(run_exp.py)과 결정적으로 다른 점:
    실데이터에는 causal mask 가 없으므로 **AUPRC 류를 쓸 수 없다.**
    대신 faithfulness 로만 평가한다. 그래서 여기서 나오는 결론은
    "설명이 정답과 얼마나 맞는가"가 아니라
    "설명이 모델의 실제 의존성을 얼마나 반영하는가"이다.

핵심 질문 (합성에서는 물을 수 없었던 것):
    실제 forecaster는 horizon 마다 정말 다른 근거를 쓰는가?
    쓴다면 얼마나? — horizon-resolved deletion gain 이 그 답이다.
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
import torch.nn as nn
from torch.utils.data import DataLoader

from tsxai import Forecaster, make_config
from tsxai.data import make_real_dataset
from tsxai.methods import HRX, TRACE, hrx_metrics
from tsxai.methods.baselines import run_baseline
from tsxai.methods.concepts import TSDict
from tsxai.eval import (deletion_curve, horizon_resolved_deletion,
                        horizon_shuffle_control, horizon_offset_control,
                        horizon_rank_sweep, path_consistency)
from tsxai.eval.metrics import pointwise_to_segments
from tsxai.train import evaluate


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


def train_real(fc, bundle, epochs, batch_size, lr, patience, verbose=False):
    """실데이터 3분할로 학습 (합성용 train_model 과 분할 방식이 다르다)."""
    tl = DataLoader(bundle.train, batch_size=batch_size, shuffle=True)
    vl = DataLoader(bundle.val, batch_size=batch_size)
    xl = DataLoader(bundle.test, batch_size=batch_size)
    opt = torch.optim.Adam(fc.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    crit = nn.MSELoss()
    best, best_state, bad, ep = float("inf"), None, 0, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        fc.train()
        for x, y in tl:
            x, y = x.to(fc.device), y.to(fc.device)
            opt.zero_grad(set_to_none=True)
            loss = crit(fc(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fc.parameters(), 5.0)
            opt.step()
        v = evaluate(fc, vl)
        sched.step(v)
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in fc.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        fc.load_state_dict(best_state)
    return dict(val_mse=best, test_mse=evaluate(fc, xl),
                epochs=ep, seconds=time.time() - t0)


# ---------------------------------------------------------------------------

def analyze_hrx(fc, xb, args):
    """★ 핵심: 실데이터에서 horizon 분해가 실제로 유효한가."""
    out = {}
    E = HRX(fc, method="jacobian").explain(xb)               # (B,H,L,C)
    met = hrx_metrics(E)
    out["structure"] = {
        "rank_eff": met["rank_eff"], "rank_ratio": met["rank_ratio"],
        "row_corr_mean": met["row_corr_mean"],
        "el_first": met["el_first"], "el_last": met["el_last"],
        "el_mean": met["el_mean"], "horizon_decay": met["horizon_decay"],
        "effective_lookback": met["effective_lookback"],
    }
    # 정답이 없으므로 faithfulness 가 유일한 근거
    d = horizon_resolved_deletion(fc, xb[:64], E[:64], n_steps=8)
    # ★ 스케일 불변화 필수.
    #   절대 gain 은 예측 분산에 비례해 커진다. 정규화하지 않으면
    #   "분산이 큰 데이터가 이득이 크다"를 "이 데이터가 특별하다"로 오독한다.
    #   실측: 절대 gain 기준 순위(electricity>weather>...)와 정규화 기준 순위
    #   (exchange>ETTm2>electricity>...)가 완전히 다르다.
    with torch.no_grad():
        _pv = float(fc(xb[:64]).var().item())
    out["pred_var"] = _pv
    out["horizon_deletion"] = {
        "gain_norm": d["gain_mean"] / max(_pv, 1e-12),
        "gain_mean": d["gain_mean"], "gain_rel": d["gain_rel"],
        "horizons": d["horizons"], "auc_self": d["auc_self"],
        "auc_cross": d["auc_cross"],
        # horizon 별로 이득이 양수인 비율 — 평균만 보면 놓치는 것
        "frac_h_positive": float(np.mean(np.asarray(d["gain"]) > 0)),
    }
    # ★ horizon 대응 섞기 대조 — gain 이 대응에서 오는지 판정
    out["shuffle_control"] = horizon_shuffle_control(fc, xb[:64], E[:64], n_steps=8)
    out["shuffle_control"]["margin_norm"] = \
        out["shuffle_control"]["margin"] / max(_pv, 1e-12)
    out["shuffle_control"]["real_norm"] = \
        out["shuffle_control"]["real"] / max(_pv, 1e-12)

    # ★ 거리별 margin — 무작위 순열은 "먼 step 끼리 다르다"만 검증한다.
    #   인접 step 도 다른지는 고정 오프셋으로만 물을 수 있다 (리뷰 대응).
    if int(getattr(args, "offset_control", 0)):
        oc = horizon_offset_control(fc, xb[:64], E[:64], n_steps=8)
        oc["margin_norm"] = [m / max(_pv, 1e-12) for m in oc["margin"]]
        out["offset_control"] = oc

    # ★ rank-r 근사가 gain 을 복원하는가 — 저차원 주장의 핵심 검사.
    if int(getattr(args, "rank_sweep", 0)):
        rs = horizon_rank_sweep(fc, xb[:64], E[:64], n_steps=8)
        rs["gain_norm"] = [g / max(_pv, 1e-12) for g in rs["gain"]]
        rs["gain_full_norm"] = rs["gain_full"] / max(_pv, 1e-12)
        out["rank_sweep"] = rs

    imp = E.abs().sum(dim=1)
    out["deletion"] = {
        "morf": deletion_curve(fc, xb[:64], imp[:64], n_steps=10, order="morf")["auc"],
        "lerf": deletion_curve(fc, xb[:64], imp[:64], n_steps=10, order="lerf")["auc"],
    }

    # 기존 방법과의 faithfulness 비교 (정답이 없으니 이게 유일한 공정 비교)
    out["baseline_deletion"] = {}
    for b in ["saliency", "grad_x_input", "ig", "occlusion", "tsr"]:
        try:
            s = run_baseline(b, fc, xb[:64])
            out["baseline_deletion"][b] = {
                "morf": deletion_curve(fc, xb[:64], s, n_steps=10, order="morf")["auc"],
                "lerf": deletion_curve(fc, xb[:64], s, n_steps=10, order="lerf")["auc"],
            }
        except Exception as e:
            out["baseline_deletion"][b] = {"error": f"{type(e).__name__}: {e}"}
    out["baseline_deletion"]["HRX"] = out["deletion"]
    return out


def analyze_trace(fc, xb, args):
    taps = [t for t in fc.sites if t.endswith(".ffn") or t.endswith(".act")] \
        or list(fc.sites)
    xs = xb[:32]
    tr = TRACE(fc, taps=taps, n_segments=args.n_segments,
               top_k_features=args.top_k, corrupt_mode="shuffle", seed=args.seed)
    r = tr.path_patch(xs, top_k=args.top_k)
    seg = r.seg_bounds

    pcs = {}
    for b in ["saliency", "ig", "occlusion", "tsr"]:
        try:
            d = run_baseline(b, fc, xs).abs().mean(dim=0)[..., 0].cpu().numpy()
            pcs[b] = path_consistency(
                r.input_importance(),
                np.array([d[t0:t1].sum() for t0, t1 in seg]))
        except Exception as e:
            pcs[b] = {"error": f"{type(e).__name__}: {e}"}

    beta, index = tr.compute_beta(xs)
    grp = tr.group_ablation(xs, beta, index)
    with torch.no_grad():
        y0 = fc(xs)
        pv = float(y0.var().item())
        single = []
        acts, _ = tr.tm.read(xs)
        for tap in tr.tm.names:
            a = acts[tap]
            dd = tr.tm.feat_dim(tap) % a.dim()
            other = [i for i in range(a.dim()) if i != dd]
            mv = a.mean(dim=other) if other else a
            for f in range(a.shape[dd]):
                y1 = tr.tm.ablate(xs, tap, feats=f, value=mv[f].item())
                single.append((y1 - y0).pow(2).mean().item() / max(pv, 1e-12))
    single = np.asarray(single)
    return {
        "taps": taps,
        "path_consistency": pcs,
        "mediated_fraction": r.mediated_fraction(),
        "n_features": len(r.feat_index),
        "group_ablation_rel": grp,
        "single_rel_median": float(np.median(single)),
        "single_rel_max": float(single.max()),
        "frac_single_rel_gt_1e2": float((single >= 1e-2).mean()),
    }


def analyze_tsdict(fc, xb, args):
    taps = [t for t in fc.sites if t.endswith(".ffn") or t.endswith(".act")] \
        or list(fc.sites)
    td = TSDict(fc, taps=taps, r2_threshold=args.r2_threshold,
                causal_threshold=args.causal_threshold)
    rep = td.build(xb[:256])
    return {
        "taps": taps, "coverage": rep.coverage,
        "coverage_curve": rep.coverage_curve(),
        "decodable_rate": rep.decodable_rate,
        "n_features": len(rep.feat_index),
        "concept_names": rep.concept_names,
        "max_r2_per_concept": rep.r2.max(axis=0),
    }


ANALYZERS = {"hrx": analyze_hrx, "trace": analyze_trace, "tsdict": analyze_tsdict}

# 설명 계산에서 메모리를 많이 쓰는 모델 (encoder-decoder / 긴 시퀀스 attention).
# GPU 를 여러 워커가 공유하므로 이들은 설명 배치를 줄인다.
HEAVY_MODELS = {"Autoformer", "FEDformer", "Informer", "Reformer", "Transformer",
                "Crossformer", "Pyraformer", "MultiPatchFormer", "TimesNet",
                "Nonstationary_Transformer", "MICN", "SCINet", "MSGNet",
                "MambaSimple", "Pyraformer"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--idea", required=True, choices=list(ANALYZERS))
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--d_ff", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offset_control", type=int, default=0)
    p.add_argument("--rank_sweep", type=int, default=0)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--use_norm", type=int, default=1)
    p.add_argument("--n_segments", type=int, default=12)
    p.add_argument("--top_k", type=int, default=48)
    p.add_argument("--r2_threshold", type=float, default=0.3)
    p.add_argument("--causal_threshold", type=float, default=1e-3)
    p.add_argument("--n_explain", type=int, default=128)
    p.add_argument("--max_train", type=int, default=20000)
    p.add_argument("--out", default="results_real")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # dataset 이 "finance:AAPL" 처럼 콜론을 담을 수 있다. 큐가 만드는 job_id
    # (cluster.job_id) 와 **같은 규칙**으로 바꿔야 "이미 끝났는지" 검사가 맞는다.
    _ds = str(args.dataset).replace(":", "-")
    jid = (f"{args.idea}__{args.model}__{_ds}__L{args.seq_len}"
           f"_H{args.pred_len}_D{args.e_layers}_s{args.seed}"
           + (f"__{args.tag}" if args.tag else ""))
    os.makedirs(args.out, exist_ok=True)
    rec = {"job_id": jid, "args": vars(args), "host": socket.gethostname(),
           "real": True, "status": "running"}

    try:
        bundle = make_real_dataset(args.dataset, args.seq_len, args.pred_len,
                                   max_train=args.max_train)
        # ★ 순진한 기준선을 반드시 함께 기록한다.
        #   설명은 **예측력이 있는 모델**에 대해서만 뜻이 있다. 모델이 평균이나
        #   마지막 값보다 못하면, 그 설명은 잡음을 설명하는 것이고 gain_norm 은
        #   pred_var 가 작아지는 만큼 부풀려진다.
        #   실제로 finance_ret 에서 모델 test_mse 0.884 가 평균 예측 0.886 과
        #   같은데도 gain_norm 이 +0.39 로 크게 나왔다. 기준선이 없으면 이것을
        #   "금융에서 효과가 더 크다"로 오독하게 된다.
        _xt = bundle.test.x[:, :, 0].numpy()
        _yt = bundle.test.y[:, :, 0].numpy()
        rec["data"] = {"summary": bundle.summary(),
                       "n_train": len(bundle.train), "n_test": len(bundle.test),
                       "naive_mean_mse": float((_yt ** 2).mean()),
                       "naive_last_mse": float(((_yt - _xt[:, -1:]) ** 2).mean())}
        del _xt, _yt

        cfg = make_config(seq_len=args.seq_len, pred_len=args.pred_len, enc_in=1,
                          d_model=args.d_model, d_ff=args.d_ff,
                          e_layers=args.e_layers, n_heads=args.n_heads,
                          dropout=0.0, use_norm=args.use_norm)
        fc = Forecaster.create(args.model, cfg, device=dev)
        # 학습 시 OOM 방지 — GPU 를 여러 워커가 공유하므로 무거운 모델은 배치를 줄인다
        bs = args.batch_size
        if args.model in HEAVY_MODELS:
            bs = max(8, bs // 4)
        if args.seq_len >= 336 or args.pred_len >= 336:
            bs = max(8, bs // 2)
        rec["batch_size_used"] = bs
        tr = train_real(fc, bundle, args.epochs, bs, args.lr, patience=6)
        var = bundle.test.y.var().item()
        rec["train"] = {**tr, "r2": 1 - tr["test_mse"] / max(var, 1e-12),
                        "n_params": sum(q.numel() for q in fc.parameters())}

        n_ex = args.n_explain
        if args.model in HEAVY_MODELS:
            n_ex = max(8, n_ex // 4)
        if args.pred_len >= 336:
            n_ex = max(8, n_ex // 2)
        xb = bundle.test.x[: n_ex].to(dev)
        rec["n_explain_used"] = n_ex
        te = time.time()
        rec["result"] = ANALYZERS[args.idea](fc, xb, args)
        rec["explain_seconds"] = time.time() - te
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
