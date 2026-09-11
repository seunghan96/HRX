#!/usr/bin/env python3
"""단일 실험 job 실행기.

한 job = (idea, model, dataset, L, H, depth, seed) 하나.
모델을 학습하고 해당 아이디어의 설명 방법을 돌린 뒤 JSON 결과를 저장한다.

사용:
    python3 experiments/run_exp.py --idea hrx --model BasicCNN \
        --dataset horizon_split --seq_len 96 --pred_len 96 --e_layers 2 --seed 0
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
from tsxai.synth import make_dataset
from tsxai.train import train_model
from tsxai.methods import HRX, TRACE, hrx_metrics
from tsxai.methods.baselines import BASELINES, run_baseline
from tsxai.methods.concepts import TSDict
from tsxai.methods.regime import RegimeLens, split_by_regime
from tsxai.eval import (
    horizon_resolved_auprc, horizon_agnostic_control, path_precision_recall,
    horizon_resolved_deletion, deletion_curve, path_consistency,
)
from tsxai.eval.metrics import pointwise_to_segments

IDEAS = ["hrx", "trace", "tsdict", "regime"]

# ---------------------------------------------------------------------------
# 저장 정책 (사용자 지시, 2026-07-28)
# ---------------------------------------------------------------------------
#   저장한다   : 성능 수치, 설명 평가 지표, 요약 통계, 그림 생성용 소형 배열
#   저장하지 않는다 : 모델 weight / checkpoint, 예측 시계열, 활성 텐서,
#                     설명 텐서 원본 (B×H×L×C)
#
# 이유: 이들은 **점수를 계산하는 데까지만** 필요하고, 계산이 끝나면 보관 가치가
#       없는데 용량만 계속 쌓인다. 학습된 가중치는 메모리에만 두고 프로세스가
#       끝나면 함께 사라진다 (train.py의 best_state는 디스크에 쓰지 않는다).
#
# 다시 필요하면 같은 seed로 재현하면 된다 — 모든 job이 seed로 완전 결정적이다.
# 새 지표를 추가할 때 텐서를 통째로 넣고 싶어지면, 그 대신 요약 통계
# (분위수, 곡선 몇 점, 평균±표준편차)를 저장할 것.
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------

def explain_taps(fc):
    """FFN/activation 계열 tap만 고른다 (뉴런 축이 명확한 지점)."""
    t = [k for k in fc.sites if k.endswith(".ffn") or k.endswith(".act")]
    return t or list(fc.sites)


def run_hrx(fc, ds, xb, args) -> dict:
    """IDEA-2: horizon-resolved 설명 + 기존 baseline 비교."""
    out = {}
    causal = ds.causal[0].numpy()                       # (L, H)

    for method in ["jacobian", "ig"]:
        E = HRX(fc, method=method, n_steps=16).explain(xb)       # (B,H,L,C)
        Em = E.abs().mean(dim=0)[..., 0].cpu().numpy()           # (H,L)
        m = horizon_resolved_auprc(Em, causal)
        ctrl = horizon_agnostic_control(Em, causal)      # ★ 공정한 대조군
        met = hrx_metrics(E)
        out[f"hrx_{method}"] = {
            **m, **ctrl,
            "rank_eff_raw": met["rank_eff"],
            "el_first": met["el_first"], "el_last": met["el_last"],
            "el_mean": met["el_mean"], "horizon_decay": met["horizon_decay"],
            "rank_eff": met["rank_eff"], "rank_ratio": met["rank_ratio"],
            "row_corr_mean": met["row_corr_mean"],
            "effective_lookback": met["effective_lookback"],
        }
        if method == "jacobian":
            d = horizon_resolved_deletion(fc, xb[:32], E[:32], n_steps=6)
            out["horizon_deletion"] = {
                "gain_mean": d["gain_mean"], "gain_rel": d["gain_rel"],
                "horizons": d["horizons"],
                "auc_self": d["auc_self"], "auc_cross": d["auc_cross"],
            }
            out["deletion_morf"] = deletion_curve(
                fc, xb[:32], E[:32].abs().sum(dim=1), n_steps=8, order="morf")["auc"]
            out["deletion_lerf"] = deletion_curve(
                fc, xb[:32], E[:32].abs().sum(dim=1), n_steps=8, order="lerf")["auc"]

    # 기존 baseline (horizon 축 없음) — marginal 비교
    causal_marg = causal.any(axis=1)
    E = HRX(fc, method="jacobian").explain(xb)
    hrx_marg = E.abs().mean(dim=0)[..., 0].cpu().numpy().sum(axis=0)
    out["baselines"] = {"HRX_marginal": path_precision_recall(hrx_marg, causal_marg)}
    for b in ["saliency", "grad_x_input", "ig", "occlusion", "tsr"]:
        try:
            s = run_baseline(b, fc, xb[:32]).abs().mean(dim=0)[..., 0].cpu().numpy()
            out["baselines"][b] = path_precision_recall(s, causal_marg)
        except Exception as e:
            out["baselines"][b] = {"error": f"{type(e).__name__}: {e}"}
    return out


def run_trace(fc, ds, xb, args) -> dict:
    """IDEA-1: path patching 기반 입력→feature→horizon 경로.

    v1의 곱셈 인수분해(A = alpha ⊗ beta)는 정답 AUPRC 0.27, horizon 이득 음수로
    실패했다. v2는 인수분해 없이 **매개효과를 직접 측정**한다 (TRACE.path_patch).
    비교를 위해 두 방식을 모두 보고한다.
    """
    taps = explain_taps(fc)
    out = {"taps": taps}
    xs = xb[:32]
    causal = ds.causal[0].numpy()

    for mode in ["shuffle", "resample", "mean"]:
        tr = TRACE(fc, taps=taps, n_segments=args.n_segments,
                   top_k_features=args.top_k, corrupt_mode=mode, seed=args.seed)

        r_path = tr.path_patch(xs, top_k=args.top_k)       # ★ v2
        seg = r_path.seg_bounds
        causal_seg = np.stack(
            [causal[t0:t1].any(axis=0) for t0, t1 in seg], axis=0)   # (n_seg, H)

        entry = {
            "path": {
                **horizon_agnostic_control(r_path.horizon_resolved().T, causal_seg),
                "mediated_fraction": r_path.mediated_fraction(),
            },
            "n_features": len(r_path.feat_index),
        }

        if mode == "shuffle":
            r_fac = tr.explain(xs)                          # v1 (비교용)
            entry["factorized"] = horizon_agnostic_control(
                r_fac.horizon_resolved().T, causal_seg)
            # Path Consistency — v1에서 결론이 나오지 않았던 지표. 경로 기반으로 재측정
            pcs = {}
            for b in ["saliency", "ig", "occlusion", "tsr"]:
                try:
                    d = run_baseline(b, fc, xs).abs().mean(dim=0)[..., 0].cpu().numpy()
                    pcs[b] = path_consistency(
                        r_path.input_importance(),
                        np.array([d[t0:t1].sum() for t0, t1 in seg]))
                except Exception as e:
                    pcs[b] = {"error": f"{type(e).__name__}: {e}"}
            entry["path_consistency"] = pcs

        out[f"mode_{mode}"] = entry

    # ★ 정확성 공리 — 선형 모델에서는 매개가 정확해야 한다
    if args.model == "BasicLinear":
        tr0 = TRACE(fc, taps=["proj.out"], n_segments=8, corrupt_mode="shuffle")
        r0 = tr0.path_patch(
            xs, feat_index=[("proj.out", h) for h in range(args.pred_len)])
        Am = np.abs(r0.A).mean(axis=0)
        Hh = Am.shape[0]
        diag = np.trace(Am) / Hh
        off = (Am.sum() - np.trace(Am)) / max(Hh * Hh - Hh, 1)
        out["axiom_linear"] = {
            "mediated_fraction": r0.mediated_fraction(),
            "diag_over_offdiag": float(diag / max(off, 1e-12)),
        }

    # ★ Superposition 리스크 점검
    tr = TRACE(fc, taps=taps, n_segments=4, top_k_features=args.top_k)
    beta, index = tr.compute_beta(xs)
    tot = np.abs(beta).sum(axis=1)

    with torch.no_grad():
        y0 = fc(xs)
        pv = float(y0.var().item())
        single_rel = []
        acts, _ = tr.tm.read(xs)
        for tap in tr.tm.names:
            a = acts[tap]
            d = tr.tm.feat_dim(tap) % a.dim()
            other = [i for i in range(a.dim()) if i != d]
            mv = a.mean(dim=other) if other else a
            for f in range(a.shape[d]):
                y1 = tr.tm.ablate(xs, tap, feats=f, value=mv[f].item())
                single_rel.append((y1 - y0).pow(2).mean().item() / max(pv, 1e-12))
    single_rel = np.asarray(single_rel)
    grp = tr.group_ablation(xs, beta, index)

    out["intervention_effect"] = {
        "beta_mean": float(tot.mean()),
        "beta_max_over_median": float(tot.max() / max(np.median(tot), 1e-12)),
        "n_features_total": int(len(index)),
        "single_rel_median": float(np.median(single_rel)),
        "single_rel_max": float(single_rel.max()),
        "frac_single_rel_gt_1e3": float((single_rel >= 1e-3).mean()),
        "frac_single_rel_gt_1e2": float((single_rel >= 1e-2).mean()),
        "group_ablation_rel": grp,
    }
    return out


def run_tsdict(fc, ds, xb, args) -> dict:
    """IDEA-3: 개념 사전 + Concept Coverage."""
    taps = explain_taps(fc)
    td = TSDict(fc, taps=taps, r2_threshold=args.r2_threshold,
                causal_threshold=args.causal_threshold)
    rep = td.build(xb[:256])
    return {
        "taps": taps,
        "coverage": rep.coverage,
        "coverage_curve": rep.coverage_curve(),
        "causal_rate": rep.causal_rate,
        "pred_var": rep.pred_var,
        "decodable_rate": rep.decodable_rate,
        "n_features": len(rep.feat_index),
        "concept_names": rep.concept_names,
        "max_r2_per_concept": rep.r2.max(axis=0),
        "mean_r2_per_concept": rep.r2.mean(axis=0),
        "n_labeled": int(rep.labeled_mask.sum()),
        "summary": rep.summary(),
        # universality 비교를 위해 프로파일 저장
        "concept_profile": rep.r2.max(axis=0),
    }


def run_regime(fc, ds, xb, args) -> dict:
    """IDEA-4: switching circuit 존재 여부."""
    taps = explain_taps(fc)
    xa, xbb = split_by_regime(ds, max_n=128)
    rl = RegimeLens(fc, taps=taps)
    rep = rl.diff(xa.to(fc.device), xbb.to(fc.device))
    lat = rl.detector_latency(xa[:64].to(fc.device), xbb[:64].to(fc.device))
    # 진단: switching=0 이 "진짜 null"인지 "임계 artifact"인지 구분하려면
    # delta/effect의 실제 분포를 봐야 한다.
    pct = [50, 75, 90, 95, 99, 100]
    return {
        "taps": taps,
        "switching_ratio": rep.switching_ratio,
        "switching_curve": rep.switching_curve(),
        "delta_pct": {str(q): float(np.percentile(rep.delta, q)) for q in pct},
        "effect_pct": {str(q): float(np.percentile(rep.effect, q)) for q in pct},
        "frac_delta_gt": {str(t): float((rep.delta >= t).mean())
                          for t in (0.01, 0.05, 0.1, 0.25, 0.5)},
        "frac_effect_gt": {str(t): float((rep.effect >= t).mean())
                           for t in (1e-5, 1e-4, 1e-3, 1e-2)},
        "pred_var": rep.pred_var,
        "shared_ratio": rep.shared_ratio,
        "n_features": len(rep.feat_index),
        "delta_mean": float(rep.delta.mean()),
        "effect_mean": float(rep.effect.mean()),
        "effect_max": float(rep.effect.max()),
        "detector_latency": lat["latency"],
        "detector_similarity": lat["similarity"],
        "detector_steps": lat["steps"],
        "summary": rep.summary(),
    }


RUNNERS = {"hrx": run_hrx, "trace": run_trace,
           "tsdict": run_tsdict, "regime": run_regime}


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--idea", required=True, choices=IDEAS)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--d_ff", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_samples", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--use_norm", type=int, default=0)
    p.add_argument("--noise_std", type=float, default=0.1)
    p.add_argument("--n_band", type=int, default=0,
                   help="multiband 생성기의 밴드 수 (rank 보정 실험용)")
    p.add_argument("--n_segments", type=int, default=12)
    p.add_argument("--top_k", type=int, default=48)
    p.add_argument("--r2_threshold", type=float, default=0.3)
    p.add_argument("--causal_threshold", type=float, default=1e-3)
    p.add_argument("--n_explain", type=int, default=128)
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    jid = (f"{args.idea}__{args.model}__{args.dataset}__L{args.seq_len}"
           f"_H{args.pred_len}_D{args.e_layers}_s{args.seed}"
           + (f"__{args.tag}" if args.tag else ""))
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, jid + ".json")

    rec = {
        "job_id": jid,
        "args": vars(args),
        "host": socket.gethostname(),
        "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "status": "running",
    }

    try:
        # 1) 데이터
        extra = {"n_band": args.n_band} if args.n_band else {}
        ds = make_dataset(args.dataset, n_samples=args.n_samples,
                          seq_len=args.seq_len, pred_len=args.pred_len,
                          n_channels=1, noise_std=args.noise_std, seed=args.seed,
                          **extra)
        # 정답 설명 행렬 자체의 유효 계수 — 측정 천장을 판정할 기준
        _c = ds.causal[0].numpy().T.astype(float)
        _c = _c / np.maximum(_c.sum(axis=1, keepdims=True), 1e-9)
        try:
            _s = np.linalg.svd(_c, compute_uv=False) ** 2
            gt_rank = float(_s.sum() ** 2 / max((_s ** 2).sum(), 1e-24))
        except Exception:
            gt_rank = float("nan")
        rec["data"] = {"summary": ds.summary(),
                       "causal_density": ds.causal_density,
                       "gt_rank_eff": gt_rank}

        # 2) 모델 + 학습
        cfg = make_config(seq_len=args.seq_len, pred_len=args.pred_len, enc_in=1,
                          d_model=args.d_model, d_ff=args.d_ff,
                          e_layers=args.e_layers, n_heads=args.n_heads,
                          dropout=0.0, use_norm=args.use_norm)
        fc = Forecaster.create(args.model, cfg, device=dev)
        tr = train_model(fc, ds, epochs=args.epochs, batch_size=args.batch_size,
                         lr=args.lr, patience=8, verbose=False)
        var = ds.y.var().item()
        rec["train"] = {
            "test_mse": tr.test_loss, "val_mse": tr.val_loss,
            "r2": 1 - tr.test_loss / max(var, 1e-12),
            "epochs": tr.epochs_run, "seconds": tr.seconds,
            "n_params": sum(p.numel() for p in fc.parameters()),
        }

        # 3) 설명
        xb = ds.x[: args.n_explain].to(dev)
        t0 = time.time()
        rec["result"] = RUNNERS[args.idea](fc, ds, xb, args)
        rec["explain_seconds"] = time.time() - t0
        rec["status"] = "ok"

    except Exception as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()

    rec["total_seconds"] = time.time() - t_start
    with open(out_path, "w") as f:
        json.dump(jsonable(rec), f, indent=1)
    print(f"[{rec['status']}] {jid}  ({rec['total_seconds']:.1f}s) -> {out_path}")
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
