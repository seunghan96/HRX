"""전체 파이프라인 통합 테스트 (합성 → 학습 → HRX → TRACE → 평가).

실행:  python3 tests/test_pipeline.py
빠른 확인용이므로 데이터/에폭을 작게 잡는다.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tsxai import Forecaster, make_config
from tsxai.synth import make_dataset
from tsxai.train import train_model
from tsxai.methods import HRX, TRACE, hrx_metrics
from tsxai.methods.baselines import run_baseline
from tsxai.eval import (
    horizon_resolved_auprc, path_precision_recall, deletion_curve,
    horizon_resolved_deletion, path_consistency,
)
from tsxai.eval.metrics import pointwise_to_segments

ok_all = True


def check(label, cond, extra=""):
    global ok_all
    if not cond:
        ok_all = False
    print(f"   [{'PASS' if cond else 'FAIL'}] {label}{(' — ' + extra) if extra else ''}")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    L, H = 48, 24

    # ---------------------------------------------------------------
    print("\n### 1. 합성 데이터 생성기")
    for gname in ["seasonal", "trend", "spike", "horizon_split", "regime", "mixed"]:
        ds = make_dataset(gname, n_samples=64, seq_len=L, pred_len=H, n_channels=1)
        gt, con, prm = ds.ground_truth(0)
        check(f"{gname:14s} {ds.summary().split('(')[1][:-1]}",
              ds.x.shape == (64, L, 1) and gt.shape == (L, H)
              and 0 < ds.causal_density < 1)

    # ---------------------------------------------------------------
    print("\n### 2. HRX 공리 A1 — 선형 모델 closed-form 정확성")
    cfg_lin = make_config(seq_len=L, pred_len=H, enc_in=1, use_norm=0)
    fc = Forecaster.create("BasicLinear", cfg_lin, device=dev)
    # 학습 없이도 A1은 성립해야 한다 (가중치가 무엇이든)
    with torch.no_grad():
        fc.model.proj.weight.normal_(0, 0.1)
    x = torch.randn(8, L, 1, device=dev)
    r = HRX(fc, method="jacobian").check_linear_axiom(x)
    check("A1: Jacobian == 학습된 가중치", r["passed"] > 0,
          f"max_abs_err={r['max_abs_err']:.3e}")
    check("A1: 설명이 입력 독립 (선형이므로)", r["across_sample_std"] < 1e-5,
          f"std={r['across_sample_std']:.3e}")

    # 정규화를 켜면 일반적으로 비선형이 되어 설명이 입력 의존적이어야 한다.
    #
    # ★ 다만 유도해 보면 흥미로운 예외가 있다. instance norm + 선형 사상에서
    #   ∂y_h/∂x_j = W_hj - (1/L)Σ_t W_ht + 1/L + b_h·z_j/L
    #   z에 의존하는 두 항이 서로 상쇄되고 **bias 항만 남는다.**
    #   따라서 bias=0이면 정규화가 있어도 Jacobian이 입력과 무관하다.
    #   (BasicLinear의 기본 초기화는 bias=0 → 이 퇴화 케이스에 해당)
    #   → 입력 의존성을 보려면 bias도 0이 아니어야 한다.
    cfg_n = make_config(seq_len=L, pred_len=H, enc_in=1, use_norm=1)
    fc_n = Forecaster.create("BasicLinear", cfg_n, device=dev)
    with torch.no_grad():
        fc_n.model.proj.weight.normal_(0, 0.1)
        fc_n.model.proj.bias.zero_()
    E_zero_b = HRX(fc_n).explain(x)
    check("instance norm + bias=0 이면 여전히 입력 독립 (해석적 예측)",
          E_zero_b.std(dim=0).max().item() < 1e-6,
          f"std={E_zero_b.std(dim=0).max().item():.3e}")

    with torch.no_grad():
        fc_n.model.proj.bias.normal_(0, 0.5)
    E_n = HRX(fc_n).explain(x)
    check("instance norm + bias≠0 이면 입력 의존적",
          E_n.std(dim=0).max().item() > 1e-6,
          f"std={E_n.std(dim=0).max().item():.3e}")

    # ---------------------------------------------------------------
    print("\n### 3. 학습 (horizon_split — 단기/장기 근거가 다른 데이터)")
    ds = make_dataset("horizon_split", n_samples=1500, seq_len=L, pred_len=H,
                      n_channels=1, k_recent=6, far_end=L // 2)
    print(f"   {ds.summary()}")
    results = {}
    for mname in ["BasicLinear", "BasicCNN", "BasicTransformer"]:
        cfg = make_config(seq_len=L, pred_len=H, enc_in=1,
                          d_model=32, d_ff=64, e_layers=2, n_heads=4,
                          dropout=0.0, use_norm=0)
        f = Forecaster.create(mname, cfg, device=dev)
        res = train_model(f, ds, epochs=25, batch_size=64, lr=1e-3,
                          patience=5, verbose=False)
        var = ds.y.var().item()
        r2 = 1 - res.test_loss / var
        check(f"{mname:17s} test_mse={res.test_loss:.5f}  R2={r2:.3f}  "
              f"({res.epochs_run}ep, {res.seconds:.1f}s)", r2 > 0.5)
        results[mname] = f

    # ---------------------------------------------------------------
    print("\n### 4. HRX 설명 vs 정답 causal mask")
    xb = ds.x[:32].to(dev)
    causal = ds.causal[0].numpy()          # (L, H) — 이 생성기는 샘플 간 동일 구조
    for mname, f in results.items():
        E = HRX(f, method="jacobian").explain(xb)        # (B, H, L, C)
        Em = E.abs().mean(dim=0)[..., 0].cpu().numpy()   # (H, L)
        m = horizon_resolved_auprc(Em, causal)
        met = hrx_metrics(E)
        check(f"{mname:17s} AUPRC joint={m['auprc_joint']:.3f} "
              f"marginal={m['auprc_marginal']:.3f} | "
              f"EL(h0)={met['el_first']:.0f} EL(hH)={met['el_last']:.0f} "
              f"rank_eff={met['rank_eff']:.2f} rowcorr={met['row_corr_mean']:.3f}",
              m["auprc_joint"] > 0.1)

    # ---------------------------------------------------------------
    print("\n### 5. 기존 baseline (horizon 축 없음) 과의 비교")
    f = results["BasicTransformer"]
    causal_marg = causal.any(axis=1)                      # (L,)
    E = HRX(f).explain(xb)
    Em = E.abs().mean(dim=0)[..., 0].cpu().numpy()
    hrx_marg = Em.sum(axis=0)
    pr = path_precision_recall(hrx_marg, causal_marg)
    print(f"   HRX(marginal)     F1={pr['f1']:.3f}")
    for bname in ["saliency", "grad_x_input", "ig", "occlusion"]:
        s = run_baseline(bname, f, xb).abs().mean(dim=0)[..., 0].cpu().numpy()
        p = path_precision_recall(s, causal_marg)
        print(f"   {bname:17s} F1={p['f1']:.3f}")
    check("baseline 실행 완료", True)

    # ---------------------------------------------------------------
    print("\n### 6. horizon-resolved deletion (신규 프로토콜)")
    d = horizon_resolved_deletion(f, xb[:16], E[:16], n_steps=6)
    check(f"gain_mean={d['gain_mean']:.5f} (>0 이면 horizon 분해가 유효)",
          np.isfinite(d["gain_mean"]))
    dc = deletion_curve(f, xb[:16], E[:16].abs().sum(dim=1), n_steps=6)
    check(f"deletion AUC={dc['auc']:.5f}", np.isfinite(dc["auc"]))

    # ---------------------------------------------------------------
    print("\n### 7. TRACE (입력→feature→horizon)")
    for mname in ["BasicCNN", "BasicTransformer"]:
        f = results[mname]
        taps = [t for t in f.sites if t.endswith(".act") or t.endswith(".ffn")]
        tr = TRACE(f, taps=taps, n_segments=8, top_k_features=16,
                   corrupt_mode="shuffle")
        out = tr.explain(xb[:16])
        check(f"{mname:17s} {out.summary()}",
              out.A.ndim == 3 and np.isfinite(out.A).all()
              and out.A.sum() > 0)

        # Path Consistency: 경로 경유 입력 중요도 vs 직접 측정
        direct = run_baseline("occlusion", f, xb[:16], window=max(1, L // 8))
        direct = direct.abs().mean(dim=0)[..., 0].cpu().numpy()
        direct_seg = pointwise_to_segments(direct, out.seg_bounds)
        pc = path_consistency(out.input_importance(), direct_seg)
        print(f"      PathConsistency: pearson={pc['pearson']:.3f} "
              f"spearman={pc['spearman']:.3f}")

        # 주변화가 shape 규약을 지키는지
        check(f"{mname:17s} 주변화 shape",
              out.input_importance().shape == (len(out.seg_bounds),)
              and out.horizon_resolved().shape == (len(out.seg_bounds), H))

    print("\n" + "=" * 66)
    print("ALL PASS" if ok_all else "SOME FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
