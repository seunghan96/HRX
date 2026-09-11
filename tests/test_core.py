"""코어(Forecaster / TapManager) smoke test.

실행:  python3 tests/test_core.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from tsxai import Forecaster, make_config, list_models
from tsxai.registry import promote_activations, build_model

MODELS = ["DLinear", "iTransformer", "PatchTST", "TimesNet", "TiDE", "Transformer"]

ok_all = True


def check(label, cond, extra=""):
    global ok_all
    mark = "PASS" if cond else "FAIL"
    if not cond:
        ok_all = False
    print(f"   [{mark}] {label}{(' — ' + extra) if extra else ''}")
    return cond


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}  torch={torch.__version__}")
    print(f"TSLib models available: {len(list_models())}")

    B, L, H, C = 4, 96, 48, 3
    cfg = make_config(seq_len=L, pred_len=H, enc_in=C, d_model=32, d_ff=64,
                      e_layers=2, n_heads=4, dropout=0.0)
    x = torch.randn(B, L, C, device=dev)

    for name in MODELS:
        print(f"\n=== {name} ===")
        try:
            fc = Forecaster.create(name, cfg, device=dev)
            fc.eval()
        except Exception as e:
            check("build", False, f"{type(e).__name__}: {e}")
            continue

        # 1) forward shape
        try:
            with torch.no_grad():
                y = fc(x)
            check("forward shape", tuple(y.shape) == (B, H, C), str(tuple(y.shape)))
            check("finite output", bool(torch.isfinite(y).all()))
        except Exception as e:
            check("forward", False, f"{type(e).__name__}: {e}")
            continue

        print(f"   marks used: {fc._use_marks} | taps: {list(fc.sites)}")

        if not fc.sites:
            check("has taps", False, "tap 지점 없음")
            continue

        tm = fc.taps()

        # 2) activation 읽기
        try:
            with torch.no_grad():
                acts, y2 = tm.read(x)
            check("read: 모든 tap 수집", set(acts) == set(tm.names),
                  f"수집={sorted(acts)}")
            check("read: forward 불변", torch.allclose(y, y2, atol=1e-6))
            for n, a in acts.items():
                print(f"      {n:<14} {tuple(a.shape)}  feat_dim={tm.feat_dim(n)} "
                      f"-> n_feat={a.shape[tm.feat_dim(n)]}")
        except Exception as e:
            check("read", False, f"{type(e).__name__}: {e}")
            continue

        # 3) identity patch = 출력 불변 (hook 경로 무결성 검증)
        try:
            with torch.no_grad():
                y3 = tm.run_patched(x, {n: (lambda t: t) for n in tm.names})
            check("identity patch 무해", torch.allclose(y, y3, atol=1e-6),
                  f"max|Δ|={(y - y3).abs().max().item():.3e}")
        except Exception as e:
            check("identity patch", False, f"{type(e).__name__}: {e}")

        # 4) ablation 이 출력을 실제로 바꾸는가 (인과성 sanity check)
        try:
            tap0 = tm.names[-1]
            nfeat = acts[tap0].shape[tm.feat_dim(tap0)]
            with torch.no_grad():
                y4 = tm.ablate(x, tap0, feats=list(range(min(8, nfeat))), value=0.0)
            delta = (y - y4).abs().mean().item()
            check(f"ablate({tap0}) 효과 있음", delta > 1e-8, f"mean|Δy|={delta:.3e}")
        except Exception as e:
            check("ablate", False, f"{type(e).__name__}: {e}")

        # 5) 다른 입력의 activation 이식 → 출력이 바뀌어야 함
        try:
            x_src = torch.randn(B, L, C, device=dev)
            with torch.no_grad():
                src_acts, _ = tm.read(x_src)
                y5 = tm.patch_from(x, src_acts, taps=[tm.names[-1]])
            delta = (y - y5).abs().mean().item()
            check("patch_from 효과 있음", delta > 1e-8, f"mean|Δy|={delta:.3e}")
        except Exception as e:
            check("patch_from", False, f"{type(e).__name__}: {e}")

        # 6) gradient 가 입력까지 흐르는가 (HRX 전제)
        try:
            xg = x.clone().requires_grad_(True)
            yg = fc(xg)
            yg[:, 0, 0].sum().backward()
            g = xg.grad
            check("input gradient 존재", g is not None and g.abs().sum().item() > 0,
                  f"|g|sum={g.abs().sum().item():.3e}" if g is not None else "grad=None")
        except Exception as e:
            check("gradient", False, f"{type(e).__name__}: {e}")

    # 7) 미등록 모델 자동 tap 발견
    print("\n=== auto-discovery (미등록 아키텍처) ===")
    try:
        m = build_model("TSMixer", cfg)
        promote_activations(m)
        fc = Forecaster(m, cfg, name="TSMixer", device=dev, promote_act=False)
        fc.eval()
        with torch.no_grad():
            y = fc(x)
        check("TSMixer forward", tuple(y.shape) == (B, H, C), str(tuple(y.shape)))
        check("auto tap 발견", len(fc.sites) > 0, f"{list(fc.sites)}")
        if fc.sites:
            tm = fc.taps()
            with torch.no_grad():
                acts, _ = tm.read(x)
            check("auto tap 읽기", len(acts) == len(tm.names))
    except Exception as e:
        check("auto-discovery", False, f"{type(e).__name__}: {e}")

    print("\n" + ("=" * 60))
    print("ALL PASS" if ok_all else "SOME FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
