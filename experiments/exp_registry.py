#!/usr/bin/env python3
"""실험 현황을 세어 ``EXPERIMENTS.md`` 의 표를 다시 쓴다.

왜 필요한가
-----------
"그 실험 어디까지 됐지" 를 물을 때마다 디렉터리를 세는 것은 낭비이고, 손으로 적어
두면 곧 어긋난다. 결과 파일에서 직접 세어 문서에 박는다.

수치(gain 등)는 여기서 다루지 않는다. 그쪽은 ``paper_numbers.py`` 의 몫이다.
여기는 **얼마나 돌았는가** 만 본다.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (키, 결과 디렉터리, 백본 인자 이름, 데이터셋 인자 이름)
SPECS = [
    ("real", "results_real", "model", "dataset"),
    ("compare", "results_compare", "model", "dataset"),
    ("std", "results_std", "model", "dataset"),
    ("mv", "results_mv", "model", "dataset"),
    ("fm", "results_fm", "model", "dataset"),
    ("mech", "results_mech", "model", "dataset"),
    ("cost", "results_cost", "model", "dataset"),
    ("gtm", "results_gtm", "model", "synth"),
]


def scan(d, mk, dk):
    n = bad = 0
    ms, ds = set(), set()
    for f in glob.glob(os.path.join(ROOT, d, "*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            bad += 1
            continue
        if r.get("status") != "ok":
            bad += 1
            continue
        n += 1
        a = r.get("args") or {}
        if a.get(mk):
            ms.add(str(a[mk]))
        if a.get(dk):
            ds.add(str(a[dk]).split(":")[0])
    return n, bad, len(ms), len(ds)


def queues():
    out = []
    for q in sorted(glob.glob(os.path.join(ROOT, "runs_*", "q*"))
                    + glob.glob(os.path.join(ROOT, "runs_auto", "r*"))):
        t = len(os.listdir(os.path.join(q, "todo"))) if os.path.isdir(os.path.join(q, "todo")) else 0
        d = len(os.listdir(os.path.join(q, "done"))) if os.path.isdir(os.path.join(q, "done")) else 0
        if t or d:
            out.append((os.path.relpath(q, ROOT), t, d))
    return out


def main():
    rows = ["| 실험 | 성공 run | 실패/미완 | 백본 | 데이터셋 |",
            "|---|---|---|---|---|"]
    tot = 0
    for key, d, mk, dk in SPECS:
        if not os.path.isdir(os.path.join(ROOT, d)):
            continue
        n, bad, nm, nd = scan(d, mk, dk)
        tot += n
        rows.append(f"| {key} | {n:,} | {bad:,} | {nm} | {nd} |")
    rows.append(f"| **합계** | **{tot:,}** | | | |")

    qs = queues()
    if qs:
        rows += ["", "### 큐", "", "| 큐 | 남은 일 | 완료 |", "|---|---|---|"]
        for q, t, d in qs:
            rows.append(f"| `{q}` | {t:,} | {d:,} |")

    cases = glob.glob(os.path.join(ROOT, "paper", "cases", "*.png"))
    rows += ["", f"정성 분석 후보 그림 {len(cases)}장 (`paper/cases/`)."]

    body = "\n".join(rows)
    p = os.path.join(ROOT, "EXPERIMENTS.md")
    t = open(p).read()
    a = t.index("<!-- STATUS:BEGIN -->") + len("<!-- STATUS:BEGIN -->")
    b = t.index("<!-- STATUS:END -->")
    open(p, "w").write(t[:a] + "\n" + body + "\n" + t[b:])
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
