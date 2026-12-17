<div align="center">

# Explaining Time Series Forecasting with Horizon-Resolved Attribution

**HRX: Horizon-Resolved eXplanation**

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-1f4e9c.svg)](https://arxiv.org/abs/2609.12639)
[![NeurIPS 2026 Workshop](https://img.shields.io/badge/NeurIPS%202026%20Workshop-XAI4Science-7b2cbf.svg)](https://arxiv.org/abs/2609.12639)
[![arXiv](https://img.shields.io/badge/arXiv-2609.12639-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.12639)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2609.12639)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Seunghan Lee, Jun Seo, Jaehoon Lee, Junhyeok Kang, Sangjun Han, Sungdong Yoo,<br>
Minjae Kim, Tae Yoon Lim, Dongwan Kang, Hwanil Choi, Soonyoung Lee, Wonbin Ahn

LG AI Research

</div>

Official code for the paper
[*Explaining Time Series Forecasting with Horizon-Resolved Attribution*](https://arxiv.org/abs/2609.12639),
accepted to **ICLR 2027** and the **NeurIPS 2026 Workshop on XAI4Science**.

---

## Different steps, different evidence

<div align="center">
<img src="assets/teaser.png" width="480" alt="Three forecast steps of one forecast, each relying on a different part of the lookback window.">
</div>

Most time series (TS) explanation methods return a *single* importance vector, which assumes
every predicted step depends on the *same* past values. That assumption does not hold: different
forecast steps read different parts of the lookback window.

**HRX** adds a **horizon axis** to the explanation, so that every forecast step gets its own
importance map. The explanation of a forecaster becomes a matrix `E ∈ R^(H × L)` — one row per
forecast step, one column per lookback position — instead of a vector in `R^L`.

<div align="center">
<img src="assets/matrix.png" width="820" alt="The explanation matrix E: one row per forecast step, compared with a single vector for the entire forecast.">

*A forecaster reads the input and outputs H steps, and HRX returns one row of E per step.*
</div>

HRX is a **plug-in**: it attaches to any differentiable forecaster and never modifies the TS
backbone.

---

## What is in this repository

HRX has three components, and each maps to code here.

| Component | What it does | Where |
|---|---|---|
| **Estimator** | Fills the `H × L` matrix out of a trained forecaster. Batched backward calls keep the cost well under one pass per forecast step. | [`tsxai/methods/hrx.py`](tsxai/methods/hrx.py) |
| **Evaluation protocol** | Scores a row by deleting the lookback positions it ranks highest and measuring how much *that one forecast step* moves. A shuffle control checks that a row belongs to its own step. | [`tsxai/eval/metrics.py`](tsxai/eval/metrics.py) |
| **Rank criterion** | The participation ratio of the singular values of `E`. It says *before any deletion sweep* whether the horizon axis is worth resolving on a given series. | [`tsxai/methods/hrx.py`](tsxai/methods/hrx.py) |

The evaluation protocol deletes the top-*k* lookback positions in two orders, by the step's own
row `E[h]` and by the shared vector `Ē`, and the gap between the two error curves is the gain.

<div align="center">
<img src="assets/protocol.png" width="820" alt="Evaluation protocol: deletion by the step's own row versus by the shared vector, and the gain between the two error curves.">
</div>

On real benchmarks, the explanation matrix changes with both the dataset and the backbone.

<div align="center">
<img src="assets/examples.png" width="820" alt="Explanation matrices across different datasets and different backbones.">

*Rows are forecast steps and columns are lookback positions.*
</div>

Supporting code:

| Path | Contents |
|---|---|
| `tsxai/registry.py`, `tsxai/taps.py` | Attach to a TS backbone and read gradients out of it without touching its code. |
| `tsxai/gradsafe.py` | Rewrites in-place normalization out of place so autograd can differentiate it. |
| `tsxai/methods/baselines.py`, `sota.py` | Saliency, gradient × input, integrated gradients, occlusion, Dynamask, ExtremalMask, ContraLSP — each ported to forecasting and made horizon-resolved. |
| `tsxai/synth/generator.py` | Six synthetic generators with a constructed ground truth, including the `sparsenull` negative control and the `plantrank` rank calibration. |
| `tsxai/models/` | Minimal architectures (Linear / CNN / Transformer) and the zero-shot foundation-model wrappers. |
| `experiments/` | The runners behind the paper's tables. |
| `tests/` | Unit and pipeline tests. |

---

## Setup

```bash
git clone https://github.com/seunghan96/HRX.git
cd HRX
pip install -r requirements.txt
```

The backbones come from [Time-Series-Library](https://github.com/thuml/Time-Series-Library),
which is expected next to this repository:

```bash
git clone https://github.com/thuml/Time-Series-Library.git
```

`tsxai/config.py` resolves it as `<project root>/Time-Series-Library`, so the layout is

```
HRX/
├── tsxai/
├── experiments/
└── Time-Series-Library/     ← cloned separately
```

Datasets are the ones TSLib ships (ETT, Electricity, Traffic, Weather, Exchange, Solar, PEMS).
Place them under `dataset/` following the TSLib instructions.

---

## Quick start

**Synthetic data, where the answer is known.** The generator fixes which lookback positions
each forecast step truly reads, so the recovered matrix can be scored against a ground truth.

```bash
python experiments/run_exp.py --idea hrx \
    --model DLinear --dataset sparseshift \
    --seq_len 96 --pred_len 96 --seed 0
```

**Real benchmarks.** No ground truth exists here, so the protocol measures faithfulness — how
much a single forecast step moves when the positions its own row ranks highest are deleted.

```bash
python experiments/run_real.py --idea hrx \
    --model PatchTST --dataset electricity \
    --seq_len 336 --pred_len 192 --seed 0
```

Every run writes a JSON of metrics and summary statistics. Model weights and predicted series
are **not** stored.

### Using HRX in your own code

```python
import torch
from tsxai import build_model, make_config, Forecaster
from tsxai.methods import HRX, hrx_metrics
from tsxai.eval import horizon_resolved_deletion, horizon_shuffle_control

cfg = make_config(seq_len=336, pred_len=192, enc_in=1, model="PatchTST")
fc  = Forecaster(build_model("PatchTST", cfg), cfg, name="PatchTST")   # train it first

x = torch.randn(8, cfg.seq_len, cfg.enc_in)

E = HRX(fc).explain(x)          # (B, H, L, C) — one importance map per forecast step
hrx_metrics(E)                  # effective rank, effective lookback, horizon decay

own      = horizon_resolved_deletion(fc, x, E)   # each step scored by its own row
shuffled = horizon_shuffle_control(fc, x, E)     # the same step scored by another step's row
```

`HRX(fc, method=...)` accepts `"jacobian"` (default, one backward call per chunk of steps),
`"ig"`, or `"smoothgrad"`. `chunk` sets how many forecast steps share one backward call and
trades memory for time.

---

## Experiment runners

| Script | Question it answers |
|---|---|
| `run_exp.py` | Does the recovered matrix match a **constructed ground truth** on synthetic data? |
| `run_real.py` | Does the horizon axis hold on **real benchmarks**, across backbones and settings? |
| `run_mech.py` | Is the matrix **low-dimensional**, and does the measured rank track a planted one? |
| `run_compare.py` | Does the gain survive when the estimator is swapped for **another attribution method**? |
| `run_standard.py` | Does it hold under the **metrics of prior works** (Comprehensiveness, AOPC, Sufficiency, Insertion)? |
| `run_fm.py` | Does it hold for **zero-shot foundation models** that never saw the series? |
| `run_cost.py` | What does each estimator **cost** once the horizon axis is resolved? |

`exp_registry.py` and `backbone_order.py` fix the experiment grid and the backbone ordering used
throughout the paper.

---

## Tests

```bash
pytest tests/
```

---

## Citation

If you find this work useful, please cite the paper.

```bibtex
@inproceedings{lee2027explaining,
  title={Explaining Time Series Forecasting with Horizon-Resolved Attribution},
  author={Lee, Seunghan and Seo, Jun and Lee, Jaehoon and Kang, Junhyeok and Han, Sangjun and Yoo, Sungdong and Kim, Minjae and Lim, Tae Yoon and Kang, Dongwan and Choi, Hwanil and Lee, Soonyoung and Ahn, Wonbin},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

An earlier version was presented at the NeurIPS 2026 Workshop on XAI4Science.

```bibtex
@inproceedings{lee2026explaining,
  title={Explaining Time Series Forecasting with Horizon-Resolved Attribution},
  author={Lee, Seunghan and Seo, Jun and Lee, Jaehoon and Kang, Junhyeok and Han, Sangjun and Yoo, Sungdong and Kim, Minjae and Lim, Tae Yoon and Kang, Dongwan and Choi, Hwanil and Lee, Soonyoung and Ahn, Wonbin},
  booktitle={NeurIPS 2026 Workshop on XAI4Science},
  note={arXiv:2609.12639},
  year={2026}
}
```

## Acknowledgements

The backbones and data pipeline build on
[Time-Series-Library](https://github.com/thuml/Time-Series-Library).

## License

[MIT](LICENSE)
