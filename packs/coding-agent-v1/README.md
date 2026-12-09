---
license: mit
library_name: cdengine
tags:
  - safetensors
  - routing
  - bayesian-irt
  - llm-router
  - agent-routing
  - calibration
  - zig
  - wasm
---

# CDE-Cortex-1 (`coding-agent-v1`)

First published domain pack of [**CDEngine (Calibrated Decision Engine)**](https://github.com/thundron/CDEngine) — a tiny, open-world decision & calibration engine that **decides which AI coding models to call** (it does not write code itself).

- **Hugging Face Model:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)
- **Source Code, Zig/WASM Core & Test Suite:** [`github.com/thundron/CDEngine`](https://github.com/thundron/CDEngine)
- **Pack Specs:** `52,712` packed weights across `17` tensors (`~180 KB` `.safetensors` + `14.5 KB` zero-import WebAssembly core), calibrated on `76` public models across `15` AI labs through Dec 2026

This pack ships in **both** native Hugging Face **`.safetensors`** format (`model.safetensors` + `config.json`) and portable zero-dependency **WebAssembly + JSON** (`router-core.wasm` + `router-encoder.json` + `router-arms.json`), running identically in Python, Node.js, browsers, Cloudflare Workers, or native C/Rust/Zig binaries.

## How CDE-Cortex-1 Works

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

Instead of hardcoding a fixed list of models, `CDE-Cortex-1` separates **how hard a coding task is** ($b(x)$ and 16 interpretable axes $\phi(x)$ covering language, concurrency, memory safety, and task structure) from **each AI model's skill and uncertainty** ($\alpha_a, \theta_a, \Sigma_a$):

1. **Per-task model matching:** Routes across languages and task profiles — beating a simple model-average baseline even when calling only 1 AI per task on multi-language pools.
2. **Cheap-first, cross-lab fallback:** Tries an affordable AI first, checks tests, and only falls back to a stronger AI from a **different lab** when needed — exploiting real cross-lab error diversity to beat both single-model costs and same-model 2-try ceilings.
3. **Silent wrong-patch risk forecasting:** Separately predicts when a failing model is likely to submit a plausible-looking broken patch instead of stopping cleanly, so orchestrators can require stronger tests or safer models.
4. **Live onboarding for brand-new AI labs:** Any new model starts from a neutral, price-blind, lab-blind prior and learns its skill profile live from just **12 spread-out test tasks** — no retraining required.

## Files Included

| File | Purpose |
| --- | --- |
| `model.safetensors` | Native Safetensors v1 packed weights (`17` tensors, `~180 KB`, `76` public models across `15` labs) |
| `config.json` | Pack schema, 16 axis names, scalar biases, model metadata, and fallback policy defaults |
| `router-core.wasm` | Zero-import `wasm32-freestanding` Zig 0.17.1 inference & Bayesian update core (`14.5 KB`) |
| `router-encoder.json` / `router-arms.json` | Portable JSON twin for JS/WASM/browser runtimes |
| `reference_loader.py` | Pure Python stdlib loader (loads `model.safetensors` or JSON, matches WASM within `1e-12`) |

## Provenance & Privacy

Trained **100% exclusively on public, citable benchmarks** (`58,040` verified runs across `2,130` tasks and `15` AI labs through Dec 2026: `SWE-bench Verified + Multilingual`, `Terminal-Bench 2.0`, `Multi-SWE-bench`, `nebius/SWE-rebench-leaderboard-trajectories` [CC-BY-4.0], `nebius/Longtail-SWE-trajectories` [CC-BY-4.0], and `IntelligenceLab/LHTB-leaderboard` [Apache-2.0]). Zero private, personal, or proprietary data is included.

## Verified Zero-Leakage Results (Unseen Repositories Only)

For every evaluation below, **both** the task encoder and every AI model's skill profile were retrained strictly on other repositories — no task from a test repository ever touched training.

| Evaluation | Verified Zero-Leakage Result |
| --- | --- |
| **2026 Frontier Pool (`SWE-rebench Python`, 109 tasks × 5 runs, 17 models, real USD bills)** | **Cost-Saver:** **`64.9% @ $1.21/task`** (`-46%` / **1.8× cheaper** than `GPT-5.5 xhigh` `62.9% @ $2.23`) <br>**Max Accuracy:** **`68.4% @ $2.48/task`** (`+5.5 pts` above `GPT-5.5 xhigh`; `+1.8 pts` & `-19%` cheaper than `GPT-5.5 xhigh` with 2 tries at `66.6% @ $3.06`). *(Note: on this single-language Python pool, gains come primarily from model profiling + two-step cross-lab fallback.)* |
| **9 Programming Languages (`SWE-bench`, 794 tasks, 11 models, real USD bills)** | **1 AI per task (no fallback):** **`74.4% @ $0.21/task`** (`-42%` cheaper than `Gemini 3 Flash` `74.8% @ $0.36`, `2.9×` cheaper than `Claude 4.6 Opus` `74.1% @ $0.60`, beating an average-only router that ignores task language) <br>**With fallback:** **`81.4% @ $0.23/task`** (`+6.5 pts` above every single AI in the pool, beating average-only fallback at `80.9%`) |
| **Nov 2026 Frontier (`Longtail-SWE`, 202 tasks × 3 runs, 13 languages, zero price assumptions)** | **Actual dynamic `CDE-Cortex-1` routing:** **`88.9%`** calling `Claude Opus 5.5` on only **`22%`** of tasks — beating `Claude Opus 5.5 (1 try)` (`81.5%`, `100%` Opus calls) and `Claude Opus 5.5 (2 tries)` (`86.6%`, `118%` Opus calls). **Strict Budget mode** reaches **`80.9%`** using Opus 5.5 on just **`7%`** of tasks. |
| **Pre-Run Forecast Accuracy (all 6 benchmarks, 58,040 runs / 28,012 failures)** | **Solve-chance forecast:** **`1.3%`** average error (`75.5%` separation accuracy, beating the average-only baseline on 7 of 8 benchmark splits) <br>**Silent wrong-patch forecast:** **`2.2%`** average error (`82.5%` separation between silent broken patches and honest failures, deconfounded across benchmark harnesses) |
| **Onboarding a Brand-New AI Lab (12 hidden labs, 111 models)** | Removing an entire AI lab from training and running **12 spread-out test tasks** cuts solve-rate forecast error from **`24.3% → 11.7%`** (**`-52%` error**, 11 of 12 labs improve without retraining) |
| **Cross-Runtime Numerical Parity** (`router-core.wasm` vs `model.safetensors` vs JSON) | `< 1e-12` max absolute difference |

### Benchmark Charts (100% Public, Zero Data Leakage)

Reproducible from `router-core.wasm` + `zig build run-train` + cached public benchmarks via `node train/generate-charts.mjs`:

![2026 Frontier Models: CDE-Cortex-1 Beats GPT-5.5 xhigh at 1.8x Lower Cost](charts/pareto-cost-quality.svg)

![9 Languages (SWE-bench): CDE-Cortex-1 Beats Ignoring Task Language Even With 1 AI](charts/multilingual-swebench.svg)

![Nov 2026 Frontier (13 Languages): CDE-Cortex-1 Beats Claude Opus 5.5 (2 Tries)](charts/frontier-nov2026-longtail.svg)

![Before Calling Any AI, CDE-Cortex-1 Forecasts Success and Silent-Bug Risk](charts/calibration-reliability.svg)

![Adding a Brand-New AI Lab Without Retraining: -52% Error in 12 Tests](charts/cat-lolo-convergence.svg)

## Usage

### Download from Hugging Face (`huggingface_hub`)

```python
import sys
from huggingface_hub import snapshot_download

pack_dir = snapshot_download("thundron/cde-cortex-1")
sys.path.insert(0, pack_dir)
from reference_loader import BayesianIrtRouter

router = BayesianIrtRouter.from_safetensors(pack_dir)
for row in router.rank_arms("Fix unsafe raw pointer aliasing bug in src/ring.rs")[:5]:
    print(row["arm"], f"pPred={row['pPred']:.2f}", f"pLCB={row['pLcb']:.2f}")
```

### Local Pure Python (`model.safetensors`, zero pip installs required)

```python
from reference_loader import BayesianIrtRouter

router = BayesianIrtRouter.from_safetensors(".")
for row in router.rank_arms("Fix unsafe raw pointer aliasing bug in src/ring.rs")[:5]:
    print(row["arm"], f"pPred={row['pPred']:.2f}", f"pLCB={row['pLcb']:.2f}")
```

### Standard `safetensors` Library Inspection

```python
from safetensors import safe_open

with safe_open("model.safetensors", framework="numpy") as f:
    print("Metadata:", f.metadata())
    for k in f.keys():
        t = f.get_tensor(k)
        print(f"  {k:<32} shape={t.shape} dtype={t.dtype}")
```

## License

MIT
