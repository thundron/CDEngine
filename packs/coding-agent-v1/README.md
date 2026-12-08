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

First published domain pack of [**CDEngine (Calibrated Decision Engine)**](https://github.com/thundron/CDEngine) — a tiny, open-world Bayesian Multidimensional Item Response Theory (MIRT) decision & calibration engine.

- **Hugging Face Model:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)
- **Source Code, Zig/WASM Core & CAT Suite:** [`github.com/thundron/CDEngine`](https://github.com/thundron/CDEngine)
- **Encoder Release:** `coding-agent-v1-public-2026-r2` (`42,184` packed weights across `17` `F64`/`I8` tensors, `29` calibrated public arms across `10` labs)

This pack ships in **both** native Hugging Face binary **`.safetensors`** format (`model.safetensors` ~95 KB + `config.json` ~8 KB) and portable zero-dependency **WebAssembly + JSON** (`router-core.wasm` 14.5 KB + `router-encoder.json` + `router-arms.json`) so it runs identically in Python ML stacks, Node.js, browsers, Cloudflare Workers, or embedded C/Rust/Zig binaries.

## Model Summary

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

- **Open-world capability model:** Any unseen model from any unseen lab starts on a price-blind, lab-blind hierarchical neutral prior (`var(alpha) = 2.25`, `var(theta) = 0.03`) and calibrates in 8–15 D-optimal adaptive probes (CAT).
- **3-class risk awareness:** Explicit `clean_pass`, `honest_fail`, and conditional `silent_flaw` posteriors drive hard safety vetoes, fail-closed abstention (`abstain_or_split`), and verified two-stage cascades.
- **4-Channel Unlimited-Context Digest:** Linear-time ($O(L)$) feature extraction across brief/risk contract, bounded static codebase digest, $O(1)$ streaming session counters, and two-phase `recon_then_reroute` — avoiding the transformer context wall.

## Files Included

| File | Purpose |
| --- | --- |
| `model.safetensors` | Native Safetensors v1 packed weights (`17` tensors: `F64` + `I8`, ~95 KB, 29 calibrated public arms across 10 labs) |
| `config.json` | Pack schema, axis names, scalar biases, arm index metadata, and policy defaults |
| `router-core.wasm` | Zero-import `wasm32-freestanding` Zig 0.17.1 inference & Laplace/CAT core (14.5 KB) |
| `router-encoder.json` / `router-arms.json` | Portable JSON twin for JS/WASM/browser runtimes |
| `reference_loader.py` | Pure Python stdlib loader (loads `model.safetensors` or JSON, matches WASM within `1e-12`) |

## Provenance & Privacy

Trained **100% exclusively on public, citable benchmarks** (22,667 verified outcomes across 1,630 tasks and 10 labs: `SWE-bench Verified`, `SWE-bench Multilingual`, `Terminal-Bench 2.0`, and `Multi-SWE-bench`). Zero private, personal, or proprietary data is included.

## Verified Unseen-Repo / Unseen-Lab Metrics

| Metric | Result |
| --- | --- |
| SWE-bench Verified + Multilingual Verified Cascade (5-fold unseen repos, `n=796`) | **`81.0%` pass at `$0.200/task`** vs. best single model (`74.6%` at `$0.355`) & `claude-4-6-opus` (`74.1%` at `$0.596`, **3.0x cheaper**) |
| Strict 5-Fold Out-of-Fold Calibration (encoder + arms retrained per fold) | `P(clean pass) ECE = 0.0229` (`n=22,667`, `PassAUC = 0.8312`); `P(silent flaw \| fail) ECE = 0.0490` (`n=10,059`, `AUC = 0.6483`) |
| `int8` quantization AUC delta vs `f64` | `0.0000` (lossless) |
| Terminal-Bench 2.0 unseen-task generalization | `PassAUC = 0.6949`, `DiffAUC = 0.6392`, `ECE = 0.0441` |
| 10-Lab Leave-One-Lab-Out CAT Onboarding (`K=0 -> 12` probes, unseen repos) | **`24.2% -> 6.8%`** mean error (**`-72%` error** across 10 unseen labs; every lab improves) |
| Adversarial unknown-lab dark horse (`$0.05`) vs lemon (`$3.00`) | Dark horse `100%` promoted; lemon `0%` admitted |

### Benchmark Comparison Charts (100% Public, Out-of-Fold Unseen Repos)

Reproducible directly from `router-core.wasm` + `zig build run-train` + cached public benchmarks via `node train/generate-charts.mjs`:

![Routed Cascade vs. 11 Single LLMs Cost-Quality Pareto Frontier](charts/pareto-cost-quality.svg)

![Router Pre-Execution Pass and Silent-Flaw Calibration](charts/calibration-reliability.svg)

![Onboarding 10 Unseen AI Labs in 12 Adaptive Probes Without Retraining](charts/cat-lolo-convergence.svg)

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
