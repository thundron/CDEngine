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

First published domain pack of [**CDEngine (Calibrated Decision Engine)**](https://github.com/thundron/CDEngine) — a tiny, open-world Bayesian Multidimensional Item Response Theory (MIRT) decision & calibration engine that **routes coding tasks across external LLMs** (it does not write code itself).

- **Hugging Face Model:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)
- **Source Code, Zig/WASM Core & CAT Suite:** [`github.com/thundron/CDEngine`](https://github.com/thundron/CDEngine)
- **Encoder Release:** `coding-agent-v1-public-2026-r3` (`52,712` packed weights across `17` `F64`/`I8` tensors, `76` equated public frontier arms across `15` AI labs through Dec 2026)

This pack ships in **both** native Hugging Face binary **`.safetensors`** format (`model.safetensors` ~180 KB + `config.json` ~15 KB) and portable zero-dependency **WebAssembly + JSON** (`router-core.wasm` 14.5 KB + `router-encoder.json` + `router-arms.json`) so it runs identically in Python ML stacks, Node.js, browsers, Cloudflare Workers, or embedded C/Rust/Zig binaries.

## What's New in `r3` (Late-2026 Frontier Release)

1. **6-Benchmark Public Corpus Through Dec 2026 (`58,040` Outcomes, `2,130` Tasks, `76` Arms, `15` Labs):** Adds `SWE-rebench 2026` (Python Spring + Multilingual July 2026, 5 runs/task), `Longtail-SWE` (Nov 2026, 13 hard languages: `Claude Opus 5.5`, `GPT-6.1 Sol`, `Kimi K3.1 Pro`, `DeepSeek V4.1 Flash`, `GLM 5.3 Flash`, `Qwen 3.8`), and `LHTB 2.0` (Dec 2026: `GPT-6-astra`, `Gemini 3.8 Flash`, `Grok 4.6`, `Hunyuan hy4`, `Doubao Seed 2.1 Pro`), fully equated across scaffolds and benchmark families.
2. **Task-Equalized Adam + Fisher-Matched Regularization:** Fixed `r2`'s over-regularized dead hashed text layers (`max|w_b_text|: 0.011 -> 0.447`, `phi_text: 0.000 -> 0.145`) and removed `r2`'s noisy hardcoded `f[14] = -0.60` overwrite — jumping `SWE-rebench Python 2026` unseen-repo `PassAUC` from `0.546` (`r2`) to **`0.613`** (`+6.7 pts`, beating `Arm-Only` on **7 of 8 benchmark splits**).
3. **Full 6-Cluster Language Specialization in $\phi(x)$:** Wired `lang_go_shell` and `lang_jvm` (`java`/`kotlin`/`scala`) into dedicated $\phi(x)$ axes alongside `rust`/`zig`, `c`/`cpp`, `ts`/`js`, and `python`, while removing curation-biased language offsets from global difficulty $b(x)$.
4. **Learned 3-Class `silent_flaw` Head:** Replaced `r2`'s hardcoded `sf_w_axis` with weights trained directly on `28,012` explicit `silent_flaw` vs. `honest_fail` public trajectories (**`SilentFlaw|Fail AUC = 0.821`**, **`qECE = 0.021`**).
5. **Cross-Lab Probit-Mills Cascade Diversity (`rSameLab = 0.80`, `rCrossLab = 0.66`):** Empirically calibrated truncated-normal Stage-2 survival model that exploits real cross-lab error decorrelation (`+42%` to `+50%` over same-model retries across all 2026 frontier benchmarks).

## Model Summary

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

- **Open-world capability model:** Any unseen model from any unseen lab starts on a price-blind, lab-blind hierarchical neutral prior ($\mathrm{Var}(\alpha) = 1.50$, $\mathrm{Var}(\theta_{\text{semantic}}) = 0.02$, $\mathrm{Var}(\theta_{\text{lang}}) = 0.08$) and calibrates live in 12 D-optimal adaptive probes (CAT).
- **3-class risk awareness:** Explicit `clean_pass`, `honest_fail`, and conditional `silent_flaw` posteriors drive hard safety vetoes, fail-closed abstention (`abstain_or_split`), and verified cross-lab two-stage cascades.
- **4-Channel Unlimited-Context Digest:** Linear-time ($O(L)$) feature extraction across brief/risk contract, bounded static codebase digest, $O(1)$ streaming session counters, and two-phase `recon_then_reroute` — avoiding the transformer context wall.

## Files Included

| File | Purpose |
| --- | --- |
| `model.safetensors` | Native Safetensors v1 packed weights (`17` tensors: `F64` + `I8`, ~180 KB, `76` equated public frontier arms across `15` labs) |
| `config.json` | Pack schema, 16 axis names, scalar biases, arm index metadata, and cross-lab cascade policy defaults |
| `router-core.wasm` | Zero-import `wasm32-freestanding` Zig 0.17.1 inference & Laplace/CAT core (14.5 KB) |
| `router-encoder.json` / `router-arms.json` | Portable JSON twin for JS/WASM/browser runtimes |
| `reference_loader.py` | Pure Python stdlib loader (loads `model.safetensors` or JSON, matches WASM within `1e-12`) |

## Provenance & Privacy

Trained **100% exclusively on public, citable benchmarks** (`58,040` verified outcomes across `2,130` tasks and `15` labs: `SWE-bench Verified + Multilingual`, `Terminal-Bench 2.0`, `Multi-SWE-bench`, `nebius/SWE-rebench-leaderboard-trajectories` [CC-BY-4.0], `nebius/Longtail-SWE-trajectories` [CC-BY-4.0], and `IntelligenceLab/LHTB-leaderboard` [Apache-2.0]). Zero private, personal, or proprietary data is included.

## Verified Unseen-Repo / Unseen-Lab Metrics (`r3`)

| Metric | Result |
| --- | --- |
| **SWE-rebench 2026 Frontier Pareto** (5-fold unseen repos, `n=109 x 5` runs, 17 LLMs, real provider USD cost) | **Cost-Saver:** **`63.1% @ $1.02/task`** (`-54%` / **2.2x cheaper** than `GPT-5.5 xhigh` `62.9% @ $2.23`) <br>**Peak Cross-Lab Cascade:** **`68.4% @ $2.55/task`** (`+5.4 pts` above `GPT-5.5 xhigh`; `+1.8 pts` & `-17%` cost vs `GPT-5.5 xhigh pass@2` `66.6% @ $3.06`) |
| **Nov 2026 Longtail-SWE Hard** (`n=202 x 3` runs, 13 hard languages, zero pricing assumptions) | **`90.1%`** (`GPT-5.6 Luna -> Claude Opus 5.5`, `29%` Opus calls) and **`89.0%`** (`GPT-6.1 Sol -> Opus 5.5`, `22%` Opus calls) — beating `Claude Opus 5.5 pass@1` (`81.5%`) by **`+8.6 pts`** and `Opus 5.5 pass@2` (`86.6%`, `118%` Opus calls) by **`+3.5 pts`** |
| **Strict 5-Fold OOF Clean-Pass Calibration** (encoder + arms retrained per fold, `n=58,040`) | **`PassAUC = 0.7547`** (beats `Arm-Only` `0.7492` on 7/8 splits; `+2.8 pts` on `SWE-rebench Py 2026`, `+2.7 pts` on `Longtail-SWE Nov 2026`), **`qECE = 0.0139`** (1.4% avg error) |
| **Strict 5-Fold OOF 3-Class Silent-Flaw Head** (`n=28,012` explicit failures) | **`SilentFlaw\|Fail AUC = 0.8208`**, **`qECE = 0.0207`** (vs `r2`: `0.6483` / `0.0490`) |
| **12-Lab Leave-One-Lab-Out CAT Onboarding** (5-fold unseen repos, 111 models across 12 labs, `K=0 -> 12`) | **`24.3% -> 13.4%`** mean MAE (**`-45%` error** across `Anthropic`, `OpenAI`, `Google`, `xAI`, `DeepSeek`, `Moonshot`, `Zhipu`, `Qwen`, `MiniMax`, `ByteDance`, `Xiaomi`, `Meta`) |
| **Cross-Runtime Numerical Parity** (`router-core.wasm` vs `model.safetensors` vs JSON) | `< 1e-12` max absolute difference |

### Benchmark Comparison Charts (100% Public, Out-of-Fold Unseen Repos)

Reproducible directly from `router-core.wasm` + `zig build run-train` + cached public benchmarks via `node train/generate-charts.mjs`:

![2026 Frontier Pool: Cross-Lab Routing vs. 17 Frontier LLMs](charts/pareto-cost-quality.svg)

![Nov 2026 Frontier Longtail-SWE: Cross-Lab Cascade vs. Claude Opus 5.5 pass@2](charts/frontier-nov2026-longtail.svg)

![Router Pre-Execution Pass and Silent-Flaw Calibration across 58,040 Runs](charts/calibration-reliability.svg)

![Onboarding 12 Unseen AI Labs in 12 Adaptive Probes Without Retraining](charts/cat-lolo-convergence.svg)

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
