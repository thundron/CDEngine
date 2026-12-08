# CDEngine — Calibrated Decision Engine

A **tiny (~14.5 KB WebAssembly + ~95 KB `.safetensors`)**, open-world **Bayesian Multidimensional Item Response Theory (MIRT)** decision & calibration engine that matches tasks to actors (LLMs, tools, subagents, or effectors) under calibrated uncertainty.

- **Pre-trained Weights on Hugging Face:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1) (`coding-agent-v1-public-2026-r2`)

Unlike closed-world classifiers that guess among a fixed list of models seen at training time, CDEngine separates **task demand** from **actor capability** and treats **negative space** (unknown actors, silent flaws, irreversible actions, and missing context) as first-class mathematics:

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

with full Laplace covariance $\Sigma_a$, a conditional **3-class `silent_flaw` risk head** (`clean_pass` / `honest_fail` / `silent_flaw`), hard safety vetoes, fail-closed abstention (`abstain_or_split`), verified two-stage cascades, and **8–15 probe D-optimal Computerized Adaptive Testing (CAT)** for onboarding unknown models from unseen labs in minutes.

## Multi-Domain Pack Architecture

CDEngine's Zig core (`src/`) is **100% domain-agnostic** and compiles to a zero-import `wasm32-freestanding` module (`router-core.wasm`) plus a native C-ABI static library (`librouter_core`).

Domain knowledge lives cleanly inside swappable **Packs** under `packs/`:

| Pack | Status | Scope |
| --- | --- | --- |
| [`packs/coding-agent-v1/`](packs/coding-agent-v1/) | **v1 shipped** ([`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)) | Multi-language coding subagents & model routing (trained 100% on public benchmarks across 10 labs; includes `model.safetensors`, `config.json`, `router-core.wasm`, JSON artifacts, and pure-Python loader). |
| `personal-assistant-v1` | Planned | Email, calendar, web shopping, research — reversibility-weighted action routing & confirmation gating. |
| `markets-analysis-v1` | Planned | Analytical synthesis & tool verification with calibrated epistemic uncertainty. |
| `physical-ops-v1` | Planned | Smart-home / actuator dispatch with strict irreversibility & human-in-the-loop vetoes. |

## Repository Layout

- `src/` — Domain-agnostic Zig 0.17.1 core (`math`, `hash`, `irt`, `wasm`/C-ABI, offline trainer, public-only JSON exporter).
- `packs/coding-agent-v1/` — Hugging-Face-ready pack (`model.safetensors`, `config.json`, `router-encoder.json`, `router-arms.json`, `router-core.wasm`, `reference_loader.py`, `README.md`).
- `benchmarks/coding-agent-v1/` — 20-task multi-language (`JS/Node`, `Python`, `Rust`, `C`, `Zig`) hidden-oracle calibration suite with deliberate `silent_flaw` traps.
- `train/` — Reproducible public-only data fetchers (`SWE-bench`, `Terminal-Bench 2.0`, `Multi-SWE-bench`) and zero-dep `.safetensors` exporter.

## Quickstart

### Build & Test (Zig 0.17.1 + Node.js + Python 3)

```bash
zig build test
zig build wasm
zig build lib
node tests/test-all.mjs
```

### Re-train, Export & Generate Benchmark Charts (`coding-agent-v1`)

```bash
node train/fetch-public.mjs
zig build run-export -Doptimize=ReleaseFast -- --out-dir ./packs/coding-agent-v1
node train/export-safetensors.mjs ./packs/coding-agent-v1
node train/generate-charts.mjs
```

## Out-of-Fold Benchmark Results (`coding-agent-v1`)

Evaluated strictly on 5-fold unseen repos via native `zig build run-train` & `router-core.wasm` across 22,667 public benchmark outcomes (`SWE-bench Verified + Multilingual`, `Terminal-Bench 2.0`, `Multi-SWE-bench`):

![Routed Cascade vs. 11 Single LLMs Cost-Quality Pareto Frontier](packs/coding-agent-v1/charts/pareto-cost-quality.svg)

![Router Pre-Execution Pass and Silent-Flaw Calibration](packs/coding-agent-v1/charts/calibration-reliability.svg)

![Onboarding 10 Unseen AI Labs in 12 Adaptive Probes Without Retraining](packs/coding-agent-v1/charts/cat-lolo-convergence.svg)

### Python Inference (`model.safetensors` — Zero External Dependencies)

```python
from packs.coding_agent_v1.reference_loader import BayesianIrtRouter  # or add packs/coding-agent-v1 to sys.path

router = BayesianIrtRouter.from_safetensors("packs/coding-agent-v1")
for row in router.rank_arms("Fix unsafe raw pointer aliasing bug in src/ring.rs")[:5]:
    print(row["arm"], f"pPred={row['pPred']:.2f}", f"pLCB={row['pLcb']:.2f}")
```

## Privacy Guarantee

All committed and published pack weights are trained **100% exclusively on public, citable benchmarks** plus the open calibration suite in `benchmarks/`. Zero personal, private, or proprietary data ever enters this repository or Hugging Face releases.

## License

MIT
