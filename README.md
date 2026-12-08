# CDEngine — Calibrated Decision Engine

A **tiny (~14.5 KB WebAssembly + ~180 KB `.safetensors`)**, open-world **Bayesian Multidimensional Item Response Theory (MIRT)** decision & calibration engine that matches tasks to external actors (LLMs, tools, subagents, or effectors) under calibrated uncertainty.

- **Pre-trained Weights on Hugging Face:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1) (`coding-agent-v1-public-2026-r3`)

Unlike closed-world classifiers that guess among a fixed list of models seen at training time, CDEngine separates **task demand** from **actor capability** and treats **negative space** (unknown actors, silent flaws, irreversible actions, and missing context) as first-class mathematics:

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

with full Laplace covariance $\Sigma_a$, a learned conditional **3-class `silent_flaw` risk head** (`clean_pass` / `honest_fail` / `silent_flaw`), hard safety vetoes, fail-closed abstention (`abstain_or_split`), **cross-lab probit-Mills verified cascades**, and **12-probe D-optimal Computerized Adaptive Testing (CAT)** for onboarding unknown models from unseen labs without retraining.

## Multi-Domain Pack Architecture

CDEngine's Zig core (`src/`) is **100% domain-agnostic** and compiles to a zero-import `wasm32-freestanding` module (`router-core.wasm`) plus a native C-ABI static library (`librouter_core`).

Domain knowledge lives cleanly inside swappable **Packs** under `packs/`:

| Pack | Status | Scope |
| --- | --- | --- |
| [`packs/coding-agent-v1/`](packs/coding-agent-v1/) | **v1 `r3` shipped** ([`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)) | Multi-language coding subagents & frontier LLM routing (trained 100% on 6 public benchmarks through Dec 2026 across 15 labs & 76 calibrated arms; includes `model.safetensors`, `config.json`, `router-core.wasm`, JSON artifacts, and pure-Python loader). |
| `personal-assistant-v1` | Planned | Email, calendar, web shopping, research — reversibility-weighted action routing & confirmation gating. |
| `markets-analysis-v1` | Planned | Analytical synthesis & tool verification with calibrated epistemic uncertainty. |
| `physical-ops-v1` | Planned | Smart-home / actuator dispatch with strict irreversibility & human-in-the-loop vetoes. |

## Repository Layout

- `src/` — Domain-agnostic Zig 0.17.1 core (`math`, `hash`, `irt`, `wasm`/C-ABI, 6-benchmark zero-leakage evaluator, public-only JSON exporter).
- `packs/coding-agent-v1/` — Hugging-Face-ready pack (`model.safetensors`, `config.json`, `router-encoder.json`, `router-arms.json`, `router-core.wasm`, `reference_loader.py`, `README.md`, `charts/`).
- `benchmarks/coding-agent-v1/` — 20-task multi-language (`JS/Node`, `Python`, `Rust`, `C`, `Zig`) hidden-oracle calibration suite with deliberate `silent_flaw` traps.
- `train/` — Reproducible public-only dataset fetchers (`SWE-bench`, `Terminal-Bench 2.0`, `Multi-SWE-bench`, `SWE-rebench 2026`, `Longtail-SWE Nov 2026`, `LHTB 2.0 Dec 2026`), zero-dep `.safetensors` exporter, and SVG chart generator.

## Quickstart

### Build & Test (Zig 0.17.1 + Node.js + Python 3)

```bash
zig build test
zig build wasm
zig build lib
PYTHONDONTWRITEBYTECODE=1 node tests/test-all.mjs
```

### Re-train, Export & Generate Frontier Benchmark Charts (`coding-agent-v1`)

```bash
node train/fetch-public.mjs
uv run --with pyarrow --with huggingface_hub python -B train/fetch-rebench.py
uv run --with pyarrow --with huggingface_hub python -B train/fetch-frontier-2026.py
zig build run-export -Doptimize=ReleaseFast -- --out-dir ./packs/coding-agent-v1
node train/export-safetensors.mjs ./packs/coding-agent-v1
node train/generate-charts.mjs
```

## Late-2026 Frontier Out-of-Fold Benchmark Results (`coding-agent-v1` `r3`)

Evaluated strictly on 5-fold unseen repos via native `zig build run-train` & `router-core.wasm` across **58,040 public benchmark outcomes** spanning 6 public suites through Dec 2026 (`SWE-bench`, `Terminal-Bench 2.0`, `Multi-SWE-bench`, `SWE-rebench 2026`, `Longtail-SWE Nov 2026`, `LHTB 2.0 Dec 2026`):

![2026 Frontier Pool: Cross-Lab Routing vs. 17 Frontier LLMs](packs/coding-agent-v1/charts/pareto-cost-quality.svg)

![Nov 2026 Frontier Longtail-SWE: Cross-Lab Cascade vs. Claude Opus 5.5 pass@2](packs/coding-agent-v1/charts/frontier-nov2026-longtail.svg)

![Router Pre-Execution Pass and Silent-Flaw Calibration across 58,040 Runs](packs/coding-agent-v1/charts/calibration-reliability.svg)

![Onboarding 12 Unseen AI Labs in 12 Adaptive Probes Without Retraining](packs/coding-agent-v1/charts/cat-lolo-convergence.svg)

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
