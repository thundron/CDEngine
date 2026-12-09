# CDEngine — Calibrated Decision Engine

A **tiny (~14.5 KB WebAssembly + ~180 KB `.safetensors`)**, open-world Bayesian decision & calibration engine that **decides which external AI models or tools to call** under calibrated uncertainty — it does not generate code or answers itself.

- **Pre-trained Coding Pack on Hugging Face:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1) (`coding-agent-v1`)

Unlike closed-world classifiers locked to a fixed list of models seen during training, CDEngine separates **task difficulty & requirements** from **each model's measured capability** and treats uncertainty, silent wrong answers, and brand-new AI labs as first-class math:

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

with full uncertainty tracking ($\Sigma_a$), a learned **silent-bug risk head** (`clean_pass` / `honest_fail` / `silent_flaw`), fail-closed safety vetoes, **cheap-first cross-lab fallback routing**, and **12-task live onboarding** for brand-new models from unseen labs without retraining.

## Multi-Domain Pack Architecture

CDEngine's Zig core (`src/`) is **100% domain-agnostic** and compiles to a zero-import `wasm32-freestanding` module (`router-core.wasm`) plus a native C-ABI static library (`librouter_core`).

Domain knowledge lives inside swappable **Packs** under `packs/`:

| Pack | Status | Scope |
| --- | --- | --- |
| [`packs/coding-agent-v1/`](packs/coding-agent-v1/) | **Shipped** ([`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)) | Multi-language coding subagents & frontier AI routing (trained 100% on 6 public benchmarks through Dec 2026 across 15 AI labs & 76 calibrated models; includes `model.safetensors`, `config.json`, `router-core.wasm`, JSON artifacts, and pure-Python loader). |
| `personal-assistant-v1` | Planned | Email, calendar, web shopping, research — reversibility-weighted action routing & confirmation gating. |
| `markets-analysis-v1` | Planned | Analytical synthesis & tool verification with calibrated uncertainty. |
| `physical-ops-v1` | Planned | Smart-home / actuator dispatch with strict irreversibility & human-in-the-loop vetoes. |

## Repository Layout

- `src/` — Domain-agnostic Zig 0.17.1 core (`math`, `hash`, `irt`, `wasm`/C-ABI, 6-benchmark zero-leakage evaluator, public-only exporter).
- `packs/coding-agent-v1/` — Hugging-Face-ready `CDE-Cortex-1` pack (`model.safetensors`, `config.json`, `router-encoder.json`, `router-arms.json`, `router-core.wasm`, `reference_loader.py`, `README.md`, `charts/`).
- `benchmarks/coding-agent-v1/` — 20-task multi-language (`JS/Node`, `Python`, `Rust`, `C`, `Zig`) hidden-oracle calibration suite with deliberate silent-bug traps.
- `train/` — Reproducible public-only dataset fetchers (`SWE-bench`, `Terminal-Bench 2.0`, `Multi-SWE-bench`, `SWE-rebench 2026`, `Longtail-SWE Nov 2026`, `LHTB 2.0 Dec 2026`), zero-dep `.safetensors` exporter, and zero-leakage SVG chart generator.

## Quickstart

### Build & Test (Zig 0.17.1 + Node.js + Python 3)

```bash
zig build test
zig build wasm
zig build lib
PYTHONDONTWRITEBYTECODE=1 node tests/test-all.mjs
```

### Re-train, Export & Generate Benchmark Charts (`CDE-Cortex-1`)

```bash
node train/fetch-public.mjs
uv run --with pyarrow --with huggingface_hub python -B train/fetch-rebench.py
uv run --with pyarrow --with huggingface_hub python -B train/fetch-frontier-2026.py
zig build run-export -Doptimize=ReleaseFast -- --out-dir ./packs/coding-agent-v1
node train/export-safetensors.mjs ./packs/coding-agent-v1
node train/generate-charts.mjs
```

## Verified Zero-Leakage Benchmark Results (`CDE-Cortex-1`)

Evaluated strictly on **unseen repositories** (both the task encoder and every model profile are retrained on other repositories for every test fold) across **58,040 public benchmark runs** spanning 6 public suites through Dec 2026:

![2026 Frontier Models: CDE-Cortex-1 Beats GPT-5.5 xhigh at 1.8x Lower Cost](packs/coding-agent-v1/charts/pareto-cost-quality.svg)

![9 Languages (SWE-bench): CDE-Cortex-1 Beats Ignoring Task Language Even With 1 AI](packs/coding-agent-v1/charts/multilingual-swebench.svg)

![Nov 2026 Frontier (13 Languages): CDE-Cortex-1 Beats Claude Opus 5.5 (2 Tries)](packs/coding-agent-v1/charts/frontier-nov2026-longtail.svg)

![Before Calling Any AI, CDE-Cortex-1 Forecasts Success and Silent-Bug Risk](packs/coding-agent-v1/charts/calibration-reliability.svg)

![Adding a Brand-New AI Lab Without Retraining: -52% Error in 12 Tests](packs/coding-agent-v1/charts/cat-lolo-convergence.svg)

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
