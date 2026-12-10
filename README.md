# CDEngine — Calibrated Decision Engine

A **tiny (`11.2 KB` WebAssembly + `180 KB` `.safetensors`)**, open-world Bayesian decision & calibration engine that **decides which external AI models or tools to call** under calibrated uncertainty — it does not generate code or answers itself.

- **Pre-trained Coding Pack on Hugging Face:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1) (`coding-agent-v1`, `r3.5`)

Unlike closed-world classifiers locked to a fixed list of models seen during training, CDEngine separates **task difficulty & requirements** from **each model's measured capability** and treats uncertainty, silent wrong answers, and brand-new AI labs as first-class math:

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

with full uncertainty tracking ($\Sigma_a$), a deployed **silent-bug risk head** (`clean_pass` / `honest_fail` / `silent_flaw`), fail-closed safety vetoes, **cheap-first cross-lab fallback routing**, and **12-task live onboarding** for brand-new models from unseen labs without retraining.

## Multi-Domain Pack Architecture

CDEngine's Zig core (`src/`) is **100% domain-agnostic** and compiles to a zero-import `wasm32-freestanding` module (`router-core.wasm`) plus a native C-ABI static library (`librouter_core`).

Domain knowledge lives inside swappable **Packs** under `packs/`:

| Pack | Status | Scope |
| --- | --- | --- |
| [`packs/coding-agent-v1/`](packs/coding-agent-v1/) | **Shipped** ([`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)) | Multi-language coding subagents & frontier AI routing (`r3.5`, trained 100% on 6 public benchmarks through Dec 2026; 76 calibrated model/effort arms across 15 providers; includes `model.safetensors` (`179,682 bytes`), `config.json` with load-time-verified SHA-256 `contentHashes`, `router-core.wasm` (`11,207 bytes`), JSON artifacts, Apache-2.0 `LICENSE`, and pure-Python loader). |
| `personal-assistant-v1` | Planned | Email, calendar, web shopping, research — reversibility-weighted action routing & confirmation gating. |
| `markets-analysis-v1` | Planned | Analytical synthesis & tool verification with calibrated uncertainty. |
| `physical-ops-v1` | Planned | Smart-home / actuator dispatch with strict irreversibility & human-in-the-loop vetoes. |

## Repository Layout

- `src/` — Domain-agnostic Zig 0.17.1 core (`math`, `hash` with zero-alloc binary-TF bitset & stopwords, `irt`, `wasm`/C-ABI, 6-benchmark zero-leakage evaluator, public-only exporter).
- `packs/coding-agent-v1/` — Hugging-Face-ready `CDE-Cortex-1` pack (`model.safetensors`, `config.json`, `router-encoder.json`, `router-arms.json`, `router-core.wasm`, `reference_loader.py`, `LICENSE`, `README.md`, `charts/`).
- `benchmarks/coding-agent-v1/` — Offline 20-task multi-language (`JS/Node`, `Python`, `Rust`, `C`, `Zig`) hidden-oracle verification suite with deliberate silent-bug traps (used for testing only; **not** used to train pack weights).
- `train/` — Reproducible public-only dataset fetchers (`SWE-bench`, `Terminal-Bench 2.0`, `Multi-SWE-bench`, `SWE-rebench 2026`, `Longtail-SWE Nov 2026`, `LHTB 2.0 Dec 2026`), zero-dep `.safetensors` exporter, repo-disjoint SVG chart generator, and `eval-baselines.mjs` (baselines, held-out temporal/repo splits, bootstrap confidence intervals, exact `route()` defaults).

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
node train/eval-baselines.mjs   # full baselines, held-out splits, 95% CIs, verifier sensitivity
```

## Benchmark Results (`CDE-Cortex-1 r3.5`), Stated Plainly

Evaluated strictly on **unseen repositories** (both the task encoder and every model profile are retrained on other repositories for every test fold) across **58,040 public benchmark runs** spanning 6 public suites through Dec 2026.

**What the results show, in plain English:**

- **Cross-lab cascading does most of the work against single models.** Trying a cheap AI first and falling back to a stronger AI from another lab (when tests show the first try failed) beats any single model on cost across all 8 evaluations and on accuracy across 5 of 8. A plain **fixed cascade** (one pair chosen on training data, no per-task routing) captures most of this gain.
- **Benchmark-scale parity vs fixed cascades — with full default & Arm-Only caveats.** At benchmark scale (train-mean costs) against out-of-fold best fixed cascades, `CDE-Cortex-1` (`r3.5`) beats OOF Fixed Cascade on SWE-rebench Python 5-fold CV (`+2.2` points, `p=0.006`) and Longtail-SWE held-out fold 4 (`+3.5` points, `p=0.036`) with zero statistically significant losses on any benchmark-scale slice. However: (a) those two wins match **Arm-Only** (same cascade policy, zero task features), 6 of 8 pools tie Arm-Only exactly, and on SWE-rebench Multilingual 5-fold CV (`F`), `r3.5` trails Arm-Only by `-1.1` points in pass rate (`p=0.001`, `dUtility = -0.0058`, `p=0.142`); (b) using static `config.json` prices (`@ lam=0.10`), verified `route()` defaults lose utility on `2/10` USD slices (`A temporal p=0.045`, `B cv5 p=0.001`) and Pi's shipped verified policy loses utility on `A temporal` (`-0.066`, `p=0.015`) and `B cv5` (`-0.123`, `p=0.001`); (c) bare no-verifier direct defaults (`has_verifier=False`) are tabulated alongside verified cascades in the model card.
- **What `CDE-Cortex-1` adds:** calibrated pre-run solve forecasts (**`1.0%` Expected Calibration Error (ECE)** and **`0.756` Receiver Operating Characteristic Area Under the Curve (ROC-AUC)** vs Arm-Only `1.3%` ECE / `0.749` ROC-AUC), deployed silent-bug forecasts (`3.9%` ECE, `0.815` ROC-AUC on a proxy label, matching Arm-Only `0.817` overall), automatic pair selection with uncalibrated-arm guardrails, and **zero-retrain 12-task lab onboarding** via uncentered Rasch 1D IRT — beating BOTH `Beta(1,1)` simple averaging AND a 2-line logit difficulty-offset baseline (`Off`) on the 12-lab panel (**`9.4%`** vs `Off 10.0%` / `Beta 11.1%` on random probes, 11/12 vs `Off`; **`10.5%`** vs `Off 11.1%` / `Beta 36.4%` [`-71%`] on easy smoke tests, 7/12 vs `Off`; **`12.5%`** vs `Off 14.6%` [`-2.1` pts] / `Beta 29.7%` [`-58%`] on hard probes, 9/12 vs `Off`; note this Rasch switch was chosen after inspecting the 12-lab panel, and brand-new-lab `TextAUC = 0.524`).
- **Chart assumption:** cascade results assume tests/CI catch Stage-1 failures (`100%` recall). Each missed `10%` costs `0.50` to `1.33` points of pass rate (`0.78` to `1.29` on 5-fold CV pools); see the sensitivity table in the model card.

**Full reproducible baselines** (Random, Best Single, Arm-Only, Fixed Cascade, Per-task Oracle, exact shipped `route()` defaults, and Pi's evaluated `RISK_PROFILES` policy; two temporal splits on Pools A & B and two repo-disjoint fold-4 splits on Pools C & D — all previously inspected in `r3.2` — plus four 5-fold CV pools; paired 95% bootstrap CIs with 2,000 resamples; imperfect-verifier sensitivity) are produced by `node train/eval-baselines.mjs` and tabulated in the [model card](packs/coding-agent-v1/README.md). Limitations are listed in the model card's [Limitations and Assumptions](packs/coding-agent-v1/README.md#limitations-and-assumptions) section.

![2026 Frontier Models: Verified Cross-Lab Cascading Beats GPT-5.5 xhigh at 2.1x Lower Cost](packs/coding-agent-v1/charts/pareto-cost-quality.svg)

![10 Languages + Other (SWE-bench): Verified Cross-Lab Routing and Cost Frontier](packs/coding-agent-v1/charts/multilingual-swebench.svg)

![Nov 2026 Frontier (13 Languages): Cross-Lab Cascading Beats Opus 5.5 (2 Tries)](packs/coding-agent-v1/charts/frontier-nov2026-longtail.svg)

![Before Calling Any AI, CDE-Cortex-1 Forecasts Success and Silent-Bug Risk](packs/coding-agent-v1/charts/calibration-reliability.svg)

![12-Test New-Lab Onboarding: Uncentered Rasch 1D IRT Beats Simple Avg and 2-Line Logit Offset](packs/coding-agent-v1/charts/cat-lolo-convergence.svg)

### Python Inference (`model.safetensors` — Zero External Dependencies)

```python
import sys
sys.path.insert(0, "packs/coding-agent-v1")
from reference_loader import BayesianIrtRouter

router = BayesianIrtRouter.from_safetensors("packs/coding-agent-v1")
live_costs = {}  # optional: USD per task by arm, e.g. {"anthropic/claude-opus-5-5:high": 1.80}
out = router.route(
    "Fix unsafe raw pointer aliasing bug in src/ring.rs",
    language="rust",
    has_verifier=True,
    costs=live_costs,
)
print(out["decision"], out["selected"], out["cascade"])   # "cascade", deepseek-v4.1-flash:max -> gpt-6-astra:medium
print(out["difficulty"], out["axes_dict"])
row = next(c for c in out["candidates"] if c["arm"] == out["selected"])
print(row["pPred"], row["pLcb"], row["pSilentUcb"], row["estCost"])
```

`route()` extracts the 32 task features itself (`extract_structured_features()`), verifies SHA-256 `contentHashes` at load time, and shares the exact same routing policy as Pi (`pi-router.cjs` / `pi-router-policy.cjs`). Cascading is gated purely on explicit boolean `has_verifier=True` (preserving the default `verifier_strength=0.65`, zero hidden `0.03` discount or `0.8` threshold); omitting it safely returns `"direct"`. Reference prices in `config.json` are dated `2026-12-10` estimates using the exact measured SWE-rebench per-trajectory medians (`96,986` uncached in + `1,215,488` cached in + `14,107` out across `27,299` runs, 76-arm catalog mean `$0.73`/task): pass observed per-task costs via `costs={...}` in production to capture per-model token-usage differences.

## Privacy Guarantee

All committed and published pack weights are trained **100% exclusively on the 6 public, citable benchmarks** fetched by `train/`. Zero personal, private, proprietary, or local-harness data ever enters trained pack weights, this repository, or Hugging Face releases.

## License

Apache-2.0 ([`LICENSE`](LICENSE)) — Copyright 2026 Axeleron Tech di Lorenzo Alberto Maria Ambrosi.
