---
license: apache-2.0
library_name: cdengine
pipeline_tag: text-classification
datasets:
  - SWE-bench/SWE-bench_Verified
  - SWE-bench/SWE-bench_Multilingual
  - ByteDance-Seed/Multi-SWE-bench
  - harborframework/terminal-bench-2.0
  - nebius/SWE-rebench-leaderboard-trajectories
  - nebius/Longtail-SWE-trajectories
  - IntelligenceLab/LHTB-leaderboard
  - IntelligenceLab/Long-Horizon-Terminal-Bench
tags:
  - safetensors
  - routing
  - bayesian-irt
  - llm-router
  - agent-routing
  - calibration
  - zig
  - wasm
model-index:
  - name: CDE-Cortex-1
    results:
      - task:
          type: text-classification
          name: Pre-Run Coding Task Pass Calibration
        dataset:
          name: 6 Public Coding Benchmarks (Unseen-Repo 5-Fold CV)
          type: public-coding-benchmarks
        metrics:
          - type: roc_auc
            name: Pass Prediction ROC-AUC
            value: 0.7557
          - type: ece
            name: Expected Calibration Error (ECE)
            value: 0.0102
          - type: roc_auc
            name: Deployed Silent-Flaw|Fail ROC-AUC (proxy label)
            value: 0.8153
          - type: ece
            name: Deployed Silent-Flaw|Fail ECE (proxy label)
            value: 0.0392
---

# CDE-Cortex-1 (`coding-agent-v1`, encoder `coding-agent-v1-public-2026-r3.5`)

First published domain pack of [**CDEngine (Calibrated Decision Engine)**](https://github.com/thundron/CDEngine): a tiny decision engine that **decides which AI coding model to call for a task**. It does not write code itself.

- **Hugging Face model:** [`thundron/cde-cortex-1`](https://huggingface.co/thundron/cde-cortex-1)
- **Source code, Zig/WASM core and tests:** [`github.com/thundron/CDEngine`](https://github.com/thundron/CDEngine)

Every number below is reproduced directly from code in the repository (`node train/eval-baselines.mjs`, `zig build run-train -Doptimize=ReleaseFast -- --dump-cal`, `node train/generate-charts.mjs`). If a number here cannot be reproduced from those commands, it is a bug in this card.

## What It Does Well vs What a Fixed Cascade Already Gets

Two different ideas are easy to confuse here, so we separate them:

1. **Cross-lab cascading (this drives most of the cost and accuracy gain over single models).** Try a cheap AI first. If your tests or CI show it failed, fall back to a stronger AI from a *different* lab. A plain **fixed cascade** (one training-selected `(A -> B)` pair applied to every task) already captures most of this gain. Cascading only works when something (tests/CI) reliably detects a failed first attempt.
2. **What `CDE-Cortex-1` (`r3.5`) adds on top of a fixed cascade:**
   - **Calibrated pre-run solve forecasts:** before any AI runs, predicted solve probabilities match reality within **`1.0%` Expected Calibration Error (ECE)** with **`0.756` Receiver Operating Characteristic Area Under the Curve (ROC-AUC)** across `58,040` unseen-repository runs — improving on an Arm-Only baseline (`1.3%` ECE, `0.749` ROC-AUC) and beating Arm-Only on 6 of 8 benchmark splits.
   - **Deployed silent-bug risk forecast (`3.9%` ECE, `0.815` ROC-AUC on a proxy label, zero oracle suite IDs):** flags when a failure is likely to finish quietly without crashing. Overall deployed AUC (`0.815`) matches Arm-Only (`0.817`), with task-feature gains on 3 of 6 suites (`TB2` `+5.2` pts, `LHTB` `+1.2`, `Rebench-Py` `+0.2`) and slight dips on 3 of 6 (`MSB` `-1.0`, `Rebench-Mu` `-0.3`, `Longtail` `-0.3`).
   - **Zero-retrain 12-task onboarding of a brand-new AI lab (beats BOTH `Beta(1,1)` simple averaging AND a strong 2-line logit difficulty-offset baseline across all 3 probe regimes on the 12-lab panel):** using uncentered Rasch calibration-bank difficulties ($b_i = -\mathrm{logit}(p_{\text{other}, i})$) from the other 11 labs, Empirical-Bayes 1D IRT cuts solve-rate error from `23.9%` (`K=0`) down to **`9.4%` on 12 random probes** (vs `Beta(1,1)` `11.1%` and 2-line logit offset `Off` `10.0%`; beats `Off` on **11/12 labs**), **`10.5%` on 12 easy smoke tests** (vs `Beta(1,1)` `36.4%` [`-71%`] and `Off` `11.1%`; beats `Off` on **7/12 labs**), and **`12.5%` on 12 hard probes** (vs `Beta(1,1)` `29.7%` [`-58%`] and `Off` `14.6%` [`-2.1` pts]; beats `Off` on **9/12 labs**). Note: switching from centered-`b` (`10.7%`) to uncentered Rasch (`9.4%`) was chosen after inspecting this 12-lab comparison (not an out-of-sample check on new labs), and brand-new-lab per-task ranking starts near chance (`TextAUC = 0.524`).
   - **Automatic cascade & safety-guardrail policy (`route()`, unified with Pi with zero magic discounts):** defaults to safe 1-AI direct dispatch (`has_verifier=False`) or verified 2-stage cascades (`has_verifier=True` / `--verify-cmd`, preserving non-breaking default `verifier_strength=0.65`), with budget weights (`lambda_cost`), fail-closed SHA-256 integrity checks (`verify_hashes=True`, including `router-core.wasm` when present), and fail-closed abstention on empty/invalid inputs or uncalibrated/lemon arms.

**Honest bottom line on static-pool routing accuracy:** at **benchmark scale (train-mean costs)** against the best fixed cascade chosen on training data only (`Fixed Cascade (OOF)` below), `CDE-Cortex-1` (`r3.5`) has **zero statistically significant losses across all 8 benchmark evaluations**, beats OOF Fixed Cascade on **SWE-rebench Python 5-fold CV** (`+2.2` points, `p=0.006`, `-$0.005`/task) and the **Longtail-SWE held-out fold-4 split** (`+3.5` points, `p=0.036`), and is **statistically tied** on the remaining pools (`p > 0.40`). **Important caveats:** (a) **versus Arm-Only** (same cascade policy, zero task features), those two wins are identical to Arm-Only, 6 of 8 evaluations tie Arm-Only exactly, and on **SWE-rebench Multilingual 5-fold CV (`F`)**, `r3.5` trails Arm-Only by **`-1.1` points in pass rate (`p=0.001`)** at `-$0.070`/task lower cost (`dUtility = -0.0058`, `p=0.142`); (b) **using static `config.json` prices (`@ lam=0.10`)**, verified `route()` defaults lose utility on **2 of 10** USD slices (`A temporal p=0.045`, `B cv5 p=0.001`, plus `-3.5` to `-3.7` pts pass on Longtail CV5/dev4) and Pi's shipped verified policy loses utility on **`A temporal` (`-0.066`, `p=0.015`)** and **`B cv5` (`-0.123`, `p=0.001`)**; (c) **bare direct routing (`has_verifier=False`, no verifier)** trades lower pass rate on hard pools (`-7.6` to `-9.9` pts vs Best Single on Pools A & D) for `59–85%` lower cost (Tables A–H below). Against the **Best Single Model**, verified cross-lab cascading is a large, statistically significant win on cost across all 8 evaluations and on accuracy across 5 of 8.

## Files Included

Exact sizes of the files in this pack:

| File | Size | Purpose |
| --- | --- | --- |
| `model.safetensors` | `179,682 bytes` (`~180 KB`) | Safetensors v1 weights: `52,712` packed parameters across `17` tensors |
| `router-core.wasm` | `11,207 bytes` (`~11.2 KB`) | Zero-import `wasm32-freestanding` Zig 0.17.1 inference, binary-TF hasher, and Bayesian update core |
| `config.json` | `29,077 bytes` | Pack schema, load-time-verified SHA-256 `contentHashes`, 16 axis names, 76 calibrated model/effort arms across 15 providers, unified policy defaults (`lambdaCost=0.10`, `lambdaTimePerMin=0.0`, `r=0.72/0.66`, `failCostMult=1.20`), and reference prices dated `2026-12-10` (exact SWE-rebench medians `96,986 / 1,215,488 / 14,107`, catalog mean `$0.73`/task) |
| `router-encoder.json` / `router-arms.json` | `50,567` / `126,569 bytes` | Portable JSON twin for JS/WASM/browser runtimes (`encoderId` = `coding-agent-v1-public-2026-r3.5`) |
| `reference_loader.py` | `42,863 bytes` | Pure Python standard-library loader with fail-closed SHA-256 integrity checks (`verify_hashes=True`, incl. `router-core.wasm`), built-in word-boundary 32-feature extractor, silent-flaw scoring, CAT Fisher gain, online Laplace update, strict length/range input validation, and unified `route()` |
| `LICENSE` | `11,377 bytes` | Apache-2.0 (`Axeleron Tech di Lorenzo Alberto Maria Ambrosi`) |

The WASM core, JSON twin, and `model.safetensors` agree to a maximum absolute difference below `1e-12` across pass scoring, silent-flaw scoring, CAT Fisher gain, and online Laplace updates; `tests/test-all.mjs` verifies parity on short briefs, 60 KB briefs, `"x"*60000` / `"ab"*30000` padding, and invalid-input guards.

## How It Works

$$\mathrm{logit}\,P(\text{clean pass} \mid x, a) = \alpha_a + \theta_a^\top \phi(x) - b(x)$$

`CDE-Cortex-1` separates **how hard a coding task is** ($b(x)$, plus 16 interpretable axes $\phi(x)$ such as language, concurrency, memory safety, and task structure) from **each AI model's skill and uncertainty** ($\alpha_a, \theta_a, \Sigma_a$). Brief text is encoded with a canonical word-boundary 32-feature extractor (with 1-byte and alternating 2-byte run-capped effective length) plus a zero-allocation 2048-bucket binary term-frequency hash (4096-bit seen-bitset + 91 English stopwords, immune to character/token padding). All runtime-only structured slots never observed in public benchmarks (`0, 2, 17–21, 29–31`) carry exact `0.0` weight (zero hand-set constants on unobserved features), and `reference_loader.py` validates exact 32-slot length and per-slot numeric bounds (`[0, 1]` for binary/unit slots, `[0, 20]` for `log1p`/count slots). Everything runs locally in ~1 ms with zero network calls.

## Provenance, Licenses & Arm-Count Reconciliation

Trained exclusively on **6 public, citable benchmark families** (`2,130` unique tasks, `58,040` verified outcomes through Dec 2026). Zero private, personal, or proprietary data is included.

- **SWE-bench Verified & Multilingual** (`SWE-bench/SWE-bench_Verified`, `SWE-bench/SWE-bench_Multilingual`, MIT)
- **Terminal-Bench 2.0** (`harborframework/terminal-bench-2.0` & `harborframework/terminal-bench-2-leaderboard`, Apache-2.0)
- **Multi-SWE-bench** (`ByteDance-Seed/Multi-SWE-bench`, Apache-2.0)
- **SWE-rebench 2026** (`nebius/SWE-rebench-leaderboard-trajectories`, CC-BY-4.0; see Nebius SWE-rebench / `arXiv:2611.17440`)
- **Longtail-SWE Nov 2026** (`nebius/Longtail-SWE-trajectories`, CC-BY-4.0; `arXiv:2611.17440`)
- **Long-Horizon Terminal-Bench 2.0** (`IntelligenceLab/LHTB-leaderboard`, `IntelligenceLab/Long-Horizon-Terminal-Bench`, Apache-2.0)

**Why three different arm counts appear across this card:**
- **`114` model configurations** in 5-fold calibration: distinct `{lab}/{model}@{scaffold}` pairs across the 6 suites (keeping separate agent scaffolds distinct during training so scaffold effects are modeled separately).
- **`111` arms across `12` labs** in Leave-One-Lab-Out onboarding: excludes 3 single-arm providers (`cursor`, `poolside`, `tencent`) that lack multi-fold cross-lab probe coverage.
- **`76` exported canonical arms across `15` providers** in `router-arms.json` / `model.safetensors`: merges equivalent scaffold/alias variants into canonical `{provider}/{model}:{effort}` IDs for deployment.

## How We Evaluated (and What "Out-of-Fold" Means)

- **Zero-leakage unseen-repository CV (5 folds by repo hash):** for every test fold, both the task encoder ($b(x), \phi(x)$) and every arm's posterior ($\alpha_a, \theta_a, \Sigma_a$), missing-cost imputation, and train-mean costs are fit strictly on training repositories. "OOF" (out-of-fold) means every score is computed on tasks excluded from fitting.
- **Held-out temporal and repo-disjoint splits (previously inspected in `r3.2`):**
  - Two temporal splits (Pools A & B): `SWE-rebench Python 2026-05` (`n=21`, trained on `2026-03..04`) and `SWE-rebench Multilingual 2026-06` (`n=42`, trained on `2026-05`). Temporal encoders drop all tasks with `task_month >= holdout_start` **and** drop later-released suites lacking `task_month` (`Longtail-SWE` Nov 2026 and `LHTB 2.0` Aug 2026). Note that Pools A & B use direct temporal train→test splits with no separate dev/lockbox partition.
  - Two repo-disjoint fold-4 splits (Pools C & D): `10+ Languages SWE-bench fold 4` (`n=62`) and `Longtail-SWE fold 4` (`n=41`), trained on folds 0–3 only. For Pools C & D, `r3.3`–`r3.5` dev selection ran on folds 0–3; however, because `r3.2` runs had already printed all four holdout tables before `r3.3`–`r3.5` were built, none of the four splits are single-use untouched lockboxes.
- **Baselines:** Random model; Best Single Model (OOF); Arm-Only Router (OOF, same `r3.5` cascade physics, zero task features); **Fixed Cascade (OOF best train pair)**; **Fixed Cascade (in-sample oracle pair, upper bound)**; and **Per-task Oracle** (hindsight).
- **Operating configurations evaluated in Tables A–H:**
  1. **Benchmark scale (`r3.5 shipped, train-mean costs` & `1-AI only`):** `lambda = 0.10 / train-mean-arm-cost` (computed strictly on dev/train tasks), using train-fold mean arm costs.
  2. **Exact shipped `route()` verified & bare direct defaults (`lam=0.10`, static `config.json` prices):** uses `lambdaCost = 0.10` and static `config.json` `estCostPerTaskUsd` computed from the exact measured per-trajectory medians across all `27,299` trajectories in `.cache/swe-rebench-outcomes.jsonl` (`96,986` uncached input + `1,215,488` cached input + `14,107` output tokens, 76-arm catalog mean `$0.73`/task), evaluated BOTH with `has_verifier=True` (verified cascade) AND as bare `route(brief)` (`has_verifier=False`, 1-AI direct), scored on **true realized pass rates and true realized USD costs**.
  3. **Pi shipped policy (`pi_shipped` verified & bare direct, `eval-baselines.mjs`):** evaluates `pi-config/bin/pi-router-policy.cjs` exactly as shipped — task risk classification (`RISK_PROFILES` uncalibrated-arm/lemon guardrails `cleanFloor=0.20–0.35`, `silentCap=0.55–0.70`, zero hidden `0.03` discount), `safestFallback` on full veto, and `config.json` prices `@ lam=0.10`, both with verifier (cascade) and without verifier (bare 1-AI direct).
- **Utility & uncertainty:** `Utility = pass rate - lambda x cost`. All confidence intervals and two-sided `p`-values use paired bootstrap (`2,000` task resamples). Cascade scoring assumes tests/CI catch Stage-1 failures (`100%` recall; see Imperfect-Verifier Sensitivity below).

## Results: Baselines With 95% Confidence Intervals

Cost per task is shown in USD (backticked). `Utility = Pass - lambda * Cost` at each table's benchmark `lambda`.

### Held-out temporal splits (Pools A & B) and fold-4 repo-disjoint splits (Pools C & D; previously inspected in `r3.2`)

**A. SWE-rebench Python, 2026-05 temporal holdout (train 2026-03..04)** — `n=21` tasks, `lambda=0.085`, real USD bills.

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 43.0% [28.4, 56.8] | `$1.333` | 0.3165 |
| Best Single Model (OOF) | 66.7% [47.6, 85.7] | `$2.439` | 0.4594 |
| Arm-Only Router (OOF) | 64.0% [44.8, 81.9] | `$1.314` | 0.5283 |
| Fixed Cascade (OOF best train pair) | 62.1% [43.2, 80.0] | `$1.284` | 0.5118 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 64.4% [45.3, 82.5] | `$1.080` | 0.5520 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **64.0% [44.8, 81.9]** | **`$1.314`** | **0.5283** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 59.0% [39.0, 77.1] | `$1.062` | 0.5002 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 59.6% [41.0, 78.1] | `$1.528` | 0.4663 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 59.0% [39.0, 77.1] | `$1.054` | 0.5009 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 58.7% [40.0, 77.1] | `$1.600` | 0.4510 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 59.0% [39.0, 77.1] | `$1.169` | 0.4911 |
| Per-task Oracle (2-AI cascade, hindsight) | 75.2% [57.3, 91.0] | `$0.709` | 0.6921 |

**B. SWE-rebench Multilingual, 2026-06 temporal holdout (train 2026-05)** — `n=42` tasks, `lambda=0.072`, token counts x assumed price table (`2026-12-10`).

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 41.5% [32.3, 50.8] | `$1.343` | 0.3187 |
| Best Single Model (OOF) | 55.7% [42.9, 68.1] | `$1.397` | 0.4566 |
| Arm-Only Router (OOF) | 65.8% [53.7, 77.8] | `$1.073` | 0.5809 |
| Fixed Cascade (OOF best train pair) | 65.8% [53.7, 77.8] | `$1.073` | 0.5809 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 70.1% [58.1, 81.5] | `$1.176` | 0.6163 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **65.8% [53.7, 77.8]** | **`$1.073`** | **0.5809** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 55.2% [42.9, 67.6] | `$0.331` | 0.5286 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 69.7% [57.5, 81.1] | `$1.877` | 0.5620 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 58.1% [45.2, 70.5] | `$1.687` | 0.4595 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 69.7% [57.5, 81.1] | `$1.844` | 0.5644 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 54.3% [41.9, 67.1] | `$1.648` | 0.4242 |
| Per-task Oracle (2-AI cascade, hindsight) | 78.2% [67.0, 89.1] | `$0.734` | 0.7291 |

**C. 10+ Languages SWE-bench, repo-disjoint holdout (fold 4, trained on folds 0–3 only)** — `n=62` tasks, `lambda=0.23`, real USD bills.

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 74.2% [66.3, 81.8] | `$0.431` | 0.6428 |
| Best Single Model (OOF) | 79.0% [67.7, 88.7] | `$0.372` | 0.7049 |
| Arm-Only Router (OOF) | 87.1% [77.4, 95.2] | `$0.204` | 0.8240 |
| Fixed Cascade (OOF best train pair) | 87.1% [77.4, 95.2] | `$0.204` | 0.8240 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 91.9% [85.4, 98.4] | `$0.298` | 0.8507 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **87.1% [77.4, 95.2]** | **`$0.204`** | **0.8240** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 77.4% [66.1, 87.1] | `$0.095` | 0.7522 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 87.1% [77.4, 95.2] | `$0.204` | 0.8240 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 79.0% [67.7, 88.7] | `$0.372` | 0.7049 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 87.1% [77.4, 95.2] | `$0.204` | 0.8240 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 79.0% [67.7, 88.7] | `$0.372` | 0.7049 |
| Per-task Oracle (2-AI cascade, hindsight) | 95.2% [88.7, 100.0] | `$0.097` | 0.9292 |

**D. Longtail-SWE (13 languages), repo-disjoint holdout (fold 4, trained on folds 0–3 only)** — `n=41` tasks, `lambda=0.036`, token counts x assumed price table.

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 62.3% [54.0, 70.9] | `$2.670` | 0.5269 |
| Best Single Model (OOF) | 83.7% [73.2, 92.7] | `$3.547` | 0.7097 |
| Arm-Only Router (OOF) | 89.7% [80.8, 97.3] | `$0.822` | 0.8674 |
| Fixed Cascade (OOF best train pair) | 86.2% [75.6, 95.1] | `$0.760` | 0.8344 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 93.2% [85.1, 99.7] | `$1.737` | 0.8697 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **89.7% [80.8, 97.3]** | **`$0.822`** | **0.8674** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 81.3% [69.9, 91.9] | `$0.996` | 0.7772 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 84.3% [75.1, 92.4] | `$0.755` | 0.8156 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 76.4% [65.0, 87.0] | `$0.580` | 0.7433 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 84.3% [75.1, 92.4] | `$0.755` | 0.8156 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 76.4% [65.0, 87.0] | `$0.580` | 0.7433 |
| Per-task Oracle (2-AI cascade, hindsight) | 95.9% [90.0, 100.0] | `$0.614` | 0.9372 |

### 5-fold unseen-repo cross-validation (all folds; for reference)

**E. SWE-rebench Python, 5-fold unseen-repo CV** — `n=109` tasks, `lambda=0.085`, real USD bills (not a holdout).

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 44.9% [38.7, 51.2] | `$1.207` | 0.3467 |
| Best Single Model (OOF) | 62.9% [54.1, 71.7] | `$2.229` | 0.4399 |
| Arm-Only Router (OOF) | 65.0% [56.7, 72.9] | `$1.076` | 0.5581 |
| Fixed Cascade (OOF best train pair) | 62.7% [54.4, 70.8] | `$1.081` | 0.5353 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 65.0% [56.7, 73.0] | `$1.070` | 0.5586 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **65.0% [56.7, 72.9]** | **`$1.076`** | **0.5581** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 56.0% [47.7, 64.0] | `$0.882` | 0.4846 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 63.6% [55.2, 71.7] | `$1.306` | 0.5246 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 53.2% [45.0, 61.3] | `$0.920` | 0.4539 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 64.0% [55.7, 72.1] | `$1.370` | 0.5236 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 54.9% [46.8, 62.9] | `$0.999` | 0.4637 |
| Per-task Oracle (2-AI cascade, hindsight) | 77.6% [70.2, 84.4] | `$0.626` | 0.7226 |

**F. SWE-rebench Multilingual, 5-fold unseen-repo CV** — `n=111` tasks, `lambda=0.072`, token counts x assumed price table (not a holdout).

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 48.0% [42.3, 54.1] | `$1.368` | 0.3816 |
| Best Single Model (OOF) | 62.2% [54.4, 70.3] | `$5.107` | 0.2539 |
| Arm-Only Router (OOF) | 74.8% [68.0, 81.7] | `$1.031` | 0.6742 |
| Fixed Cascade (OOF best train pair) | 74.4% [67.3, 81.4] | `$1.067` | 0.6669 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 75.3% [68.3, 82.2] | `$1.036` | 0.6785 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **73.8% [66.7, 80.6]** | **`$0.962`** | **0.6684** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 62.3% [54.6, 70.3] | `$0.324` | 0.6001 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 72.3% [65.1, 79.3] | `$1.849` | 0.5897 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 61.6% [54.2, 68.8] | `$1.410` | 0.5147 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 71.5% [64.0, 78.7] | `$2.038` | 0.5681 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 61.1% [53.5, 68.3] | `$1.607` | 0.4951 |
| Per-task Oracle (2-AI cascade, hindsight) | 83.0% [76.6, 88.9] | `$0.564` | 0.7889 |

**G. 10+ Languages SWE-bench, 5-fold unseen-repo CV** — `n=794` tasks, `lambda=0.23`, real USD bills (not a holdout; includes fold-4 repos as test).

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 68.9% [66.4, 71.5] | `$0.431` | 0.5904 |
| Best Single Model (OOF) | 72.3% [69.1, 75.3] | `$0.476` | 0.6135 |
| Arm-Only Router (OOF) | 80.9% [78.1, 83.5] | `$0.196` | 0.7636 |
| Fixed Cascade (OOF best train pair) | 80.9% [78.1, 83.5] | `$0.196` | 0.7636 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 80.9% [78.1, 83.5] | `$0.196` | 0.7636 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **80.9% [78.1, 83.5]** | **`$0.196`** | **0.7636** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 73.0% [70.0, 76.1] | `$0.084` | 0.7112 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 80.9% [78.1, 83.5] | `$0.196` | 0.7636 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 73.8% [70.8, 76.7] | `$0.262` | 0.6779 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 80.9% [78.1, 83.5] | `$0.196` | 0.7636 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 73.8% [70.8, 76.7] | `$0.262` | 0.6779 |
| Per-task Oracle (2-AI cascade, hindsight) | 88.5% [86.3, 90.7] | `$0.110` | 0.8600 |

**H. Longtail-SWE (13 languages), 5-fold unseen-repo CV** — `n=202` tasks, `lambda=0.036`, token counts x assumed price table (not a holdout; includes fold-4 repos as test).

| Method | Pass % [95% CI] | Avg cost / task | Utility |
| --- | --- | --- | --- |
| Random model (expected) | 61.8% [58.1, 65.4] | `$2.749` | 0.5192 |
| Best Single Model (OOF) | 81.5% [76.7, 86.1] | `$3.854` | 0.6764 |
| Arm-Only Router (OOF) | 85.4% [80.7, 89.6] | `$0.899` | 0.8213 |
| Fixed Cascade (OOF best train pair) | 85.0% [80.3, 89.3] | `$1.264` | 0.8049 |
| Fixed Cascade (in-sample oracle pair, upper bound) | 86.7% [82.4, 90.8] | `$0.865` | 0.8363 |
| **CDE-Cortex-1 (`r3.5` shipped, train-mean costs)** | **85.8% [81.1, 89.9]** | **`$1.052`** | **0.8197** |
| CDE-Cortex-1 (`r3.5`, 1-AI only) | 78.4% [72.9, 83.7] | `$1.049` | 0.7461 |
| CDE-Cortex-1 (`r3.5` `route()` verified: `has_verifier=True`, `lam=0.10`, config prices) | 83.3% [78.7, 87.6] | `$0.849` | 0.8022 |
| CDE-Cortex-1 (`r3.5` `route()` bare default: `has_verifier=False`, 1-AI direct) | 71.6% [66.2, 76.7] | `$0.573` | 0.6955 |
| Pi shipped policy (verified cascade, `RISK_PROFILES`, `lam=0.10`, config prices) | 83.3% [78.7, 87.6] | `$0.849` | 0.8022 |
| Pi shipped bare default (no verifier, 1-AI direct, `RISK_PROFILES`) | 71.6% [66.2, 76.7] | `$0.573` | 0.6955 |
| Per-task Oracle (2-AI cascade, hindsight) | 94.7% [91.8, 97.3] | `$0.769` | 0.9195 |

### Paired differences (`CDE-Cortex-1 r3.5` minus baseline; 95% bootstrap CI & two-sided `p`)

`dPass` is in percentage points, `dCost` in USD per task, `dUtility = dPass/100 - lambda * dCost` at each pool's benchmark `lambda`.

| Evaluation | n | `r3.5` vs Fixed Cascade (OOF): dPass [CI] p | dCost | dUtility [CI] p | `r3.5` vs Arm-Only (OOF): dPass / dUtility (p) | `r3.5` vs Best Single (OOF): dPass [CI] p / dCost |
| --- | --- | --- | --- | --- | --- | --- |
| A. SWE-rebench Py (2026-05 holdout) | 21 | +1.9 [-1.5, +6.5] p=0.421 | `+$0.030` | +0.0165 [-0.0217, +0.0660] p=0.496 | +0.0 / +0.0000 (p=1.000) | -2.7 [-10.1, +2.7] p=0.496 / `-$1.125` |
| B. SWE-rebench Multi (2026-06 holdout) | 42 | +0.0 [+0.0, +0.0] p=1.000 | `+$0.000` | +0.0000 [+0.0000, +0.0000] p=1.000 | +0.0 / +0.0000 (p=1.000) | +10.1 [+5.1, +15.9] p=0.001 / `-$0.324` |
| C. SWE-bench 10+ lang (fold 4 holdout) | 62 | +0.0 [+0.0, +0.0] p=1.000 | `+$0.000` | +0.0000 [+0.0000, +0.0000] p=1.000 | +0.0 / +0.0000 (p=1.000) | +8.1 [+1.6, +16.1] p=0.013 / `-$0.167` |
| D. Longtail-SWE 13 lang (fold 4 holdout) | 41 | **+3.5 [+0.3, +7.9] p=0.036** | `+$0.061` | +0.0330 [-0.0001, +0.0766] p=0.051 | +0.0 / +0.0000 (p=1.000) | +6.0 [-4.9, +16.5] p=0.275 / `-$2.725` |
| E. SWE-rebench Py (5-fold CV) | 109 | **+2.2 [+0.5, +4.6] p=0.006** | `-$0.005` | **+0.0228 [+0.0049, +0.0463] p=0.006** | +0.0 / +0.0000 (p=1.000) | +2.0 [-0.8, +4.8] p=0.150 / `-$1.154` |
| F. SWE-rebench Multi (5-fold CV) | 111 | -0.6 [-2.4, +1.1] p=0.484 | `-$0.106` | +0.0015 [-0.0170, +0.0200] p=0.910 | **-1.1 (p=0.001)** / -0.0058 (p=0.142) | +11.6 [+7.1, +16.2] p=0.001 / `-$4.145` |
| G. SWE-bench 10+ lang (5-fold CV) | 794 | +0.0 [+0.0, +0.0] p=1.000 | `+$0.000` | +0.0000 [+0.0000, +0.0000] p=1.000 | +0.0 / +0.0000 (p=1.000) | +8.6 [+6.4, +10.7] p=0.001 / `-$0.280` |
| H. Longtail-SWE 13 lang (5-fold CV) | 202 | +0.7 [-3.0, +4.2] p=0.670 | `-$0.212` | +0.0148 [-0.0253, +0.0541] p=0.430 | +0.4 (p=0.719) / -0.0017 (p=0.621) | +4.2 [+0.3, +8.3] p=0.034 / `-$2.802` |

**Reading the tables plainly:**

- **What `r3.3`–`r3.5` fixed vs earlier `r3.1`/`r3.2`:** tightening the language axis prior (`0.12 -> 0.03`), switching to binary-TF stopword hashing + word-boundary features, calibrating latent correlations (`0.72/0.66`), zeroing all unobserved runtime feature slots, adding the `1.20x` conditional Stage-2 cost multiplier, removing all unmeasured verifier constants (`0.03` discount & `0.8` cascade threshold), and switching 12-lab onboarding to uncentered Rasch 1D IRT eliminated the previous `-1.6` pt (`p=0.037`) loss vs Fixed Cascade on SWE-rebench Multilingual (`+1.0` pt vs old prior, `p=0.007`), cut SWE-bench dev4 cost by `-$0.035`/task (`dUtil +0.0108, p=0.023`), and cut Longtail-SWE 5-fold CV cost by `-$0.728`/task (`-41%`). Still, on SWE-rebench Multilingual (`F`), `r3.5` remains `-1.1` pts (`p=0.001`) behind Arm-Only in pass rate (while saving `-$0.070`/task, utility `-0.0058`, `p=0.142`).
- **Matched-budget & call-share checks (`eval-baselines.mjs`):** on USD pools A–D, budget-matched `r3.5` ties or beats Fixed OOF on 7 of the 8 main splits (`-0.4` pts, `p=0.638` on `B cv5`, within noise), and is `-3.1` pts (`p=0.011`) on the additional `Longtail dev4` split when forced to `$0.93` vs `$1.04`. On **zero-price-assumption frontier call-share** (`lambda=0.15`), `r3.5` achieves `70.6%` (`38%` Fable calls) vs Fixed OOF `65.8%` (`0%` Fable) on Pool B temporal (`+4.8` pts, `p=0.075`; `+3.5` pts vs Arm-Only), and `89.0%` (`21.6%` Opus calls) vs Best Single `81.5%` (`100%` Opus, `+7.5` pts, `p=0.001`) on Pool D 5-fold CV. (Budget-matching call-share degenerates to 1-AI mode because the OOF fixed pair makes `0%` frontier calls.)
- **Exact shipped `route()` defaults & evaluated Pi shipped policy (`lambda=0.10` + static `config.json` prices, verified cascade AND bare direct):** aligning `lambdaCost=0.10` and `config.json`'s `estCostPerTaskUsd` to the exact measured per-trajectory medians across all `27,299` runs in `.cache/swe-rebench-outcomes.jsonl` (`96,986` uncached in + `1,215,488` cached in + `14,107` out, 76-arm catalog mean `$0.73`/task) matches or edges Fixed OOF (`@ lam=0.10`) in verified cascade mode on all 3 SWE-bench slices (`80.9% @ $0.196` CV5, `87.1% @ $0.204` fold-4, `80.6% @ $0.204` dev4), ties on `SWE-rebench Python CV5` (`63.6% @ $1.306`, `dUtility = -0.0090, p=0.624`) and `SWE-rebench Multi temporal` (`69.7% @ $1.877`, `p=0.236`), and has zero significant utility losses across all 3 Longtail-SWE slices (`p >= 0.073`, though pass rate is `-3.5` to `-3.7` pts on Longtail CV5/dev4 at slightly lower cost). Significant utility losses vs Fixed OOF (`@ lam=0.10`) remain on **2 of 10** USD slices (`A temporal` `-0.049`, `p=0.045`; `B cv5` `-0.096`, `p=0.001`) because a uniform token bundle cannot capture 2–4x per-model reasoning-token differences. **Pi's shipped verified policy (`pi_shipped`)** matches `route(has_verifier=True)` identically (`dUtility = 0.0000`, `0%` abstention) on all 6 slices of Pools C & D, ties on `A cv5` (`p=0.581`) and `B temporal` (`p=0.534`), and loses utility vs Fixed OOF (`@ lam=0.10`) on **`A temporal` (`-0.0660`, `p=0.015`; `-0.0168`, `p=0.079` vs `route()`)** and **`B cv5` (`-0.1230`, `p=0.001`; `-0.0270`, `p=0.004` vs `route()`)**. **Bare no-verifier direct defaults (`has_verifier=False`, Tables A–H)** match identically between `route()` and Pi on all 6 slices of Pools C & D (`73.8% @ $0.262` SWE-bench CV5, `+1.5` pts and `-45%` cost vs Best Single `p=0.001`; `71.6% @ $0.573` Longtail CV5, `-9.9` pts and `-85%` cost vs Opus 5.5 `dUtility=+0.229, p=0.001`) and cut cost `59–72%` on Pools A & B at `-9.7` pts (`A cv5`) / `-0.5` pts (`B cv5`) vs Best Single. **Production guidance:** pass your measured per-task costs via `route(..., costs={...})` and enable `has_verifier=True` whenever automated tests exist.

## Imperfect-Verifier Sensitivity

Cascade results above assume tests/CI catch **every** Stage-1 failure (`100%` recall). If a fraction of Stage-1 failures goes undetected, that wrong patch is accepted and no fallback runs. Router decisions are unchanged; only realized outcomes change. Pass % on the four 5-fold evaluations:

| Pool | Stage-1 failure-detection recall | Fixed Cascade (OOF) | Arm-Only Router (OOF) | CDE-Cortex-1 (`r3.5`) | `r3.5` vs Fixed: dPass pts [95% CI] p |
| --- | --- | --- | --- | --- | --- |
| **E. SWE-rebench Python (`n=109`)** | | | | | |
| | 100% | 62.7% | 65.0% | 65.0% | +2.2 [+0.5, +4.6] p=0.006 |
| | 90% | 61.9% | 63.9% | 63.9% | +2.0 [+0.5, +4.1] p=0.006 |
| | 80% | 61.1% | 62.9% | 62.9% | +1.8 [+0.4, +3.6] p=0.006 |
| | 70% | 60.3% | 61.9% | 61.9% | +1.6 [+0.4, +3.2] p=0.006 |
| **F. SWE-rebench Multilingual (`n=111`)** | | | | | |
| | 100% | 74.4% | 74.8% | 73.8% | -0.6 [-2.4, +1.1] p=0.484 |
| | 90% | 73.2% | 73.6% | 72.5% | -0.7 [-2.3, +0.9] p=0.385 |
| | 80% | 72.0% | 72.3% | 71.2% | -0.8 [-2.2, +0.6] p=0.275 |
| | 70% | 70.8% | 71.1% | 69.9% | -0.9 [-2.2, +0.4] p=0.180 |
| **G. 10+ Languages SWE-bench (`n=794`)** | | | | | |
| | 100% | 80.9% | 80.9% | 80.9% | +0.0 [+0.0, +0.0] p=1.000 |
| | 90% | 80.1% | 80.1% | 80.1% | +0.0 [+0.0, +0.0] p=1.000 |
| | 80% | 79.3% | 79.3% | 79.3% | +0.0 [+0.0, +0.0] p=1.000 |
| | 70% | 78.5% | 78.5% | 78.5% | +0.0 [+0.0, +0.0] p=1.000 |
| **H. Longtail-SWE (`n=202`)** | | | | | |
| | 100% | 85.0% | 85.4% | 85.8% | +0.7 [-3.0, +4.2] p=0.670 |
| | 90% | 83.9% | 84.1% | 84.5% | +0.6 [-2.9, +4.0] p=0.678 |
| | 80% | 82.7% | 82.8% | 83.2% | +0.5 [-2.9, +3.7] p=0.724 |
| | 70% | 81.5% | 81.4% | 81.9% | +0.4 [-2.9, +3.5] p=0.767 |

Measured slopes: **`0.78` to `1.29` percentage points of pass rate lost per `10%` of Stage-1 failures missed** on the four 5-fold pools (`0.50` to `1.33` points across all holdout + CV splits). Without a reliable verifier, set `has_verifier=False` (or `allow_cascade=False`) so `route()` does not cascade.

## Calibration and 12-Lab Onboarding (All 6 Benchmarks, Strict 5-Fold Unseen-Repo)

Reproduced by `zig build run-train -Doptimize=ReleaseFast -- --dump-cal` (`2,130` tasks, `114` configs, `58,040` runs):

| Measurement | Result |
| --- | --- |
| Pass forecast (`58,040` runs) | **`1.0%` Expected Calibration Error (ECE = `0.0102`, 10-bin `q-ECE 1.1%`)**, **`0.756` ROC-AUC (`0.7557`)**. Beats Arm-Only baseline (`1.3%` ECE = `0.0133`, `0.749` ROC-AUC = `0.7492`) on both calibration error (`-23%` relative ECE) and ranking. |
| Per-benchmark Pass `ROC-AUC` (`r3.5` / Arm-Only) | SWE-bench Verified `0.550` / `0.534`, SWE-bench Multilingual `0.592` / `0.568`, Terminal-Bench 2.0 `0.680` / `0.686`, Multi-SWE-bench `0.631` / `0.626`, SWE-rebench Python `0.608` / `0.585`, SWE-rebench Multilingual `0.661` / `0.643`, Longtail-SWE `0.716` / `0.697`, LHTB 2.0 `0.682` / `0.696`. Improves on 6 of 8 suites. |
| Deployed Silent-Flaw\|Fail forecast (`28,012` failures, **zero oracle suite ID**) | **`3.9%` ECE (`0.0392`, 10-bin `q-ECE 4.0%`)**, **`0.815` ROC-AUC (`0.8153`)** — matches Arm-Only overall (`3.8%` ECE = `0.0384`, `0.817` ROC-AUC = `0.8167`). Per-suite `ROC-AUC` (`r3.5` / Arm-Only): Terminal-Bench 2.0 `0.640` / `0.588` (`+5.2`), Multi-SWE-bench `0.565` / `0.575` (`-1.0`), SWE-rebench Python `0.829` / `0.827` (`+0.2`), SWE-rebench Multilingual `0.333` / `0.336` (`-0.3`), Longtail-SWE `0.699` / `0.702` (`-0.3`), LHTB 2.0 `0.760` / `0.748` (`+1.2`). Proxy label (see Limitations). |
| Onboarding an unseen AI lab (`12` labs, `111` models; lab- & repo-disjoint) | Before tests (`50%` blind guess): **`23.9%`** avg error. **12 Random probes:** `Beta(1,1)` `(passes+1)/14` = `11.1%` \| 2-line Logit Offset (`Off`) = `10.0%` \| **`CDE-Cortex-1 1D IRT` = `9.4%`** (beats `Off` on **11/12 labs**, 1 tie, 0 losses). **12 Easy smoke tests (probe shift):** `Beta(1,1)` = `36.4%` \| `Off` = `11.1%` \| **`IRT` = `10.5%`** (**`-71%`** vs `Beta`, beats `Off` on **7/12 labs**). **12 Hard probes (probe shift):** `Beta(1,1)` = `29.7%` \| `Off` = `14.6%` \| **`IRT` = `12.5%`** (**`-58%`** vs `Beta`, **`-2.1` pts** vs `Off`, beats `Off` on **9/12 labs**). Honest scope: brand-new-lab unseen-repo per-task ranking starts near chance (`TextAUC = 0.524`). |

## Benchmark Charts

Reproduce all five SVGs with `node train/generate-charts.mjs` (needs `.cache/` and `zig build run-train`). Each chart states its verifier assumption and mechanism-matched baselines directly on the figure.

![2026 Frontier Models: Verified Cross-Lab Cascading Beats GPT-5.5 xhigh at 2.1x Lower Cost](charts/pareto-cost-quality.svg)

![10 Languages + Other (SWE-bench): Verified Cross-Lab Routing and Cost Frontier](charts/multilingual-swebench.svg)

![Nov 2026 Frontier (13 Languages): Cross-Lab Cascading Beats Opus 5.5 (2 Tries)](charts/frontier-nov2026-longtail.svg)

![Before Calling Any AI, CDE-Cortex-1 Forecasts Success and Silent-Bug Risk](charts/calibration-reliability.svg)

![12-Test New-Lab Onboarding: Uncentered Rasch 1D IRT Beats Simple Avg and 2-Line Logit Offset](charts/cat-lolo-convergence.svg)

Headline numbers from the charts (unseen-repo 5-fold CV; curve "saver" and "peak" points come from a `lambda` sweep, so they are slightly more optimistic than the fixed-`lambda` tables above):

- **SWE-rebench Python (`n=109`):** OOF best fixed cascade gets `62.7%` at `$1.08`/task; `CDE-Cortex-1` (`r3.5`) reaches **`65.0%` at `$1.08`** (`+2.2` points, paired bootstrap `p=0.006`, `2.1x` cheaper than `GPT-5.5 xhigh` at `62.9% @ $2.23`) and up to `65.9%` at `$2.02` (`-36%` cost vs `GPT-5.5 xhigh` 2 tries at `66.6% @ $3.17` exact conditional bill).
- **10+ Languages SWE-bench (`n=794`):** using 1 AI only, `CDE-Cortex-1` reaches `73.9%` at `$0.20` (`-44%` cost vs `Gemini 3 Flash` at `74.8%`, `3.0x` cheaper than `Claude 4.6 Opus` at `74.1%`). At benchmark `lambda=0.23`, `r3.5` ties OOF fixed cascade & Arm-Only at `80.9% @ $0.20`; the sweep peak reaches `81.4% @ $0.21` (`p=0.040` vs OOF fixed).
- **Longtail-SWE (`n=202`):** `CDE-Cortex-1` (`r3.5`) gets **`89.0%`** calling Opus 5.5 on `22%` of tasks — matching Arm-Only (`89.0% @ 22%`) and tying the in-sample fixed `GPT-6.1 Sol -> Opus 5.5` pair (`89.0% @ 22%`), while beating `Opus 5.5` alone (`81.5%` 1 try, `86.6%` 2 tries) and OOF Fixed Cascade (`86.5%` at `0%` Opus). The highest-pass in-sample Opus-fallback pair (`GPT-5.6 Luna -> Opus 5.5`) gets `90.1%` at `29%` Opus. (Note: `"% Opus calls"` counts only Opus invocations; Stage-1 non-Opus models still incur API cost — see Table H for USD costs.)

## Quickstart

```python
import sys
from huggingface_hub import snapshot_download

pack_dir = snapshot_download("thundron/cde-cortex-1")
sys.path.insert(0, pack_dir)
from reference_loader import BayesianIrtRouter

router = BayesianIrtRouter.from_safetensors(pack_dir)   # pure Python, zero external dependencies

live_costs = {}  # optional: e.g. {"anthropic/claude-opus-5-5:high": 1.80} in USD per task
out = router.route(
    "Fix unsafe raw pointer aliasing bug in src/ring.rs",
    language="rust",   # optional; pass explicitly when known (brief-only inference is ~52% accurate)
    has_verifier=True, # enables 2-stage cascade (preserves default verifier_strength=0.65); omit for direct dispatch
    costs=live_costs,
)

print(out["decision"])      # "cascade"  (omitting has_verifier returns "direct"; vetoed returns "abstain")
print(out["selected"])      # "deepseek/deepseek-v4.1-flash:max"
print(out["cascade"])       # {"stage1": "deepseek/deepseek-v4.1-flash:max", "stage2": "openai/gpt-6-astra:medium", "pBoth": 0.962, "expectedCost": 0.217, ...}
print(out["difficulty"])    # -0.8316
print(out["axes_dict"]["systems_unsafe"], out["axes_dict"]["lang_rust_zig"])  # 0.9727  1.0
row = next(c for c in out["candidates"] if c["arm"] == out["selected"])
print(row["pPred"], row["pLcb"], row["pSilentUcb"], row["estCost"])
# 0.8901  0.8408  0.1097  0.0863   (pass chance, conservative lower bound, silent-bug upper bound, USD)
```

`route()` runs `extract_structured_features()` automatically so the 32 task features are always populated (no blind execution), verifies pack SHA-256 `contentHashes` at load time, and implements the **exact same routing policy as Pi** (`pi-router.cjs` / `pi-router-policy.cjs`: cascading is gated purely on explicit boolean `has_verifier=True` / `--verify-cmd` with zero hidden `0.03` discount or `0.8` threshold, omitting `has_verifier` safely returns `"direct"`, and both runtimes agree to `<1e-12` on pass/silent-flaw probabilities and 20/20 on decisions across all 6 parity regimes — including zero-override default-vs-default direct & cascade and real `router-arms.local.json`). Pass `language=` explicitly whenever your harness knows the repository language (auto-detection from brief text alone via `infer_language()` has `51.6%` exact-cluster accuracy when file extensions are absent). Add `max_silent_ucb=0.10` or `min_clean_lcb=0.60` to veto risky models (`"abstain"` if every candidate is vetoed). To list ranked arms without cost routing: `router.rank_arms(brief)[:5]`.

Standard `safetensors` inspection:

```python
from safetensors import safe_open

with safe_open(f"{pack_dir}/model.safetensors", framework="numpy") as f:
    print("Metadata:", f.metadata())
    for k in f.keys():
        t = f.get_tensor(k)
        print(f"  {k:<32} shape={t.shape} dtype={t.dtype}")
```

## Limitations and Assumptions

1. **Fixed-cascade & arm-only parity on static pools (and why full-catalog routing often picks the same top pair).** On fixed pools where a good pair can be selected from training data, cross-lab cascading — not per-task routing — delivers the large win over single models. `r3.5` intentionally uses strong shrinkage on task/language axes (`0.004` / `0.03`) to prevent noisy over-switching; as a result, on the full 76-arm catalog (where late-2026 frontier models like `deepseek-v4.1-flash:max` and `gpt-6-astra:medium` dominate overall skill/cost), `route()` frequently selects the same top frontier pair across diverse briefs unless `candidate_arms`, `costs`, or safety vetoes narrow the pool. Note also that `openai/gpt-6-astra:medium` has only `77` verified training observations (LHTB 2.0 only) and wider posterior uncertainty (`sigma=0.342` vs `0.274` for `claude-opus-5-5:high`, `n=202`). The distinct advantages of `CDE-Cortex-1` are calibrated pre-run uncertainty (`1.0%` ECE), automatic pair selection & safety vetoes, and difficulty-adjusted 12-task onboarding of new models (`9.4%` vs `10.0%` 2-line logit offset / `11.1%` `Beta(1,1)` on random probes; `10.5%` vs `11.1%` / `36.4%` on easy smoke tests; `12.5%` vs `14.6%` / `29.7%` on hard probes).
2. **Verifier assumption, `verifier_strength` sensitivity & Pi guardrails.** Cascade gains assume tests/CI catch Stage-1 failures (cascading is disabled unless `has_verifier=True` or `--verify-cmd` is explicitly supplied). Measured sensitivity: `0.50` to `1.33` points lost per `10%` of missed failures (`0.78–1.29` on 5-fold CV pools). Because public benchmarks carry constant `f[3]=0.65` (`sf_kappa_verifier=0.0`), changing `verifier_strength` shifts `pSilentUcb` only slightly via `phi[14]` (`~1.2` pts across `[0, 1]`, `~0.4` pts between `0.3` and `0.65`) and does not flip routing decisions on its own in `reference_loader.py` (in Pi, `verifierStrength < 0.4` classifies irreversible tasks as `high_stakes` and `< 0.8` enables `recon_then_reroute`). Likewise, Pi's policy floors (`cleanFloor = 0.20–0.35`, `silentCap = 0.55–0.70`) are hand-set **uncalibrated-arm / lemon guardrails** (blocking `neutral_prior` and failing models without over-abstaining on hard SWE tasks); because mathematically `pSilentUcb <= 1 - pCleanLcb`, only ~2.8% of calibrated brief-model pairs exceed `0.55`, so callers wanting tighter per-arm caps must pass explicit `max_silent_ucb` / `min_clean_lcb`.
3. **Proxy silent-flaw label on public data.** On the 6 public benchmarks, `"silent_flaw"` means *finished without a runtime crash/error but failed the hidden evaluation tests* (not a true visible-tests-pass-but-hidden-tests-fail split, which exists only in our 20-task local verification suite in `benchmarks/coding-agent-v1/`). Overall deployed AUC (`0.815`) matches Arm-Only (`0.817`).
4. **Static default prices vs per-model token usage.** `config.json` `estCostPerTaskUsd` (`2026-12-10` analyst list-price estimates) uses the exact measured per-trajectory medians across all `27,299` runs in `.cache/swe-rebench-outcomes.jsonl` (`96,986` uncached input + `1,215,488` cached input + `14,107` output tokens, 76-arm catalog mean `$0.73`/task). That aligns verified `route(has_verifier=True)` (`lambda=0.10`) with 8 of 10 USD benchmark slices (0/6 significant utility losses on Pools C & D, and no significant loss on `A cv5` or `B temporal`), and aligns Pi's shipped policy identically on all 6 slices of Pools C & D, but a uniform token bundle still cannot capture 2–4x per-model reasoning-token differences (causing significant utility losses on `A temporal` [`p=0.045` loader / `p=0.015` Pi] and `B cv5` [`p=0.001` both], and `-3.5` to `-3.7` pts lower pass rate at slightly lower spend on Longtail CV5/dev4). Always pass observed per-task costs via `costs={...}` in production.
5. **Holdout sample sizes, adaptive history & onboarding selection.** Early 5-fold CV runs guided pre-`r3.3` exploration, and `r3.2` runs had already printed the temporal (`2026-05`, `2026-06`) and fold-4 holdout tables before `r3.3`–`r3.5` were built — so although `r3.3`–`r3.5` Pools C & D dev selection used folds 0–3 only (and Pools A & B use direct temporal train→test splits), none of the four holdouts are single-use untouched lockboxes. They are also small (`n=21` to `n=62`), so 95% confidence intervals are wide; settling any fine routing lift over arm-only averages requires a larger fresh holdout. Similarly, switching onboarding from centered-`b` (`10.7%`) to uncentered Rasch 1D IRT (`9.4%`) in `r3.5` was motivated by inspecting the 12-lab LOLO offset comparison (not an out-of-sample check on unseen labs; it beats `Off` on `11/12` random, `7/12` easy, `9/12` hard labs).
6. **Zeroed unobserved runtime slots & integrity checksum scope.** Structured slots `0, 2, 17–21, 29–31` (runtime action mode, session-digest thrash/error counts, workspace metadata) are never populated in public benchmark data and therefore carry exact `0.0` weight in `r3.5` (zero uncalibrated drift when passed from live harnesses). Load-time SHA-256 `contentHashes` verification (`verify_hashes=True` in Python and Pi) fails closed on missing/mismatched hashes (including `router-core.wasm`) to catch accidental corruption and cross-runtime drift, but because hashes reside in unsigned `config.json`, they do not protect against an adversary who can also edit `config.json` (pin the Git or Hub commit hash for cryptographic authenticity).
7. **Synthetic prompt fallback on LHTB 2.0.** `31` of `77` (`40%`) Long-Horizon Terminal-Bench 2.0 tasks lacked upstream prompt text at fetch time and used standardized fallback descriptions (`fetch-frontier-2026.py`).
8. **ASCII-only tokenizer, range guards & padding scope.** Only ASCII `[a-z0-9_-]` tokens feed the 2048-bucket binary-TF hash; non-ASCII-only briefs (e.g., pure CJK or emoji), empty strings, pure punctuation, and pure character padding (`"x"*60000`, `"ab"*30000`) yield zero usable tokens and trigger fail-closed `"abstain"` in `route()`. Binary-TF hashing resists repeated-word/character padding, though injecting thousands of distinct random ASCII words still populates buckets. `reference_loader.py` rejects wrong-length, `NaN`/`Inf`, or out-of-range structured features (`[0, 1]` for binary/unit slots, `[0, 20]` for `log1p`/count slots).
9. **Public benchmark scope.** Numbers reflect SWE-bench-style issue fixing and terminal benchmarks; calibrate arms on your own repository via `laplace_update()` / `cat_fisher_gain()` before trusting absolute probabilities on private codebases.

## Related Work

`CDE-Cortex-1` builds on ideas from LLM cascades and routers: [FrugalGPT](https://arxiv.org/abs/2305.05176) (cascades to cut cost), [RouterBench](https://arxiv.org/abs/2403.12031) (router benchmark), [RouteLLM](https://arxiv.org/abs/2406.18665) (learned routers from preference data), and [IRT-Router](https://arxiv.org/abs/2506.01048) (item-response-theory routing). Its differences are open-world model skill profiles (onboarding unseen labs in 12 probes without retraining, robust to easy/hard probe shift), calibrated pre-run uncertainty with deployed silent-bug forecasts, and a tiny zero-dependency WASM/Safetensors runtime.

## License

Apache-2.0 (`LICENSE`, `11,377 bytes`). Copyright 2026 Axeleron Tech di Lorenzo Alberto Maria Ambrosi.
