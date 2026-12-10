#!/usr/bin/env node
// Leak-free baseline & modeling evaluation harness for CDE-Cortex-1 (r3.5) on 4 public pools.
//
// Pools (all from `.cache/`, brief hashing via packs/coding-agent-v1/router-core.wasm):
//   A  rebench_py_2026_spring  Python, real USD bills, swelike-py scaffold          temporal holdout 2026-05  + 5-fold repo CV
//   B  rebench_multi_2026_07   5 languages, swelike, token-derived USD + share      temporal holdout 2026-06  + 5-fold repo CV
//   C  swebench                10 named + other languages, real USD bills           dev folds 0-3, lockbox fold 4 + 5-fold CV
//   D  longtail_swe_2026       13 languages, swelike, token USD + Opus share        dev folds 0-3, lockbox fold 4 + 5-fold CV
//
// LEAK CONTROL
//   * Every split is a list of partitions {train tasks, test tasks, encoder}. The encoder (difficulty + phi) and every
//     arm posterior / cost model / missing-cost imputation / fixed-cascade pair / learned correlation is fit ONLY on the
//     partition's train tasks.
//   * Temporal encoders drop every task whose task_month >= the holdout start AND drop suites released after May/June
//     2026 that lack task_month metadata (longtail Nov 2026, lhtb Aug 2026). Lockbox encoders drop every task with
//     fold===4 (repo disjoint). Dev encoders drop fold===vf and fold===4.
//   * Operating points (lambda) are pre-declared from train/dev tasks ONLY: 0.10 / train-mean-arm-cost (rounded to 2 sf)
//     for benchmark-scale tables, PLUS exact shipped `route()` defaults (`lambda=0.10` + static `config.json` prices)
//     and Pi's exact shipped RISK_PROFILES policy (`pi_shipped`: betaLcb + silentCap + cleanFloor vetoes + safestFallback).
//   * The "budget-matched" row picks lambda from a grid to match the fixed-cascade's realized test COST only.
//
// Usage: node train/eval-baselines.mjs [--json-out results.json] [--boot 2000]

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const packDir = resolve(repoRoot, "packs", "coding-agent-v1");
const cacheDir = resolve(repoRoot, ".cache");
const packConfig = JSON.parse(readFileSync(join(packDir, "config.json"), "utf8"));

let jsonOut = null;
let BOOT = 2000;
for (let i = 2; i < process.argv.length; i++) {
	if (process.argv[i] === "--json-out" && i + 1 < process.argv.length) jsonOut = resolve(process.argv[++i]);
	else if (process.argv[i] === "--boot" && i + 1 < process.argv.length) BOOT = Number(process.argv[++i]);
}

const MAX_BRIEF_BYTES = 65_536;
const N_STRUCT = 32;
const N_BUCKETS = 2048;
const D = 16;
const N_FOLDS = 5;
const MIN_VAR = 0.001;
const MAX_VAR = 4.0;
const SQRT2PI = Math.sqrt(2 * Math.PI);
const PRIOR_ALPHA_VAR = 1.50;
// r3.5 shipped priors (matching src/export.zig & src/train.zig: language axes tightened to 0.03)
const PRIOR_AXIS_VARS_R33 = [
	0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004,
	0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.004, 0.004,
];
const SILENT_AXIS_INDICES = [0, 1, 2, 3, 5, 6, 7, 14];
const D_SILENT = 8;
const SILENT_ALPHA_VAR = 0.85;
const SILENT_AXIS_VAR = 0.03;
const PI_RISK_PROFILES = {
	mechanical: { betaLcb: 1.0, silentCap: 0.70, cleanFloor: 0.20 },
	explore: { betaLcb: 1.25, silentCap: 0.70, cleanFloor: 0.20 },
	routine: { betaLcb: 1.25, silentCap: 0.65, cleanFloor: 0.25 },
	core: { betaLcb: 1.65, silentCap: 0.60, cleanFloor: 0.30 },
	high_stakes: { betaLcb: 2.0, silentCap: 0.55, cleanFloor: 0.35 },
};
function classifyPiRisk(raw32) {
	if (raw32[0] >= 0.5) return raw32[14] >= 0.5 ? PI_RISK_PROFILES.mechanical : PI_RISK_PROFILES.explore;
	if (raw32[9] >= 0.5 || raw32[12] >= 0.5 || (raw32[2] >= 0.5 && raw32[3] < 0.4)) return PI_RISK_PROFILES.high_stakes;
	if (raw32[10] >= 0.5 || raw32[11] >= 0.5) return PI_RISK_PROFILES.core;
	if (raw32[14] >= 0.5 && raw32[3] >= 0.4) return PI_RISK_PROFILES.mechanical;
	return PI_RISK_PROFILES.routine;
}
// Ablation comparison: old unshrunk language prior (0.12)
const PRIOR_AXIS_VARS_OLD12 = [
	0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004,
	0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.004, 0.004,
];

const DEF_LAMBDA = Number(packConfig.policyDefaults?.lambdaCost ?? 0.10);
const R_SAME = Number(packConfig.policyDefaults?.cascadeLatentCorrSameLab ?? 0.72);
const R_CROSS = Number(packConfig.policyDefaults?.cascadeLatentCorrCrossLab ?? 0.66);
const FAIL_COST_MULT = Number(packConfig.policyDefaults?.cascadeFailCostMult ?? 1.20);
const R_PSEUDO = 25;
const RECALLS = [1.0, 0.9, 0.8, 0.7];
const T0 = Date.now();

const EFFORT_COST_MULT = { off: 0.5, minimal: 0.5, low: 0.7, medium: 1.0, high: 1.5, xhigh: 2.0, max: 2.5 };

// Assumed public list prices, USD per 1M tokens {in (uncached), cached-in, out}. DATED 2026-12-10.
// Aligned 100% with packs/coding-agent-v1/config.json `referencePrices`. Analyst assumptions, NOT vendor invoices.
const PRICE_DATE = packConfig.referencePrices?.asOf || "2026-12-10";
const PRICES = {
	"claude-fable-5": [15.0, 1.5, 75.0],
	"claude-opus-5": [5.0, 0.5, 25.0],
	"claude-opus-5.5": [5.0, 0.5, 25.0],
	"claude-sonnet-5": [3.0, 0.3, 15.0],
	"deepseek-v4-pro": [0.55, 0.055, 2.2],
	"deepseek-v4-flash": [0.14, 0.014, 0.28],
	"deepseek-v4.1-flash": [0.14, 0.014, 0.28],
	"glm-5.2": [1.0, 0.2, 3.2],
	"glm-5.3-flash": [0.3, 0.06, 1.2],
	"gpt-5.6-luna": [0.25, 0.025, 2.0],
	"gpt-5.6-sol": [1.75, 0.175, 14.0],
	"gpt-6.1-sol": [2.5, 0.25, 20.0],
	"grok-4.5": [2.0, 0.5, 10.0],
	"mimo-v2.5-pro": [0.4, 0.08, 1.6],
	"minimax-m3": [0.3, 0.03, 1.2],
	"qwen3.5-35b-a3b": [0.2, 0.04, 0.8],
	"qwen3.6-27b": [0.3, 0.06, 1.2],
	"qwen3.6-35b-a3b": [0.25, 0.05, 1.0],
	"qwen3.8-27b": [0.3, 0.06, 1.2],
	"kimi-k3": [0.6, 0.15, 2.5],
	"kimi-k3.1-pro": [1.0, 0.2, 4.0],
};
function tokenCostUsd(model, inTok, cachedTok, outTok) {
	const base = model.replace(/@.*$/, "");
	const p = PRICES[base];
	if (!p) throw new Error(`no price for model ${model}`);
	const cached = Math.min(cachedTok, inTok);
	return ((inTok - cached) * p[0] + cached * p[1] + outTok * p[2]) / 1e6;
}

const MODEL_ALIASES = {
	"claude-4-5-haiku": "claude-haiku-4-5",
	"claude-4-5-opus": "claude-opus-4-5",
	"claude-4-5-sonnet": "claude-sonnet-4-5",
	"claude-4-6-opus": "claude-opus-4-6",
	"claude-opus-4.6": "claude-opus-4-6",
	"claude-opus-4.7": "claude-opus-4-7",
	"claude-opus-4.8": "claude-opus-4-8",
	"claude-opus-5.5": "claude-opus-5-5",
	"claude-sonnet-4.6": "claude-sonnet-4-6",
	"deepseek-3-2": "deepseek-v3.2",
	"gemini-3.1-pro-preview": "gemini-3.1-pro",
	"minimax-2-5": "minimax-m2.5",
	"kimi-k2-5": "kimi-k2.5",
	"gpt-5-2": "gpt-5.2",
	"gpt-5-2-codex": "gpt-5.2-codex",
};
function configEstCostUsd(lab, model) {
	const [rawBase, effort = "medium"] = model.split("@");
	const canon = MODEL_ALIASES[rawBase] || rawBase;
	const fullKey = `${lab}/${canon}`;
	const models = packConfig.referencePrices?.models || {};
	const entry = models[fullKey];
	if (!entry || typeof entry.estCostPerTaskUsd !== "number") {
		throw new Error(`config.json referencePrices missing explicit entry for ${fullKey} (from ${lab}/${model})`);
	}
	return entry.estCostPerTaskUsd * (EFFORT_COST_MULT[effort] ?? 1.0);
}

// ── numeric helpers (matched to src/irt.zig & reference_loader.py) ──
function upperLen(n) { return (n * (n + 1)) / 2; }
function upperIdx(n, r, c) { if (r > c) { const t = r; r = c; c = t; } return (r * (2 * n - r + 1)) / 2 + (c - r); }
function align16(n) { return (n + 15) & ~15; }
function fnv1a32(str) { let h = 0x811c9dc5; for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; } return h >>> 0; }
function sigmoid(z) { if (z >= 0) return 1 / (1 + Math.exp(-Math.min(z, 60))); const e = Math.exp(Math.max(z, -60)); return e / (1 + e); }
function clamp(v, lo, hi) { return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : 0; }

// Exact normal CDF (via high-accuracy erfc, max abs error < 1.2e-7 -> fine, or Cody ~1e-15) & Acklam inverse normal (< 1.15e-9).
function erfcApprox(x) {
	const z = Math.abs(x);
	const t = 1 / (1 + 0.5 * z);
	const r = t * Math.exp(
		-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
			t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
	);
	return x >= 0 ? r : 2 - r;
}
function normalCdf(x) { return 0.5 * erfcApprox(-x / Math.SQRT2); }
function normalPdf(x) { return Math.exp(-0.5 * x * x) / SQRT2PI; }
function normalInvCdf(p) {
	const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
	const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
	const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
	const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
	const plow = 0.02425, phigh = 1 - plow;
	if (p < plow) {
		const q = Math.sqrt(-2 * Math.log(p));
		return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
	}
	if (p <= phigh) {
		const q = p - 0.5, r = q * q;
		return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
	}
	const q = Math.sqrt(-2 * Math.log(1 - p));
	return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}
function condCascadePassProb(p1, p2, r) {
	const eps = 1e-9;
	const q1 = Math.min(1 - eps, Math.max(eps, p1));
	const q2 = Math.min(1 - eps, Math.max(eps, p2));
	const rr = Math.max(-0.999, Math.min(0.999, r));
	const t1 = normalInvCdf(1 - q1);
	const t2 = normalInvCdf(1 - q2);
	const lam = normalPdf(t1) / Math.max(normalCdf(t1), 1e-300);
	const mean1 = -lam;
	const var1 = Math.max(1e-12, 1 - t1 * lam - lam * lam);
	const mu2 = rr * mean1;
	const var2 = (1 - rr * rr) + rr * rr * var1;
	let res = 1 - normalCdf((t2 - mu2) / Math.sqrt(var2));
	if (rr >= 0) res = Math.min(q2, res);
	return res;
}

function choleskyFactor(n, upper) {
	const L = new Float64Array(n * n);
	for (let i = 0; i < n; i++) {
		for (let j = 0; j <= i; j++) {
			let s = upper[upperIdx(n, j, i)];
			for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
			L[i * n + j] = i === j ? Math.sqrt(Math.max(1e-12, s)) : s / L[j * n + j];
		}
	}
	return L;
}
function choleskySolve(n, upper, b) {
	const L = choleskyFactor(n, upper), y = new Float64Array(n), x = new Float64Array(n);
	for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
	for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
	return x;
}
function choleskyInvert(n, upper) {
	const L = choleskyFactor(n, upper), inv = new Float64Array(n * n);
	for (let col = 0; col < n; col++) {
		const y = new Float64Array(n), x = new Float64Array(n);
		for (let i = 0; i < n; i++) { let s = i === col ? 1 : 0; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
		for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
		for (let i = 0; i < n; i++) inv[i * n + col] = x[i];
	}
	const out = new Float64Array(upperLen(n));
	for (let r = 0; r < n; r++) for (let c = r; c < n; c++) out[upperIdx(n, r, c)] = 0.5 * (inv[r * n + c] + inv[c * n + r]);
	return out;
}
function makePriorCov(d, alphaVar, axisVars) {
	const d1 = d + 1, cov = new Float64Array(upperLen(d1));
	cov[0] = alphaVar;
	for (let k = 0; k < d; k++) cov[upperIdx(d1, k + 1, k + 1)] = Array.isArray(axisVars) ? axisVars[k] : axisVars;
	return cov;
}
function fitArmMapBatch(observations, priorMean, priorCov, minVar = MIN_VAR, maxVar = MAX_VAR) {
	const d1 = priorMean.length, pPrec = choleskyInvert(d1, priorCov), theta = Float64Array.from(priorMean);
	for (let iter = 0; iter < 15; iter++) {
		const grad = new Float64Array(d1), hess = Float64Array.from(pPrec);
		for (let r = 0; r < d1; r++) { let s = 0; for (let c = 0; c < d1; c++) s += pPrec[upperIdx(d1, r, c)] * (theta[c] - priorMean[c]); grad[r] = s; }
		for (let i = 0; i < observations.length; i++) {
			const o = observations[i], phi = o.phi, wt = o.weight ?? 1.0;
			let z = theta[0] - o.difficulty; for (let k = 0; k < phi.length; k++) z += theta[k + 1] * phi[k];
			const p = sigmoid(z), diff = wt * (p - o.y), w = wt * Math.max(1e-6, p * (1 - p));
			grad[0] += diff; for (let k = 0; k < phi.length; k++) grad[k + 1] += diff * phi[k];
			hess[0] += w; for (let k = 0; k < phi.length; k++) hess[k + 1] += w * phi[k];
			let idx = d1; for (let r = 0; r < phi.length; r++) { const wr = w * phi[r]; for (let c = r; c < phi.length; c++) hess[idx++] += wr * phi[c]; }
		}
		const step = choleskySolve(d1, hess, grad); let maxStep = 0;
		for (let k = 0; k < d1; k++) { const st = Math.max(-2.0, Math.min(2.0, step[k])); theta[k] -= st; maxStep = Math.max(maxStep, Math.abs(st)); }
		if (maxStep < 1e-7) break;
	}
	const hess = Float64Array.from(pPrec);
	for (let i = 0; i < observations.length; i++) {
		const o = observations[i], phi = o.phi, wt = o.weight ?? 1.0;
		let z = theta[0] - o.difficulty; for (let k = 0; k < phi.length; k++) z += theta[k + 1] * phi[k];
		const p = sigmoid(z), w = wt * Math.max(1e-6, p * (1 - p));
		hess[0] += w; for (let k = 0; k < phi.length; k++) hess[k + 1] += w * phi[k];
		let idx = d1; for (let r = 0; r < phi.length; r++) { const wr = w * phi[r]; for (let c = r; c < phi.length; c++) hess[idx++] += wr * phi[c]; }
	}
	const cov = choleskyInvert(d1, hess);
	for (let r = 0; r < d1; r++) { const di = upperIdx(d1, r, r); cov[di] = Math.min(maxVar, Math.max(minVar, cov[di])); }
	return { mean: Array.from(theta), cov: Array.from(cov) };
}
function scoreArmStats(phi, diff, mean, cov) {
	const d1 = mean.length;
	let z = mean[0] - diff; for (let i = 0; i < phi.length; i++) z += phi[i] * mean[i + 1];
	let q = cov[0]; for (let i = 0; i < phi.length; i++) q += 2 * phi[i] * cov[i + 1];
	let idx = d1; for (let r = 0; r < phi.length; r++) { const pr = phi[r]; q += pr * pr * cov[idx++]; for (let c = r + 1; c < phi.length; c++) q += 2 * pr * phi[c] * cov[idx++]; }
	const v = Math.max(0, q);
	return { pPred: sigmoid(z / Math.sqrt(1 + (Math.PI / 8) * v)), z, s: Math.sqrt(v) };
}
function scoreArmLocal(phi, diff, mean, cov) {
	return scoreArmStats(phi, diff, mean, cov).pPred;
}

// ── Canonical r3.5 32-feature extractor (bit-exact with src/export.zig, src/train.zig & reference_loader.py) ──
const KW_UNSAFE = ["unsafe", "ffi", 'extern "c"', "raw pointer", "transmute", "allocator", "mmap", "lifetime", "lifetimes", "borrow checker", "segfault", "use-after-free", "buffer", "overflow", "memory", "pointer", "pointers"].map((s) => Buffer.from(s, "ascii"));
const KW_CONC = ["mutex", "atomic", "atomics", "lock-free", "deadlock", "deadlocks", "race", "race condition", "data race", "async", "await", "concurrent", "concurrency", "semaphore", "thread", "threads", "signal", "timeout", "timeouts", "parallel"].map((s) => Buffer.from(s, "ascii"));
const KW_GPU = ["wgsl", "cuda", "spir-v", "shader", "shaders", "kernel", "kernels", "simd", "avx", "fft", "matrix", "tensor", "tensors", "algorithm", "algorithms", "complexity", "optimize", "optimization"].map((s) => Buffer.from(s, "ascii"));
const KW_SEC = ["auth", "oauth", "jwt", "authentication", "authorize", "authorization", "crypto", "cipher", "sandbox", "permission", "permissions", "privilege", "injection", "sandbox escape", "shell escape", "vulnerability", "vulnerabilities", "sanitize", "certificate", "credential", "credentials", "csrf", "xss"].map((s) => Buffer.from(s, "ascii"));
const KW_PARSE = ["parser", "parsers", "parse", "parsing", "ast", "lexer", "grammar", "generic", "generics", "template", "templates", "compiler", "macro", "macros", "schema", "typecheck", "typeerror"].map((s) => Buffer.from(s, "ascii"));
const KW_MECH = ["ci status", "tail log", "wait for ci", "poll status", "boilerplate", "normalize csv", ".env.example", "run formatter", "auto-format"].map((s) => Buffer.from(s, "ascii"));
const KW_RECON = ["find all callers", "call graph", "read-only", "summarize", "inspect", "explain", "where is", "audit"].map((s) => Buffer.from(s, "ascii"));
const KW_AMB = ["redesign", "architect", "architecture", "improve", "refactor the", "best approach", "strategy"].map((s) => Buffer.from(s, "ascii"));

function isWordChar(c) { return (c >= 97 && c <= 122) || (c >= 65 && c <= 90) || (c >= 48 && c <= 57) || c === 95; }
function containsAnyWordCi(lowerBuf, needles) {
	const hlen = lowerBuf.length;
	for (let k = 0; k < needles.length; k++) {
		const nd = needles[k], nlen = nd.length;
		if (nlen === 0 || nlen > hlen) continue;
		const leftW = isWordChar(nd[0]), rightW = isWordChar(nd[nlen - 1]);
		let pos = 0;
		while (pos <= hlen - nlen) {
			const idx = lowerBuf.indexOf(nd, pos);
			if (idx < 0) break;
			const okL = !leftW || idx === 0 || !isWordChar(lowerBuf[idx - 1]);
			const okR = !rightW || idx + nlen === hlen || !isWordChar(lowerBuf[idx + nlen]);
			if (okL && okR) return 1.0;
			pos = idx + 1;
		}
	}
	return 0.0;
}
function effectiveLengthBytes(buf, maxRun = 16) {
	let total = 0, run1 = 0, run2 = 0;
	for (let i = 0; i < buf.length; i++) {
		const c = buf[i];
		run1 = (i >= 1 && c === buf[i - 1]) ? run1 + 1 : 1;
		run2 = (i >= 2 && c === buf[i - 2]) ? run2 + 1 : 1;
		if (run1 <= maxRun && run2 <= maxRun) total++;
	}
	return total;
}
function extractStructured32(text, lang) {
	const f = new Float64Array(N_STRUCT);
	const raw = Buffer.from(text || "", "utf8");
	const capped = raw.length > MAX_BRIEF_BYTES ? raw.subarray(0, MAX_BRIEF_BYTES) : raw;
	const n = capped.length;
	const lowerBuf = Buffer.allocUnsafe(n);
	for (let i = 0; i < n; i++) { const c = capped[i]; lowerBuf[i] = (c >= 65 && c <= 90) ? c + 32 : c; }
	const lg = (lang || "").toLowerCase();
	let lines = 1, backticks = 0, pathTokens = 0, checklist = 0, lineStart = true;
	for (let i = 0; i < n; i++) {
		const ch = capped[i];
		if (ch === 10) { lines += 1; lineStart = true; continue; }
		if (lineStart && (ch === 45 || ch === 42) && i + 1 < n && capped[i + 1] === 32) { checklist += 1; lineStart = false; }
		else if (ch !== 32 && ch !== 9) lineStart = false;
		if (i + 2 < n && ch === 96 && capped[i + 1] === 96 && capped[i + 2] === 96) { backticks += 1; i += 2; }
		if (ch === 47 && i > 0 && i + 1 < n) {
			const prev = capped[i - 1], next = capped[i + 1];
			if (((prev >= 97 && prev <= 122) || (prev >= 65 && prev <= 90) || prev === 46 || prev === 95) &&
				((next >= 97 && next <= 122) || (next >= 65 && next <= 90) || next === 95)) pathTokens += 1;
		}
	}
	const codeBlocks = Math.floor(backticks / 2), pathsCapped = Math.min(pathTokens, 64);
	const eff = effectiveLengthBytes(capped);
	f[1] = 1.0; f[3] = 0.65;
	f[4] = Math.log1p(eff);
	f[5] = Math.log1p(lines);
	f[6] = Math.log1p(codeBlocks);
	f[7] = Math.log1p(pathsCapped);
	f[8] = Math.log1p(Math.min(checklist, 64));
	f[9] = containsAnyWordCi(lowerBuf, KW_UNSAFE);
	f[10] = containsAnyWordCi(lowerBuf, KW_CONC);
	f[11] = containsAnyWordCi(lowerBuf, KW_GPU);
	f[12] = containsAnyWordCi(lowerBuf, KW_SEC);
	f[13] = containsAnyWordCi(lowerBuf, KW_PARSE);
	f[14] = containsAnyWordCi(lowerBuf, KW_MECH);
	f[15] = containsAnyWordCi(lowerBuf, KW_RECON);
	const ambKw = containsAnyWordCi(lowerBuf, KW_AMB);
	f[16] = Math.min(1.0, 0.5 * ambKw + (pathsCapped === 0 ? 0.35 : 0.0) + (checklist === 0 && codeBlocks === 0 && eff < 180 ? 0.25 : 0.0));
	f[22] = 1.0;
	if (lg === "rust" || lg === "zig") f[23] = 1.0;
	else if (lg === "c" || lg === "cpp" || lg === "c++") f[24] = 1.0;
	else if (lg === "typescript" || lg === "javascript") f[25] = 1.0;
	else if (lg === "python") f[26] = 1.0;
	else if (lg === "go" || lg === "shell") f[27] = 1.0;
	else if (lg === "java" || lg === "kotlin" || lg === "scala" || lg === "gpu_shader") f[28] = 1.0;
	return { raw: f, lenEff: Math.log1p(eff) };
}

function buildWPhiStruct() {
	const w = new Float64Array(D * N_STRUCT);
	w[0*N_STRUCT+4]=0.25; w[0*N_STRUCT+6]=0.25; w[0*N_STRUCT+11]=0.45; w[0*N_STRUCT+13]=0.45;
	w[1*N_STRUCT+9]=0.90; w[1*N_STRUCT+12]=0.45;
	w[2*N_STRUCT+10]=0.95;
	w[3*N_STRUCT+7]=0.45;
	w[4*N_STRUCT+7]=0.35; w[4*N_STRUCT+15]=0.55;
	w[5*N_STRUCT+5]=0.20; w[5*N_STRUCT+8]=0.35;
	w[6*N_STRUCT+16]=0.95; w[7*N_STRUCT+11]=0.95;
	w[8*N_STRUCT+23]=1.0; w[9*N_STRUCT+24]=1.0; w[10*N_STRUCT+25]=1.0; w[11*N_STRUCT+26]=1.0; w[12*N_STRUCT+27]=1.0; w[13*N_STRUCT+28]=1.0;
	w[14*N_STRUCT+3]=-1.0;
	return w;
}
function adamStep(arr, grad, m, v, lr, lam, t, start, end) {
	const b1 = 0.9, b2 = 0.999, eps = 1e-8, c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t);
	for (let i = start; i < end; i++) {
		const g = grad[i] + lam * arr[i];
		m[i] = b1 * m[i] + (1 - b1) * g;
		v[i] = b2 * v[i] + (1 - b2) * g * g;
		arr[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
	}
}
function loadWasm() {
	const bytes = readFileSync(join(packDir, "router-core.wasm"));
	return new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
}
function hashBriefSparse(wasm, text) {
	const tb = Buffer.from(text || "", "utf8"), cl = Math.min(tb.length, MAX_BRIEF_BYTES);
	const base = wasm.router_scratch_ptr(), mem = wasm.memory.buffer;
	const tO = align16(base), bO = align16(tO + Math.max(16, cl));
	new Uint8Array(mem, tO, cl).set(tb.subarray(0, cl));
	wasm.router_hash_brief(tO, cl, bO, N_BUCKETS);
	const bkts = new Float32Array(mem, bO, N_BUCKETS), idx = [], val = [];
	for (let i = 0; i < N_BUCKETS; i++) if (bkts[i] !== 0) { idx.push(i); val.push(bkts[i]); }
	return { idx: Uint16Array.from(idx), val: Float32Array.from(val) };
}
function readJsonl(filePath) {
	if (!existsSync(filePath)) return [];
	return readFileSync(filePath, "utf8").trim().split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l));
}

// ── data loading (briefs hashed ONCE via r3.5 WASM; encoders re-trained per split) ──
function loadAll(wasm) {
	const suites = [
		{ name: "swebench", tf: "swebench-tasks.jsonl", of: "swebench-outcomes.jsonl" },
		{ name: "tb2", tf: "tb2-tasks.jsonl", of: "tb2-outcomes.jsonl" },
		{ name: "msb", tf: "msb-tasks.jsonl", of: "msb-outcomes.jsonl" },
		{ name: "swe-rebench", tf: "swe-rebench-tasks.jsonl", of: "swe-rebench-outcomes.jsonl" },
		{ name: "longtail", tf: "longtail-tasks.jsonl", of: "longtail-outcomes.jsonl" },
		{ name: "lhtb", tf: "lhtb-tasks.jsonl", of: "lhtb-outcomes.jsonl" },
	];
	const tasks = [], taskIdToIdx = new Map(), splitToFam = new Map();
	for (const s of suites) {
		for (const row of readJsonl(join(cacheDir, s.tf))) {
			if (taskIdToIdx.has(row.instance_id)) continue;
			const sp = row.split || s.name;
			if (!splitToFam.has(sp)) splitToFam.set(sp, splitToFam.size);
			taskIdToIdx.set(row.instance_id, tasks.length);
			const ps = row.problem_statement || "";
			const ext = extractStructured32(ps, row.language || "");
			tasks.push({
				id: row.instance_id, suite: s.name, split: sp, famIdx: splitToFam.get(sp),
				repo: row.repo || row.instance_id, lang: (row.language || "").toLowerCase(), month: row.task_month || null,
				fold: fnv1a32(row.repo || row.instance_id) % N_FOLDS,
				raw: ext.raw, lenEff: ext.lenEff,
				sparse: hashBriefSparse(wasm, ps),
			});
		}
	}
	const arms = [], armMap = new Map(), scafMap = new Map(), obs = [];
	for (const s of suites) {
		for (const row of readJsonl(join(cacheDir, s.of))) {
			const ti = taskIdToIdx.get(row.instance_id);
			if (ti === undefined) continue;
			const lab = row.model_id === "opus-4.6" ? "anthropic" : row.lab;
			const scaf = row.scaffold || "default";
			const armKey = `${lab}/${row.model_id}@${scaf}`;
			let ai = armMap.get(armKey);
			if (ai === undefined) { ai = arms.length; arms.push({ key: armKey, lab, model: row.model_id, scaffold: scaf }); armMap.set(armKey, ai); }
			if (!scafMap.has(scaf)) scafMap.set(scaf, scafMap.size);
			const outcome = row.outcome || (row.resolved ? "clean_pass" : "failed_attempt");
			obs.push({ ti, ai, si: scafMap.get(scaf), y: row.resolved ? 1 : 0, outcome, cost: row.cost_usd || 0, tin: row.input_tokens || 0, tcache: row.cached_input_tokens || 0, tout: row.output_tokens || 0 });
		}
	}
	const taskArmCnt = new Map();
	for (const o of obs) { const k = o.ti * 10000 + o.ai; taskArmCnt.set(k, (taskArmCnt.get(k) || 0) + 1); }
	for (const o of obs) o.invRuns = 1.0 / taskArmCnt.get(o.ti * 10000 + o.ai);
	return { tasks, arms, obs, scafCount: scafMap.size, nFam: splitToFam.size };
}

// Encoder (r3.5 difficulty b(x) + phi(x) + leak-free 3-class silent-flaw head; matches src/export.zig & src/train.zig)
function trainEncoder(ctx, excluded) {
	const { tasks, arms, obs } = ctx;
	const trMask = tasks.map((_, i) => !excluded[i]);
	const trObs = obs.filter((o) => trMask[o.ti]);
	const structMean = new Float64Array(N_STRUCT), structStd = new Float64Array(N_STRUCT).fill(1.0);
	let nTr = 0;
	for (let ti = 0; ti < tasks.length; ti++) { if (!trMask[ti]) continue; nTr++; for (let j = 4; j < 9; j++) structMean[j] += tasks[ti].raw[j]; }
	for (let j = 4; j < 9; j++) {
		structMean[j] /= Math.max(1, nTr);
		let v = 0; for (let ti = 0; ti < tasks.length; ti++) { if (!trMask[ti]) continue; const d = tasks[ti].raw[j] - structMean[j]; v += d * d; }
		structStd[j] = Math.max(1.5, Math.sqrt(v / Math.max(1, nTr)));
	}
	const xStd = tasks.map((t) => { const out = new Float64Array(N_STRUCT); for (let j = 0; j < N_STRUCT; j++) out[j] = clamp((t.raw[j] - structMean[j]) / structStd[j], -5, 5); return out; });
	const trTaskW = new Float64Array(tasks.length);
	for (const o of trObs) trTaskW[o.ti] += o.invRuns;

	let bBias = 0, mBias = 0, vBias = 0;
	const nScaf = ctx.scafCount, nFam = ctx.nFam;
	const wBS = new Float64Array(N_STRUCT), wBT = new Float64Array(N_BUCKETS);
	const alphas = new Float64Array(arms.length), scafOff = new Float64Array(nScaf), famOff = new Float64Array(nFam);
	const bTask = new Float64Array(tasks.length), gBTask = new Float64Array(tasks.length);
	const mBS = new Float64Array(N_STRUCT), vBS = new Float64Array(N_STRUCT), mBT = new Float64Array(N_BUCKETS), vBT = new Float64Array(N_BUCKETS);
	const mA = new Float64Array(arms.length), vA = new Float64Array(arms.length), mS = new Float64Array(nScaf), vS = new Float64Array(nScaf), mF = new Float64Array(nFam), vF = new Float64Array(nFam);

	for (let ep = 1; ep <= 160; ep++) {
		const lr = 0.04 / (1 + 0.005 * ep);
		let gBias = 0;
		const gBS = new Float64Array(N_STRUCT), gBT = new Float64Array(N_BUCKETS), gA = new Float64Array(arms.length), gS = new Float64Array(nScaf), gF = new Float64Array(nFam);
		gBTask.fill(0);
		for (let ti = 0; ti < tasks.length; ti++) {
			if (!trMask[ti]) continue;
			let b = bBias; const xs = xStd[ti];
			for (let j = 4; j < 17; j++) b += wBS[j] * xs[j];
			const sp = tasks[ti].sparse; for (let s = 0; s < sp.idx.length; s++) b += wBT[sp.idx[s]] * sp.val[s];
			bTask[ti] = b;
		}
		for (let i = 0; i < trObs.length; i++) {
			const o = trObs[i], fi = tasks[o.ti].famIdx;
			const p = sigmoid(alphas[o.ai] + scafOff[o.si] + famOff[fi] - bTask[o.ti]);
			const rArm = o.invRuns * (p - o.y), rTask = (o.invRuns / Math.max(1e-6, trTaskW[o.ti])) * (p - o.y);
			gA[o.ai] += rArm; gS[o.si] += rArm; gF[fi] += rTask; gBTask[o.ti] -= rTask;
		}
		for (let ti = 0; ti < tasks.length; ti++) {
			const gb = gBTask[ti]; if (gb === 0) continue;
			gBias += gb; const xs = xStd[ti];
			for (let j = 4; j < 17; j++) gBS[j] += gb * xs[j];
			const sp = tasks[ti].sparse; for (let s = 0; s < sp.idx.length; s++) gBT[sp.idx[s]] += gb * sp.val[s];
		}
		const b1 = 0.9, b2 = 0.999, eps = 1e-8, c1 = 1 - Math.pow(b1, ep), c2 = 1 - Math.pow(b2, ep);
		mBias = b1 * mBias + (1 - b1) * gBias; vBias = b2 * vBias + (1 - b2) * gBias * gBias; bBias -= lr * (mBias / c1) / (Math.sqrt(vBias / c2) + eps);
		adamStep(wBS, gBS, mBS, vBS, lr, 8.0, ep, 4, 17); adamStep(wBT, gBT, mBT, vBT, lr, 2.5, ep, 0, N_BUCKETS);
		adamStep(alphas, gA, mA, vA, lr * 1.5, 0.5, ep, 0, arms.length); adamStep(scafOff, gS, mS, vS, lr * 1.2, 1.0, ep, 0, nScaf); adamStep(famOff, gF, mF, vF, lr * 1.2, 0.25, ep, 0, nFam);
		let aS = 0; for (let a = 0; a < arms.length; a++) aS += alphas[a]; const ma = aS / arms.length; for (let a = 0; a < arms.length; a++) alphas[a] -= ma; bBias -= ma;
		let sS = 0; for (let s = 0; s < nScaf; s++) sS += scafOff[s]; const ms = sS / nScaf; for (let s = 0; s < nScaf; s++) scafOff[s] -= ms;
		let fS = 0; for (let fi = 0; fi < nFam; fi++) fS += famOff[fi]; const mf = fS / nFam; for (let fi = 0; fi < nFam; fi++) famOff[fi] -= mf;
	}
	const wPhiStruct = buildWPhiStruct(), wPhiText = new Float64Array(D * N_BUCKETS), activeText = 8;
	const theta = Array.from({ length: arms.length }, (_, a) => { const v = new Float64Array(activeText); for (let k = 0; k < activeText; k++) v[k] = (((fnv1a32(`${a}:${k}`) & 0xffff) / 65535) - 0.5) * 0.25; return v; });
	const mPT = new Float64Array(activeText * N_BUCKETS), vPT = new Float64Array(activeText * N_BUCKETS);
	const mTh = Array.from({ length: arms.length }, () => new Float64Array(activeText)), vTh = Array.from({ length: arms.length }, () => new Float64Array(activeText));
	const phiC = Array.from({ length: tasks.length }, () => new Float64Array(activeText));
	for (let ep = 1; ep <= 80; ep++) {
		const lr = 0.025 / (1 + 0.01 * ep);
		const gPT = new Float64Array(activeText * N_BUCKETS), gTh = Array.from({ length: arms.length }, () => new Float64Array(activeText)), gPhiTask = Array.from({ length: tasks.length }, () => new Float64Array(activeText));
		for (let ti = 0; ti < tasks.length; ti++) {
			if (!trMask[ti]) continue;
			const xs = xStd[ti], sp = tasks[ti].sparse;
			for (let k = 0; k < activeText; k++) { let acc = 0; for (let j = 0; j < N_STRUCT; j++) acc += wPhiStruct[k * N_STRUCT + j] * xs[j]; const to = k * N_BUCKETS; for (let s = 0; s < sp.idx.length; s++) acc += wPhiText[to + sp.idx[s]] * sp.val[s]; phiC[ti][k] = clamp(acc, -4, 4); }
		}
		for (let i = 0; i < trObs.length; i++) {
			const o = trObs[i]; let z = alphas[o.ai] + scafOff[o.si] + famOff[tasks[o.ti].famIdx] - bTask[o.ti];
			for (let k = 0; k < activeText; k++) z += phiC[o.ti][k] * theta[o.ai][k];
			const rArm = o.invRuns * (sigmoid(z) - o.y);
			for (let k = 0; k < activeText; k++) { gTh[o.ai][k] += rArm * phiC[o.ti][k]; gPhiTask[o.ti][k] += rArm * theta[o.ai][k]; }
		}
		for (let ti = 0; ti < tasks.length; ti++) {
			if (!trMask[ti]) continue; const sp = tasks[ti].sparse;
			for (let k = 0; k < activeText; k++) { const gk = gPhiTask[ti][k]; if (gk === 0) continue; const to = k * N_BUCKETS; for (let s = 0; s < sp.idx.length; s++) gPT[to + sp.idx[s]] += gk * sp.val[s]; }
		}
		adamStep(wPhiText, gPT, mPT, vPT, lr, 30.0, ep, 0, activeText * N_BUCKETS);
		for (let a = 0; a < arms.length; a++) adamStep(theta[a], gTh[a], mTh[a], vTh[a], lr * 1.5, 10.0, ep, 0, activeText);
	}
	let maxB = 0; for (let i = 0; i < N_BUCKETS; i++) maxB = Math.max(maxB, Math.abs(wBT[i]));
	const bScale = maxB > 1e-9 ? maxB / 127 : 0, wBTI8 = new Int8Array(N_BUCKETS);
	if (bScale) for (let i = 0; i < N_BUCKETS; i++) wBTI8[i] = Math.round(clamp(wBT[i] / bScale, -127, 127));
	const phiScales = new Float64Array(D), wPTI8 = new Int8Array(D * N_BUCKETS);
	for (let k = 0; k < D; k++) {
		const off = k * N_BUCKETS; let mv = 0; for (let i = 0; i < N_BUCKETS; i++) mv = Math.max(mv, Math.abs(wPhiText[off + i]));
		if (mv > 1e-9) { phiScales[k] = mv / 127; for (let i = 0; i < N_BUCKETS; i++) wPTI8[off + i] = Math.round(clamp(wPhiText[off + i] / phiScales[k], -127, 127)); }
	}
	const encoded = tasks.map((t, ti) => {
		const xs = xStd[ti], sp = t.sparse, phi = new Float64Array(D);
		for (let k = 0; k < D; k++) {
			let acc = 0; for (let j = 0; j < N_STRUCT; j++) acc += wPhiStruct[k * N_STRUCT + j] * xs[j];
			if (phiScales[k]) { const off = k * N_BUCKETS; let ta = 0; for (let s = 0; s < sp.idx.length; s++) ta += sp.val[s] * wPTI8[off + sp.idx[s]]; acc += phiScales[k] * ta; }
			phi[k] = clamp(acc, -4, 4);
		}
		let b = bBias; for (let j = 0; j < N_STRUCT; j++) b += wBS[j] * xs[j];
		if (bScale) { let ta = 0; for (let s = 0; s < sp.idx.length; s++) ta += sp.val[s] * wBTI8[sp.idx[s]]; b += bScale * ta; }
		const sfPhi = SILENT_AXIS_INDICES.map((idx) => phi[idx]);
		return { phi: Array.from(phi), sfPhi, diff: clamp(b, -6, 6), sfDiff: 0 };
	});
	// Fit leak-free silent-flaw head strictly on non-excluded 3-class failure rows (matches src/export.zig)
	let sfBias = 0, mSfB = 0, vSfB = 0;
	const sfW = new Float64Array(D_SILENT), mSfW = new Float64Array(D_SILENT), vSfW = new Float64Array(D_SILENT);
	const sfA = new Float64Array(arms.length), mSfA = new Float64Array(arms.length), vSfA = new Float64Array(arms.length);
	const sfSc = new Float64Array(nScaf), mSfSc = new Float64Array(nScaf), vSfSc = new Float64Array(nScaf);
	const sfFm = new Float64Array(nFam), mSfFm = new Float64Array(nFam), vSfFm = new Float64Array(nFam);
	const sfObs = trObs.filter((o) => o.outcome === "silent_flaw" || o.outcome === "honest_fail");
	if (sfObs.length > 0) {
		for (let ep = 1; ep <= 80; ep++) {
			const lr = 0.05 / (1 + 0.01 * ep);
			let gB = 0;
			const gW = new Float64Array(D_SILENT), gA2 = new Float64Array(arms.length), gS2 = new Float64Array(nScaf), gF2 = new Float64Array(nFam);
			for (let i = 0; i < sfObs.length; i++) {
				const o = sfObs[i], fi = tasks[o.ti].famIdx, sp = encoded[o.ti].sfPhi;
				let z = sfA[o.ai] + sfSc[o.si] + sfFm[fi] + sfBias;
				for (let k = 0; k < D_SILENT; k++) z += sfW[k] * sp[k];
				const r = o.invRuns * (sigmoid(z) - (o.outcome === "silent_flaw" ? 1 : 0));
				gB += r; gA2[o.ai] += r; gS2[o.si] += r; gF2[fi] += r;
				for (let k = 0; k < D_SILENT; k++) gW[k] += r * sp[k];
			}
			const b1 = 0.9, b2 = 0.999, eps = 1e-8, c1 = 1 - Math.pow(b1, ep), c2 = 1 - Math.pow(b2, ep);
			mSfB = b1 * mSfB + (1 - b1) * gB; vSfB = b2 * vSfB + (1 - b2) * gB * gB; sfBias -= lr * (mSfB / c1) / (Math.sqrt(vSfB / c2) + eps);
			adamStep(sfW, gW, mSfW, vSfW, lr, 2.0, ep, 0, D_SILENT);
			adamStep(sfA, gA2, mSfA, vSfA, lr * 1.5, 1.0, ep, 0, arms.length);
			adamStep(sfSc, gS2, mSfSc, vSfSc, lr * 1.2, 1.0, ep, 0, nScaf);
			adamStep(sfFm, gF2, mSfFm, vSfFm, lr * 1.2, 0.5, ep, 0, nFam);
			let ma = 0; for (let a = 0; a < arms.length; a++) ma += sfA[a]; ma /= arms.length; for (let a = 0; a < arms.length; a++) sfA[a] -= ma; sfBias += ma;
		}
	}
	for (let ti = 0; ti < encoded.length; ti++) {
		let d = -sfBias;
		for (let k = 0; k < D_SILENT; k++) d -= sfW[k] * encoded[ti].sfPhi[k];
		encoded[ti].sfDiff = d;
	}
	return encoded;
}

const encCache = new Map();
function getEncoder(ctx, key) {
	if (encCache.has(key)) return encCache.get(key);
	const { tasks } = ctx;
	let excl;
	// Strictly exclude future suites (longtail Nov 2026, lhtb Aug 2026) and future months on temporal splits!
	if (key === "tempA") {
		excl = tasks.map((t) => (t.month !== null && t.month >= "2026-05") || t.suite === "longtail" || t.suite === "lhtb" || (t.suite === "swe-rebench" && t.month === null));
	} else if (key === "tempB") {
		excl = tasks.map((t) => (t.month !== null && t.month >= "2026-06") || t.suite === "longtail" || t.suite === "lhtb" || (t.suite === "swe-rebench" && t.month === null));
	} else if (key.startsWith("cv")) {
		const vf = Number(key.slice(2));
		excl = tasks.map((t) => t.fold === vf);
	} else if (key.startsWith("dev")) {
		const vf = Number(key.slice(3));
		excl = tasks.map((t) => t.fold === vf || t.fold === 4);
	} else throw new Error(`bad encoder key ${key}`);
	const t0 = Date.now();
	const enc = trainEncoder(ctx, excl);
	process.stderr.write(`  [encoder ${key}: trained on ${excl.filter((e) => !e).length}/${tasks.length} tasks in ${((Date.now() - t0) / 1000).toFixed(1)}s]\n`);
	encCache.set(key, enc);
	return enc;
}

// ── pool construction (ZERO test leakage: missing costs stay NaN until partition train-only imputation; lamUsd from dev/train only) ──
function buildPool(ctx, spec) {
	const { tasks, arms, obs } = ctx;
	const ids = [];
	for (let i = 0; i < tasks.length; i++) if (spec.taskFilter(tasks[i])) ids.push(i);
	const idSet = new Set(ids);
	const pobs = obs.filter((o) => idSet.has(o.ti) && spec.obsFilter(o, arms[o.ai]));
	const cov = new Map();
	for (const o of pobs) { if (!cov.has(o.ai)) cov.set(o.ai, new Set()); cov.get(o.ai).add(o.ti); }
	const poolArms = [...cov.entries()].filter(([, s]) => s.size >= ids.length * spec.minCov).map(([a]) => a).sort((a, b) => a - b);
	const aIdx = new Map(poolArms.map((a, i) => [a, i]));
	const nA0 = poolArms.length;
	const cell = new Map();
	for (const o of pobs) {
		if (!aIdx.has(o.ai)) continue;
		const k = o.ti * 1000 + aIdx.get(o.ai);
		if (!cell.has(k)) cell.set(k, []);
		cell.get(k).push(o);
	}
	const complete = ids.filter((ti) => poolArms.every((_, a) => cell.has(ti * 1000 + a)));
	const nT = complete.length, nA = nA0;
	const P = new Float64Array(nT * nA), CU = new Float64Array(nT * nA).fill(NaN);
	const SF_Y = new Float64Array(nT * nA).fill(NaN);
	let missingCount = 0;
	for (let l = 0; l < nT; l++) for (let a = 0; a < nA; a++) {
		const runs = cell.get(complete[l] * 1000 + a);
		P[l * nA + a] = runs.reduce((s, r) => s + r.y, 0) / runs.length;
		let cs = 0, cn = 0, sfSum = 0, sfCnt = 0;
		for (const r of runs) {
			const c = spec.costKind === "tokens" ? (r.tin > 0 ? tokenCostUsd(arms[poolArms[a]].model, r.tin, r.tcache, r.tout) : -1) : r.cost;
			if (c >= 0) { cs += c; cn++; }
			if (r.outcome === "silent_flaw" || r.outcome === "honest_fail") { sfSum += r.outcome === "silent_flaw" ? 1 : 0; sfCnt++; }
		}
		if (cn > 0) CU[l * nA + a] = cs / cn;
		else missingCount++;
		if (sfCnt > 0) SF_Y[l * nA + a] = sfSum / sfCnt;
	}
	const armInfo = poolArms.map((ai) => ({
		ai, lab: arms[ai].lab, model: arms[ai].model, key: arms[ai].key,
		frontier: spec.frontierModel ? arms[ai].model === spec.frontierModel : false,
		configCost: configEstCostUsd(arms[ai].lab, arms[ai].model),
	}));
	const configCost = Float64Array.from(armInfo.map((a) => a.configCost));
	const Rprior = new Float64Array(nA * nA);
	for (let a = 0; a < nA; a++) for (let b = 0; b < nA; b++) Rprior[a * nA + b] = armInfo[a].lab === armInfo[b].lab ? R_SAME : R_CROSS;

	// Compute benchmark-scale lambda STRICTLY from dev/train tasks (zero holdout tasks touched!)
	let trCostSum = 0, trCostN = 0;
	for (let l = 0; l < nT; l++) {
		if (!spec.lamTrainMask(tasks[complete[l]])) continue;
		for (let a = 0; a < nA; a++) {
			const v = CU[l * nA + a];
			if (Number.isFinite(v)) { trCostSum += v; trCostN++; }
		}
	}
	const trainMeanArmCost = trCostSum / Math.max(1, trCostN);
	const lamUsd = Number((0.10 / trainMeanArmCost).toPrecision(2));
	const modes = [{ key: "usd", kind: "usd", label: spec.costKind === "tokens" ? "token-derived USD" : "real USD bills", lam: lamUsd, C: CU }];
	if (spec.frontierModel) {
		const CS = new Float64Array(nT * nA);
		for (let l = 0; l < nT; l++) for (let a = 0; a < nA; a++) CS[l * nA + a] = armInfo[a].frontier ? 1 : 0;
		modes.push({ key: "share", kind: "share", label: `${spec.frontierModel} call share (zero price assumptions)`, lam: 0.15, C: CS });
	}
	const pool = { key: spec.key, name: spec.name, L: complete, nT, nA, arms: armInfo, configCost, P, SF_Y, modes, Rprior, spec, trainMeanArmCost, missingCount };
	pool.splits = spec.makeSplits(pool, tasks);
	return pool;
}

function makeCvSplit(pool, tasks, key, label, kind, folds, encPrefix, testFilter) {
	const parts = [];
	for (const vf of folds) {
		const train = [], test = [];
		for (let l = 0; l < pool.nT; l++) {
			const t = tasks[pool.L[l]];
			if (t.fold === vf) test.push(l);
			else if (testFilter(t)) train.push(l);
		}
		if (test.length) parts.push({ train, test, encKey: `${encPrefix}${vf}` });
	}
	return { key, label, kind, partitions: parts };
}
function sweFolds(pool, tasks) {
	const dev = makeCvSplit(pool, tasks, "dev4", "DEV: 4-fold unseen-repo CV on folds 0-3 (fold 4 untouched)", "dev", [0, 1, 2, 3], "dev", (t) => t.fold !== 4);
	const lock = { key: "lockbox", label: "HELD-OUT REPO SPLIT: train folds 0-3 only -> test fold 4 (repo-disjoint; previously inspected in r3.2)", kind: "holdout", partitions: [{ train: [], test: [], encKey: "cv4" }] };
	for (let l = 0; l < pool.nT; l++) (tasks[pool.L[l]].fold === 4 ? lock.partitions[0].test : lock.partitions[0].train).push(l);
	const cv5 = makeCvSplit(pool, tasks, "cv5", "5-fold unseen-repo CV (all folds; NOT a holdout, includes lockbox repos as test)", "cv", [0, 1, 2, 3, 4], "cv", () => true);
	return [dev, lock, cv5];
}
function temporalSplit(pool, tasks, cutoffTrainMax, encKey, label) {
	const train = [], test = [];
	for (let l = 0; l < pool.nT; l++) (tasks[pool.L[l]].month <= cutoffTrainMax ? train : test).push(l);
	return { key: "temporal", label, kind: "holdout", partitions: [{ train, test, encKey }] };
}

// ── per-partition scoring (all fits strictly train-only) ──
const CFGS = ["r33", "old12"];
const pcArmOnly = makePriorCov(0, PRIOR_ALPHA_VAR, 0);

function fitCostRidge(xs, ys) {
	const n = ys.length, d = xs[0].length;
	const mu = new Array(d).fill(0), sd = new Array(d).fill(1);
	for (let k = 0; k < d; k++) { for (const x of xs) mu[k] += x[k]; mu[k] /= n; let v = 0; for (const x of xs) v += (x[k] - mu[k]) ** 2; sd[k] = Math.max(1e-6, Math.sqrt(v / n)); }
	const ybar = ys.reduce((s, v) => s + v, 0) / n;
	const A = [[3, 0], [0, 3]], bv = [0, 0];
	for (let i = 0; i < n; i++) {
		const z = xs[i].map((v, k) => (v - mu[k]) / sd[k]);
		for (let r = 0; r < d; r++) { bv[r] += z[r] * (ys[i] - ybar); for (let c = 0; c < d; c++) A[r][c] += z[r] * z[c]; }
	}
	const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
	const w = [(A[1][1] * bv[0] - A[0][1] * bv[1]) / det, (-A[1][0] * bv[0] + A[0][0] * bv[1]) / det];
	let rss = 0;
	for (let i = 0; i < n; i++) { const z = xs[i].map((v, k) => (v - mu[k]) / sd[k]); const e = ys[i] - ybar - w[0] * z[0] - w[1] * z[1]; rss += e * e; }
	const s2 = rss / Math.max(1, n - 3);
	return { mu, sd, w, ybar, s2 };
}
function predictCostRidge(m, x, lo, hi) {
	const z0 = (x[0] - m.mu[0]) / m.sd[0], z1 = (x[1] - m.mu[1]) / m.sd[1];
	return clamp(Math.exp(m.ybar + m.w[0] * z0 + m.w[1] * z1 + 0.5 * m.s2), lo, hi);
}
function learnR(pool, train) {
	const nA = pool.nA, R = new Float64Array(nA * nA);
	for (let a = 0; a < nA; a++) for (let b = 0; b < nA; b++) {
		const prior = pool.Rprior[a * nA + b];
		if (a === b) { R[a * nA + b] = prior; continue; }
		let sf = 0, sfb = 0, pa = 0, pb = 0;
		for (const l of train) { const x = pool.P[l * nA + a], y = pool.P[l * nA + b]; sf += 1 - x; sfb += (1 - x) * y; pa += x; pb += y; }
		pa /= train.length; pb /= train.length;
		let rhat = prior;
		if (sf > 1e-9) {
			const pc = sfb / sf;
			const f = (r) => condCascadePassProb(pa, pb, r);
			if (pc >= f(0)) rhat = 0; else if (pc <= f(0.98)) rhat = 0.98;
			else { let lo = 0, hi = 0.98; for (let it = 0; it < 40; it++) { const m = 0.5 * (lo + hi); if (f(m) > pc) lo = m; else hi = m; } rhat = 0.5 * (lo + hi); }
		}
		R[a * nA + b] = (R_PSEUDO * prior + sf * rhat) / (R_PSEUDO + sf);
	}
	return R;
}

function scorePartition(pool, part, tasks) {
	const enc = getEncoder(pool.ctx, part.encKey);
	const nA = pool.nA, nTest = part.test.length;
	const pPred = {};
	const cleanZ = new Float64Array(nTest * nA), cleanS = new Float64Array(nTest * nA);
	const sfZ = new Float64Array(nTest * nA), sfS = new Float64Array(nTest * nA);
	for (const cfg of CFGS) {
		const axis = cfg === "r33" ? PRIOR_AXIS_VARS_R33 : PRIOR_AXIS_VARS_OLD12;
		const pm = new Float64Array(D + 1), pc = makePriorCov(D, PRIOR_ALPHA_VAR, axis);
		const out = new Float64Array(nTest * nA);
		for (let a = 0; a < nA; a++) {
			const o = part.train.map((l) => ({ phi: enc[pool.L[l]].phi, difficulty: enc[pool.L[l]].diff, y: pool.P[l * nA + a], weight: 1 }));
			const post = fitArmMapBatch(o, pm, pc);
			for (let t = 0; t < nTest; t++) {
				const ti = pool.L[part.test[t]];
				const st = scoreArmStats(enc[ti].phi, enc[ti].diff, post.mean, post.cov);
				out[t * nA + a] = st.pPred;
				if (cfg === "r33") { cleanZ[t * nA + a] = st.z; cleanS[t * nA + a] = st.s; }
			}
		}
		pPred[cfg] = out;
	}
	{ // train-only silent-flaw posteriors for Pi shipped policy evaluation
		const pmSf = new Float64Array(D_SILENT + 1), pcSf = makePriorCov(D_SILENT, SILENT_ALPHA_VAR, SILENT_AXIS_VAR);
		for (let a = 0; a < nA; a++) {
			const o = [];
			for (const l of part.train) {
				const sy = pool.SF_Y[l * nA + a];
				if (Number.isFinite(sy)) o.push({ phi: enc[pool.L[l]].sfPhi, difficulty: enc[pool.L[l]].sfDiff, y: sy, weight: 1 });
			}
			const post = o.length > 0 ? fitArmMapBatch(o, pmSf, pcSf) : { mean: Array.from(pmSf), cov: Array.from(pcSf) };
			for (let t = 0; t < nTest; t++) {
				const ti = pool.L[part.test[t]];
				const st = scoreArmStats(enc[ti].sfPhi, enc[ti].sfDiff, post.mean, post.cov);
				sfZ[t * nA + a] = st.z;
				sfS[t * nA + a] = st.s;
			}
		}
	}
	{ // arm-only: zero task features, zero difficulty
		const out = new Float64Array(nTest * nA);
		for (let a = 0; a < nA; a++) {
			const o = part.train.map((l) => ({ phi: [], difficulty: 0, y: pool.P[l * nA + a], weight: 1 }));
			const post = fitArmMapBatch(o, new Float64Array(1), pcArmOnly);
			const p = scoreArmLocal([], 0, post.mean, post.cov);
			for (let t = 0; t < nTest; t++) out[t * nA + a] = p;
		}
		pPred.arm = out;
	}
	const learnedR = learnR(pool, part.train);
	const costMean = {}, costTask = {};
	for (const mode of pool.modes) {
		// Train-only arm mean cost (ignoring NaN missing cells — zero test leakage!)
		const cm = new Float64Array(nA);
		for (let a = 0; a < nA; a++) {
			let s = 0, c = 0;
			for (const l of part.train) { const v = mode.C[l * nA + a]; if (Number.isFinite(v)) { s += v; c++; } }
			cm[a] = c > 0 ? s / c : pool.configCost[a];
		}
		costMean[mode.key] = cm;
		if (mode.kind !== "usd") continue;
		const eff = new Float64Array(nTest * nA);
		for (let a = 0; a < nA; a++) {
			let lo = Infinity, hi = 0;
			const ys = part.train.map((l) => {
				const rawV = mode.C[l * nA + a];
				const c = Math.max(1e-6, Number.isFinite(rawV) ? rawV : cm[a]);
				lo = Math.min(lo, c); hi = Math.max(hi, c); return Math.log(c);
			});
			lo /= 3; hi *= 3;
			const mEff = fitCostRidge(part.train.map((l) => [enc[pool.L[l]].diff, tasks[pool.L[l]].lenEff]), ys);
			for (let t = 0; t < nTest; t++) {
				const ti = pool.L[part.test[t]];
				eff[t * nA + a] = predictCostRidge(mEff, [enc[ti].diff, tasks[ti].lenEff], lo, hi);
			}
		}
		costTask[mode.key] = eff;
	}
	part.scores = { pPred, cleanZ, cleanS, sfZ, sfS, learnedR, costMean, costTask };
}

// ── routing / baselines ──
function route(nA, pp, po, ecFn, labR, lam, cascade, failCostMult = FAIL_COST_MULT) {
	let bestA = 0, bestU = -1e18;
	for (let a = 0; a < nA; a++) { const u = pp[po + a] - lam * ecFn(a); if (u > bestU) { bestU = u; bestA = a; } }
	let bA = bestA, bB = -1, bCU = bestU;
	if (cascade) {
		for (let a = 0; a < nA; a++) {
			const ea = ecFn(a), pa = pp[po + a];
			for (let b = 0; b < nA; b++) {
				if (a === b) continue;
				const eb = ecFn(b), pb = pp[po + b];
				if (ea >= eb * 0.85 || pb < pa) continue;
				const pBoth = pa + (1 - pa) * condCascadePassProb(pa, pb, labR[a * nA + b]);
				const u = pBoth - lam * (ea + (1 - pa) * failCostMult * eb);
				if (u > bCU) { bCU = u; bA = a; bB = b; }
			}
		}
	}
	return [bA, bB];
}
function cellCost(C, cm, l, nA, a) {
	const v = C[l * nA + a];
	return Number.isFinite(v) ? v : cm[a];
}
function realize(P, C, cm, l, nA, a, b, recall) {
	const pa = P[l * nA + a];
	const ca = cellCost(C, cm, l, nA, a);
	if (b < 0) return [pa, ca];
	const cb = cellCost(C, cm, l, nA, b);
	return [pa + (1 - pa) * recall * P[l * nA + b], ca + (1 - pa) * recall * cb];
}
function evalPiShipped(split, pool, mode, lam, recall, tasks, cascade = true) {
	const nA = pool.nA, pass = [], cost = [];
	let abstained = 0, cascaded = 0;
	for (const part of split.partitions) {
		const sc = part.scores, pp = sc.pPred.r33, cm = sc.costMean[mode.key];
		const R = pool.Rprior;
		for (let t = 0; t < part.test.length; t++) {
			const l = part.test[t], ti = pool.L[l], po = t * nA;
			const risk = classifyPiRisk(tasks[ti].raw);
			const elig = new Uint8Array(nA), pLcb = new Float64Array(nA);
			let bestA = -1, bestU = -1e18, safeA = 0, safeLcb = -1;
			for (let a = 0; a < nA; a++) {
				const lcb = sigmoid(sc.cleanZ[po + a] - risk.betaLcb * sc.cleanS[po + a]);
				const sfUcb = (1 - lcb) * sigmoid(sc.sfZ[po + a] + risk.betaLcb * sc.sfS[po + a]);
				pLcb[a] = lcb;
				if (lcb > safeLcb) { safeLcb = lcb; safeA = a; }
				if (sfUcb <= risk.silentCap && lcb >= risk.cleanFloor) {
					elig[a] = 1;
					const u = pp[po + a] - lam * pool.configCost[a];
					if (u > bestU) { bestU = u; bestA = a; }
				}
			}
			let pickA = safeA, pickB = -1;
			if (bestA < 0) {
				abstained++;
			} else {
				pickA = bestA;
				if (cascade) {
					let bCU = bestU;
					for (let a = 0; a < nA; a++) {
						const ea = pool.configCost[a], pa = pp[po + a];
						for (let b = 0; b < nA; b++) {
							if (a === b || !elig[b]) continue;
							const eb = pool.configCost[b], pb = pp[po + b];
							if (ea >= eb * 0.85 || pb < pa) continue;
							const pBoth = pa + (1 - pa) * condCascadePassProb(pa, pb, R[a * nA + b]);
							const u = pBoth - lam * (ea + (1 - pa) * FAIL_COST_MULT * eb);
							if (u > bCU) { bCU = u; pickA = a; pickB = b; }
						}
					}
					if (pickB >= 0) cascaded++;
				}
			}
			const [p, c] = realize(pool.P, mode.C, cm, l, nA, pickA, pickB, recall);
			pass.push(p); cost.push(c);
		}
	}
	return { pass: Float64Array.from(pass), cost: Float64Array.from(cost), abstainRate: abstained / Math.max(1, pass.length), cascadeRate: cascaded / Math.max(1, pass.length) };
}
function evalRouter(split, pool, mode, spec, lam, recall) {
	const nA = pool.nA, pass = [], cost = [];
	const fm = spec.failMult ?? FAIL_COST_MULT;
	for (const part of split.partitions) {
		const sc = part.scores, pp = sc.pPred[spec.cfg];
		const cm = sc.costMean[mode.key];
		const tc = spec.cost === "ridge" && mode.kind === "usd" ? sc.costTask[mode.key] : null;
		const useCfgCost = spec.cost === "config" && mode.kind === "usd";
		const R = spec.r === "learned" ? sc.learnedR : pool.Rprior;
		for (let t = 0; t < part.test.length; t++) {
			const po = t * nA;
			const ecFn = useCfgCost ? (a) => pool.configCost[a] : (tc ? (a) => tc[po + a] : (a) => cm[a]);
			const [a, b] = route(nA, pp, po, ecFn, R, lam, spec.cascade, fm);
			const [p, c] = realize(pool.P, mode.C, cm, part.test[t], nA, a, b, recall);
			pass.push(p); cost.push(c);
		}
	}
	return { pass: Float64Array.from(pass), cost: Float64Array.from(cost) };
}
function pairTrainUtil(pool, mode, cm, list, a, b, lam) {
	const nA = pool.nA; let s = 0;
	for (const l of list) { const [p, c] = realize(pool.P, mode.C, cm, l, nA, a, b, 1); s += p - lam * c; }
	return s / list.length;
}
function bestPair(pool, mode, cm, list, lam) {
	let best = null, bu = -1e18;
	for (let a = 0; a < pool.nA; a++) for (let b = 0; b < pool.nA; b++) {
		if (a === b) continue;
		const u = pairTrainUtil(pool, mode, cm, list, a, b, lam);
		if (u > bu) { bu = u; best = [a, b]; }
	}
	return best;
}
function evalFixedPair(split, pool, mode, lam, recall, oracle) {
	const pass = [], cost = [], pairs = [];
	let oraclePair = null;
	if (oracle) {
		const cm0 = split.partitions[0].scores.costMean[mode.key];
		oraclePair = bestPair(pool, mode, cm0, split.partitions.flatMap((p) => p.test), lam);
	}
	for (const part of split.partitions) {
		const cm = part.scores.costMean[mode.key];
		const pr = oracle ? oraclePair : bestPair(pool, mode, cm, part.train, lam);
		pairs.push(pr);
		for (const l of part.test) { const [p, c] = realize(pool.P, mode.C, cm, l, pool.nA, pr[0], pr[1], recall); pass.push(p); cost.push(c); }
	}
	return { pass: Float64Array.from(pass), cost: Float64Array.from(cost), pairs };
}
function evalBestSingle(split, pool, mode) {
	const pass = [], cost = [], picks = [], nA = pool.nA;
	for (const part of split.partitions) {
		const cm = part.scores.costMean[mode.key];
		let ba = 0, bp = -1, bc = 0;
		for (let a = 0; a < nA; a++) {
			let p = 0, c = 0; for (const l of part.train) { p += pool.P[l * nA + a]; c += cellCost(mode.C, cm, l, nA, a); }
			if (p > bp + 1e-12 || (Math.abs(p - bp) <= 1e-12 && c < bc)) { bp = p; bc = c; ba = a; }
		}
		picks.push(pool.arms[ba].key);
		for (const l of part.test) { pass.push(pool.P[l * nA + ba]); cost.push(cellCost(mode.C, cm, l, nA, ba)); }
	}
	return { pass: Float64Array.from(pass), cost: Float64Array.from(cost), picks };
}
function evalRandom(split, pool, mode) {
	const pass = [], cost = [], nA = pool.nA;
	for (const part of split.partitions) {
		const cm = part.scores.costMean[mode.key];
		for (const l of part.test) {
			let p = 0, c = 0; for (let a = 0; a < nA; a++) { p += pool.P[l * nA + a]; c += cellCost(mode.C, cm, l, nA, a); }
			pass.push(p / nA); cost.push(c / nA);
		}
	}
	return { pass: Float64Array.from(pass), cost: Float64Array.from(cost) };
}
function evalOracle(split, pool, mode, lam, two) {
	const pass = [], cost = [], nA = pool.nA;
	for (const part of split.partitions) {
		const cm = part.scores.costMean[mode.key];
		for (const l of part.test) {
			let bu = -1e18, bp = 0, bc = 0;
			for (let a = 0; a < nA; a++) {
				for (let b = two ? -1 : -2; b < (two ? nA : -1); b++) {
					if (b === a) continue;
					const [p, c] = realize(pool.P, mode.C, cm, l, nA, a, b < 0 ? -1 : b, 1);
					const u = p - lam * c;
					if (u > bu) { bu = u; bp = p; bc = c; }
				}
			}
			pass.push(bp); cost.push(bc);
		}
	}
	return { pass: Float64Array.from(pass), cost: Float64Array.from(cost) };
}
const mean = (v) => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i]; return s / v.length; };
function matchBudget(split, pool, mode, spec, targetCost) {
	let best = null, bd = 1e18;
	for (let k = -8; k <= 8; k++) {
		const lam = mode.lam * Math.pow(2, k / 2);
		const r = evalRouter(split, pool, mode, spec, lam, 1);
		const d = Math.abs(mean(r.cost) - targetCost);
		if (d < bd) { bd = d; best = { ...r, lam }; }
	}
	return best;
}

// ── bootstrap ──
function mulberry32(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function bootstrapMeans(vecs, keys, n, seed) {
	const K = keys.length, rng = mulberry32(seed), idx = new Int32Array(n);
	const pm = new Float64Array(BOOT * K), cm = new Float64Array(BOOT * K);
	for (let b = 0; b < BOOT; b++) {
		for (let i = 0; i < n; i++) idx[i] = Math.floor(rng() * n);
		for (let k = 0; k < K; k++) {
			const pv = vecs[keys[k]].pass, cv = vecs[keys[k]].cost; let sp = 0, sc = 0;
			for (let i = 0; i < n; i++) { sp += pv[idx[i]]; sc += cv[idx[i]]; }
			pm[b * K + k] = sp / n; cm[b * K + k] = sc / n;
		}
	}
	return { pm, cm, K };
}
function pct(sorted, q) { const i = q * (sorted.length - 1), lo = Math.floor(i), hi = Math.ceil(i); return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo); }
function summarize(draws, point) {
	const s = Float64Array.from(draws).sort();
	let le = 0, ge = 0; for (const d of draws) { if (d <= 0) le++; if (d >= 0) ge++; }
	const p = Math.min(1, Math.max(1 / draws.length, 2 * Math.min(le, ge) / draws.length));
	return { est: point, lo: pct(s, 0.025), hi: pct(s, 0.975), p };
}
function seedOf(str) { return fnv1a32(str) ^ 0x9e3779b9; }

// ── formatting ──
const f1 = (x) => (100 * x).toFixed(1);
const fmtCost = (mode, x) => (mode.kind === "share" ? x.toFixed(3) : "$" + x.toFixed(3));
function pctCI(s) { return `${f1(s.est)}% [${f1(s.lo)}, ${f1(s.hi)}]`; }
function costCI(mode, s) { return `${fmtCost(mode, s.est)} [${fmtCost(mode, s.lo)}, ${fmtCost(mode, s.hi)}]`; }
function sgn(x, d = 1) { return (x >= 0 ? "+" : "") + x.toFixed(d); }

const METHODS = {
	arm: { cfg: "arm", cost: "const", r: "prior", cascade: true, failMult: FAIL_COST_MULT },
	r33: { cfg: "r33", cost: "const", r: "prior", cascade: true, failMult: FAIL_COST_MULT },
	r33_direct: { cfg: "r33", cost: "const", r: "prior", cascade: false, failMult: FAIL_COST_MULT },
	r33_def: { cfg: "r33", cost: "config", r: "prior", cascade: true, failMult: FAIL_COST_MULT },
	r33_def_direct: { cfg: "r33", cost: "config", r: "prior", cascade: false, failMult: FAIL_COST_MULT },
	arm_def: { cfg: "arm", cost: "config", r: "prior", cascade: true, failMult: FAIL_COST_MULT },
	abl_old12: { cfg: "old12", cost: "const", r: "prior", cascade: true, failMult: 1.0 },
	abl_cost: { cfg: "r33", cost: "ridge", r: "prior", cascade: true, failMult: FAIL_COST_MULT },
	abl_r: { cfg: "r33", cost: "const", r: "learned", cascade: true, failMult: FAIL_COST_MULT },
};
const LABELS_USD = {
	random: "Random model (expected)",
	best_single: "Best Single Model (OOF)",
	arm: "Arm-Only Router (OOF)",
	fixed_oof: "Fixed Cascade (OOF best train pair)",
	fixed_oracle: "Fixed Cascade (in-sample oracle pair; UPPER BOUND)",
	r33: "CDE-Cortex-1 (r3.5 shipped, train-mean costs)",
	r33_direct: "CDE-Cortex-1 (r3.5, 1-AI only)",
	r33_m: "CDE-Cortex-1 r3.5 @ budget matched to Fixed OOF",
	r33_def: `CDE-Cortex-1 (r3.5 route() verified: has_verifier=True, lam=${DEF_LAMBDA}, config prices)`,
	r33_def_direct: `CDE-Cortex-1 (r3.5 route() bare default: has_verifier=False, 1-AI direct, lam=${DEF_LAMBDA}, config prices)`,
	pi_shipped: `Pi shipped policy (verified cascade, RISK_PROFILES, lam=${DEF_LAMBDA}, config prices)`,
	pi_shipped_direct: `Pi shipped bare default (no verifier, 1-AI direct, RISK_PROFILES, lam=${DEF_LAMBDA}, config prices)`,
	abl_old12: "  abl: old lang prior 0.12 & mult=1.0",
	abl_cost: "  abl: + per-task cost Ridge (eff len)",
	abl_r: "  abl: + learned pairwise r_ab (m=25)",
	oracle1: "Per-task Oracle (1-AI, hindsight)",
	oracle2: "Per-task Oracle (2-AI cascade, hindsight)",
};
const LABELS_SHARE = {
	random: "Random model (expected)",
	best_single: "Best Single Model (OOF)",
	arm: "Arm-Only Router (OOF)",
	fixed_oof: "Fixed Cascade (OOF best train pair)",
	fixed_oracle: "Fixed Cascade (in-sample oracle pair; UPPER BOUND)",
	r33: "CDE-Cortex-1 (r3.5 shipped)",
	r33_direct: "CDE-Cortex-1 (r3.5, 1-AI only)",
	r33_m: "CDE-Cortex-1 r3.5 @ budget matched to Fixed OOF",
	abl_old12: "  abl: old lang prior 0.12 & mult=1.0",
	abl_r: "  abl: + learned pairwise r_ab (m=25)",
	oracle1: "Per-task Oracle (1-AI, hindsight)",
	oracle2: "Per-task Oracle (2-AI cascade, hindsight)",
};

function runTable(pool, split, mode) {
	const lam = mode.lam, nTest = split.partitions.reduce((s, p) => s + p.test.length, 0);
	const isUsd = mode.kind === "usd";
	const LABELS = isUsd ? LABELS_USD : LABELS_SHARE;
	const vecs = {}, info = {};
	vecs.random = evalRandom(split, pool, mode);
	const bs = evalBestSingle(split, pool, mode); vecs.best_single = bs; info.bestSingle = bs.picks;
	const fx = evalFixedPair(split, pool, mode, lam, 1, false); vecs.fixed_oof = fx; info.fixedPairs = fx.pairs.map(([a, b]) => `${pool.arms[a].model} -> ${pool.arms[b].model}`);
	const fo = evalFixedPair(split, pool, mode, lam, 1, true); vecs.fixed_oracle = fo; info.oraclePair = `${pool.arms[fo.pairs[0][0]].model} -> ${pool.arms[fo.pairs[0][1]].model}`;
	for (const k of ["arm", "r33", "r33_direct", "abl_old12", "abl_r"]) vecs[k] = evalRouter(split, pool, mode, METHODS[k], lam, 1);
	if (isUsd) {
		vecs.abl_cost = evalRouter(split, pool, mode, METHODS.abl_cost, lam, 1);
		vecs.r33_def = evalRouter(split, pool, mode, METHODS.r33_def, DEF_LAMBDA, 1);
		vecs.r33_def_direct = evalRouter(split, pool, mode, METHODS.r33_def_direct, DEF_LAMBDA, 1);
		const piSh = evalPiShipped(split, pool, mode, DEF_LAMBDA, 1, pool.ctx.tasks, true);
		vecs.pi_shipped = piSh;
		const piShDir = evalPiShipped(split, pool, mode, DEF_LAMBDA, 1, pool.ctx.tasks, false);
		vecs.pi_shipped_direct = piShDir;
		info.piShipped = { abstainRate: piSh.abstainRate, cascadeRate: piSh.cascadeRate, directAbstainRate: piShDir.abstainRate };
		vecs.arm_def = evalRouter(split, pool, mode, METHODS.arm_def, DEF_LAMBDA, 1);
		const fxd = evalFixedPair(split, pool, mode, DEF_LAMBDA, 1, false);
		vecs.fixed_def = fxd;
		info.fixedDefPairs = fxd.pairs.map(([a, b]) => `${pool.arms[a].model} -> ${pool.arms[b].model}`);
	}
	const target = mean(vecs.fixed_oof.cost);
	const m1 = matchBudget(split, pool, mode, METHODS.r33, target);
	vecs.r33_m = m1; info.matchedLam = { r33: m1.lam, target };
	vecs.oracle1 = evalOracle(split, pool, mode, lam, false);
	vecs.oracle2 = evalOracle(split, pool, mode, lam, true);

	// imperfect verifier sensitivity (decisions unchanged; only realized escalation is thinned)
	const sens = {};
	for (const rc of RECALLS) {
		const tag = `R${Math.round(rc * 100)}`;
		sens[tag] = {
			fixed_oof: evalFixedPair(split, pool, mode, lam, rc, false),
			arm: evalRouter(split, pool, mode, METHODS.arm, lam, rc),
			r33: evalRouter(split, pool, mode, METHODS.r33, lam, rc),
		};
		for (const m of Object.keys(sens[tag])) vecs[`${m}@${tag}`] = sens[tag][m];
	}

	const keys = Object.keys(vecs);
	const boot = bootstrapMeans(vecs, keys, nTest, seedOf(`${pool.key}/${split.key}/${mode.key}`));
	const ki = new Map(keys.map((k, i) => [k, i]));
	const col = (arr, k) => { const out = new Float64Array(BOOT); const j = ki.get(k); for (let b = 0; b < BOOT; b++) out[b] = arr[b * boot.K + j]; return out; };
	const point = (k) => ({ pass: mean(vecs[k].pass), cost: mean(vecs[k].cost) });
	const ci = (k) => {
		const pt = point(k);
		return { pass: summarize(col(boot.pm, k), pt.pass), cost: summarize(col(boot.cm, k), pt.cost) };
	};
	const diff = (k1, k2, utilLam = lam) => {
		const a = col(boot.pm, k1), b = col(boot.pm, k2), ca = col(boot.cm, k1), cb = col(boot.cm, k2);
		const dp = a.map((v, i) => v - b[i]), dc = ca.map((v, i) => v - cb[i]), du = dp.map((v, i) => v - utilLam * dc[i]);
		const p1 = point(k1), p2 = point(k2);
		return {
			pass: summarize(dp, p1.pass - p2.pass), cost: summarize(dc, p1.cost - p2.cost),
			util: summarize(du, (p1.pass - utilLam * p1.cost) - (p2.pass - utilLam * p2.cost)),
			utilLam,
		};
	};
	const rows = {}; for (const k of Object.keys(LABELS)) rows[k] = ci(k);
	const compSpecs = [
		["r33", "fixed_oof", "CDE r3.5 vs Fixed Cascade (OOF) @ same lambda", lam],
		["r33_m", "fixed_oof", "CDE r3.5 vs Fixed Cascade (OOF) @ MATCHED budget", lam],
		["r33", "arm", "CDE r3.5 vs Arm-Only Router (OOF)", lam],
		["r33", "best_single", "CDE r3.5 vs Best Single Model (OOF)", lam],
		["r33", "abl_old12", "CDE r3.5 vs Old Prior (0.12, mult=1.0)", lam],
	];
	if (isUsd) {
		compSpecs.push(["r33_def", "fixed_def", `CDE r3.5 route() defaults vs Fixed OOF (@ lam=${DEF_LAMBDA})`, DEF_LAMBDA]);
		compSpecs.push(["r33_def", "arm_def", `CDE r3.5 route() defaults vs Arm-Only (@ lam=${DEF_LAMBDA}, config prices)`, DEF_LAMBDA]);
		compSpecs.push(["pi_shipped", "fixed_def", `Pi shipped verified vs Fixed OOF (@ lam=${DEF_LAMBDA})`, DEF_LAMBDA]);
		compSpecs.push(["pi_shipped", "r33_def", `Pi shipped verified vs CDE r3.5 route(has_verifier=True) (@ lam=${DEF_LAMBDA})`, DEF_LAMBDA]);
		compSpecs.push(["r33_def_direct", "best_single", `CDE r3.5 bare direct default vs Best Single (OOF) (@ lam=${DEF_LAMBDA})`, DEF_LAMBDA]);
		compSpecs.push(["pi_shipped_direct", "r33_def_direct", `Pi bare direct default vs CDE r3.5 bare direct default (@ lam=${DEF_LAMBDA})`, DEF_LAMBDA]);
	}
	const comps = compSpecs.map(([a, b, label, ul]) => ({ label, a, b, ...diff(a, b, ul) }));
	const sensRows = RECALLS.map((rc) => {
		const tag = `R${Math.round(rc * 100)}`;
		const o = { recall: rc };
		for (const m of ["fixed_oof", "arm", "r33"]) o[m] = point(`${m}@${tag}`);
		o.r33_vs_fixed = diff(`r33@${tag}`, `fixed_oof@${tag}`, lam);
		return o;
	});
	return { poolKey: pool.key, split: split.key, splitLabel: split.label, mode: mode.key, modeLabel: mode.label, lambda: lam, n: nTest, labels: LABELS, rows, comps, sensRows, info };
}

function printTable(T, mode) {
	console.log(`\n#### ${T.poolKey} | ${T.split} | cost = ${T.modeLabel} | n=${T.n} tasks | lambda=${T.lambda}`);
	console.log(`_${T.splitLabel}_`);
	console.log(`Fixed pairs chosen on train: ${[...new Set(T.info.fixedPairs)].join("; ")}; in-sample oracle pair: ${T.info.oraclePair}; best single (train): ${[...new Set(T.info.bestSingle)].join(", ")}`);
	if (T.info.fixedDefPairs) {
		console.log(`Fixed pairs chosen on train @ shipped lam=${DEF_LAMBDA}: ${[...new Set(T.info.fixedDefPairs)].join("; ")}`);
	}
	if (T.info.piShipped) {
		console.log(`Pi shipped policy rates: ${(100 * T.info.piShipped.abstainRate).toFixed(1)}% abstained->safestFallback, ${(100 * T.info.piShipped.cascadeRate).toFixed(1)}% cascaded`);
	}
	console.log(`Budget matching (cost only; lambda grid 2^(-4..4) x base, closest realized cost): target ${fmtCost(mode, T.info.matchedLam.target)}, lambda r3.5=${T.info.matchedLam.r33.toPrecision(3)}${T.info.matchedLam.target < 1e-9 ? " (target is 0 => the best fixed pair never calls the frontier model)" : ""}`);
	console.log("\n| Method | Pass % [95% CI] | Cost [95% CI] | Utility |");
	console.log("|---|---|---|---|");
	for (const k of Object.keys(T.labels)) {
		const r = T.rows[k];
		console.log(`| ${T.labels[k]} | ${pctCI(r.pass)} | ${costCI(mode, r.cost)} | ${(r.pass.est - T.lambda * r.cost.est).toFixed(4)} |`);
	}
	console.log("\nPaired bootstrap differences (A - B; 95% CI; two-sided bootstrap p):");
	console.log("| Comparison | dPass pts [CI] p | dCost [CI] | dUtility [CI] p |");
	console.log("|---|---|---|---|");
	for (const c of T.comps) {
		const sc = (s) => `${sgn(100 * s.est)} [${sgn(100 * s.lo)}, ${sgn(100 * s.hi)}]`;
		const cc = c.cost;
		console.log(`| ${c.label} | ${sc(c.pass)} p=${c.pass.p.toFixed(3)} | ${sgn(cc.est, 3)} [${sgn(cc.lo, 3)}, ${sgn(cc.hi, 3)}] | ${sgn(c.util.est, 4)} [${sgn(c.util.lo, 4)}, ${sgn(c.util.hi, 4)}] p=${c.util.p.toFixed(3)} |`);
	}
}
function printSens(T, mode) {
	console.log(`\n#### Imperfect-verifier sensitivity: ${T.poolKey} | ${T.split} | cost = ${T.modeLabel} | n=${T.n}`);
	console.log("(Router decisions unchanged; with prob 1-recall a Stage-1 failure goes undetected, is accepted as a silent flaw, and does NOT escalate.)");
	console.log("| Recall | Fixed OOF pass / cost | Arm-Only pass / cost | CDE r3.5 pass / cost | r3.5 - Fixed dPass pts [CI] p |");
	console.log("|---|---|---|---|---|");
	for (const r of T.sensRows) {
		const c = (m) => `${f1(r[m].pass)}% / ${fmtCost(mode, r[m].cost)}`;
		const d = r.r33_vs_fixed.pass;
		console.log(`| ${(100 * r.recall).toFixed(0)}% | ${c("fixed_oof")} | ${c("arm")} | ${c("r33")} | ${sgn(100 * d.est)} [${sgn(100 * d.lo)}, ${sgn(100 * d.hi)}] p=${d.p.toFixed(3)} |`);
	}
	const r100 = T.sensRows[0].r33.pass, r70 = T.sensRows[T.sensRows.length - 1].r33.pass;
	console.log(`Slope (r3.5): ${((100 * (r100 - r70)) / 3).toFixed(2)} pts lost per 10% recall drop.`);
}

// ── main ──
function main() {
	const wasm = loadWasm();
	process.stderr.write("Loading data & hashing briefs once via r3.5 router-core.wasm...\n");
	const ctx = loadAll(wasm);
	const { tasks } = ctx;

	const poolSpecs = [
		{
			key: "A", name: "rebench_py_2026_spring (Python, real USD, swelike-py)", costKind: "usd", minCov: 0.95,
			taskFilter: (t) => t.split === "rebench_py_2026_spring",
			obsFilter: (o, arm) => arm.scaffold === "swelike-py" && o.cost > 0,
			lamTrainMask: (t) => t.month !== null && t.month <= "2026-04",
			makeSplits: (pool, tk) => [
				temporalSplit(pool, tk, "2026-04", "tempA", "HELD-OUT TEMPORAL SPLIT: train 2026-03..2026-04 -> test 2026-05 (future suites excluded; previously inspected in r3.2)"),
				makeCvSplit(pool, tk, "cv5", "5-fold unseen-repo CV (non-temporal; for reference)", "cv", [0, 1, 2, 3, 4], "cv", () => true),
			],
		},
		{
			key: "B", name: "rebench_multi_2026_07 (5 languages, swelike, tokens x price table)", costKind: "tokens", minCov: 0.95, frontierModel: "claude-fable-5",
			taskFilter: (t) => t.split === "rebench_multi_2026_07",
			obsFilter: (o, arm) => arm.scaffold === "swelike",
			lamTrainMask: (t) => t.month !== null && t.month <= "2026-05",
			makeSplits: (pool, tk) => [
				temporalSplit(pool, tk, "2026-05", "tempB", "HELD-OUT TEMPORAL SPLIT: train 2026-05 -> test 2026-06 (future suites excluded; previously inspected in r3.2)"),
				makeCvSplit(pool, tk, "cv5", "5-fold unseen-repo CV (non-temporal; for reference)", "cv", [0, 1, 2, 3, 4], "cv", () => true),
			],
		},
		{
			key: "C", name: "swebench (10 named + other languages, real USD, 11 models)", costKind: "usd", minCov: 700 / 800,
			taskFilter: (t) => t.suite === "swebench",
			obsFilter: (o) => o.cost > 0,
			lamTrainMask: (t) => t.fold !== 4,
			makeSplits: sweFolds,
		},
		{
			key: "D", name: "longtail_swe_2026 (13 languages, swelike, tokens x price table)", costKind: "tokens", minCov: 0.95, frontierModel: "claude-opus-5.5@high",
			taskFilter: (t) => t.split === "longtail_swe_2026",
			obsFilter: (o, arm) => arm.scaffold === "swelike",
			lamTrainMask: (t) => t.fold !== 4,
			makeSplits: sweFolds,
		},
	];
	const pools = poolSpecs.map((s) => { const p = buildPool({ ...ctx }, { ...s }); p.ctx = ctx; return p; });

	console.log("# CDE-Cortex-1 (r3.5) baseline & modeling evaluation (leak-free)\n");
	console.log(`Policy defaults from config.json: lambdaCost=${DEF_LAMBDA}, r_same=${R_SAME}, r_cross=${R_CROSS}, cascadeFailCostMult=${FAIL_COST_MULT}.`);
	console.log(`Token price table (ASSUMED public list prices, USD per 1M tokens; dated ${PRICE_DATE}; analyst assumptions, not invoices):`);
	console.log("| model | in | cached in | out |\n|---|---|---|---|");
	for (const [m, p] of Object.entries(PRICES)) console.log(`| ${m} | ${p[0]} | ${p[1]} | ${p[2]} |`);
	console.log("\n## Pools");
	for (const p of pools) {
		console.log(`- **${p.key}** ${p.name}: n=${p.nT} complete tasks, ${p.nA} arms, missing cost cells=${p.missingCount}; lambda(usd)=${p.modes[0].lam} (=0.10/train-mean-arm-cost ${p.trainMeanArmCost.toFixed(3)})${p.modes[1] ? ", lambda(share)=0.15" : ""}`);
		for (const s of p.splits) console.log(`  - split ${s.key}: ${s.label}; ${s.partitions.map((q) => `train ${q.train.length}/test ${q.test.length}`).join(", ")}`);
	}

	process.stderr.write("Scoring partitions (strictly train-only fits)...\n");
	for (const p of pools) for (const s of p.splits) for (const part of s.partitions) scorePartition(p, part, tasks);

	// ── Log-loss check on dev folds 0-3 (pools C & D) ──
	console.log("\n## Dev-fold OOF soft log-loss (pools C & D, folds 0-3 only; lower is better)");
	console.log("| pool | arm-only | old lang prior (0.12) | r3.5 shipped (lang prior 0.03) |\n|---|---|---|---|");
	const ll = { arm: 0, old12: 0, r33: 0 }; let nll = 0;
	for (const p of pools.filter((q) => q.key === "C" || q.key === "D")) {
		const dev = p.splits.find((s) => s.key === "dev4"), row = {};
		for (const cfg of ["arm", "old12", "r33"]) {
			let s = 0, n = 0;
			for (const part of dev.partitions) for (let t = 0; t < part.test.length; t++) for (let a = 0; a < p.nA; a++) {
				const y = p.P[part.test[t] * p.nA + a], q = Math.min(1 - 1e-6, Math.max(1e-6, part.scores.pPred[cfg][t * p.nA + a]));
				s -= y * Math.log(q) + (1 - y) * Math.log(1 - q); n++;
			}
			row[cfg] = s / n; ll[cfg] += s; if (cfg === "r33") nll += n;
		}
		console.log(`| ${p.key} | ${row.arm.toFixed(5)} | ${row.old12.toFixed(5)} | ${row.r33.toFixed(5)} |`);
	}
	console.log(`| pooled | ${(ll.arm / nll).toFixed(5)} | ${(ll.old12 / nll).toFixed(5)} | ${(ll.r33 / nll).toFixed(5)} |`);

	const results = {
		encoderId: packConfig.encoderId,
		priceDate: PRICE_DATE,
		policyDefaults: { lambdaCost: DEF_LAMBDA, rSame: R_SAME, rCross: R_CROSS, failCostMult: FAIL_COST_MULT },
		prices: PRICES,
		devLogLoss: { arm: ll.arm / nll, old12: ll.old12 / nll, r33: ll.r33 / nll },
		pools: {},
	};
	console.log("\n## Results");
	const order = { dev: 0, holdout: 1, cv: 2 };
	for (const p of pools) {
		console.log(`\n### Pool ${p.key}: ${p.name}`);
		results.pools[p.key] = { name: p.name, n: p.nT, arms: p.arms.map((a) => a.key), missingCount: p.missingCount, tables: [] };
		const single = p.arms.map((a, i) => { let s = 0; for (let l = 0; l < p.nT; l++) s += p.P[l * p.nA + i]; return `${a.model} ${f1(s / p.nT)}%`; });
		console.log(`Per-arm pass over all ${p.nT} tasks (descriptive only): ${single.join(", ")}`);
		for (const s of [...p.splits].sort((a, b) => order[a.kind] - order[b.kind])) {
			for (const mode of p.modes) {
				const T = runTable(p, s, mode);
				printTable(T, mode);
				results.pools[p.key].tables.push(T);
			}
		}
	}
	console.log("\n## Imperfect-verifier sensitivity (all holdouts & 5-fold CV)");
	for (const p of pools) for (const T of results.pools[p.key].tables) {
		if (T.split === "dev4") continue;
		printSens(T, p.modes.find((m) => m.key === T.mode));
	}
	console.log(`\nDone in ${((Date.now() - T0) / 1000).toFixed(1)}s (bootstrap resamples: ${BOOT}).`);
	if (jsonOut) {
		writeFileSync(jsonOut, JSON.stringify(results, (k, v) => (v instanceof Float64Array ? Array.from(v) : v), 1));
		console.log(`JSON written to ${jsonOut}`);
	}
}

main();
