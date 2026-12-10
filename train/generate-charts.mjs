#!/usr/bin/env node
// Generates 5 reproducible, strictly ZERO-LEAKAGE unseen-repository benchmark charts (SVG)
// for the CDE-Cortex-1 (r3.5) model card and CDEngine README using ONLY public benchmarks in
// `.cache/`, `router-core.wasm`, and native `zig build run-train`.
//
// ZERO-LEAKAGE GUARANTEE:
//   For every test repository fold (5 folds hashed by repo), BOTH the text/feature encoder
//   AND every candidate LLM's skill profile are retrained strictly out-of-fold. No task
//   from a test repository ever touches encoder or model fitting.
//
// Outputs (5 plain-English SVGs):
//   1. pareto-cost-quality.svg       — 2026 Frontier Pool (SWE-rebench Python, real USD bills)
//   2. multilingual-swebench.svg     — 10+ Languages SWE-bench (real USD bills; cross-lab routing + OOF fixed cascade)
//   3. frontier-nov2026-longtail.svg — Nov 2026 Frontier (Longtail-SWE, 13 languages; OOF router, Arm-Only & fixed cascades)
//   4. calibration-reliability.svg   — Pre-run forecast accuracy (pass chance & deployed silent-flaw risk vs Arm-Only)
//   5. cat-lolo-convergence.svg      — 12-Lab calibration-bank onboarding vs Beta(1,1) & 2-line Logit Offset (Off)
//
// Usage:
//   node train/generate-charts.mjs [--out-dir ./packs/coding-agent-v1/charts] [--fast]

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const packDir = resolve(repoRoot, "packs", "coding-agent-v1");
const cacheDir = resolve(repoRoot, ".cache");

let outDir = resolve(packDir, "charts");
let fastMode = false;
for (let i = 2; i < process.argv.length; i++) {
	if (process.argv[i] === "--out-dir" && i + 1 < process.argv.length) {
		outDir = resolve(process.argv[++i]);
	} else if (process.argv[i] === "--fast") {
		fastMode = true;
	}
}

const MAX_BRIEF_BYTES = 65_536;
const N_STRUCT = 32;
const N_BUCKETS = 2048;
const D = 16;
const N_FOLDS = 5;
const MIN_VAR = 0.001;
const MAX_VAR = 4.0;
const SQRT2PI = Math.sqrt(2 * Math.PI);

// Exact production r3.5 prior variances matching src/export.zig & src/train.zig
const PRIOR_ALPHA_VAR = 1.50;
const PRIOR_AXIS_VARS = [
	0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004,
	0.03,  0.03,  0.03,  0.03,  0.03,  0.03,  0.004, 0.004,
];

function upperLen(n) { return (n * (n + 1)) / 2; }
function upperIdx(n, r, c) { if (r > c) { const t = r; r = c; c = t; } return (r * (2 * n - r + 1)) / 2 + (c - r); }
function align16(n) { return (n + 15) & ~15; }
function escXml(str) { return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
function fnv1a32(str) { let h = 0x811c9dc5; for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; } return h >>> 0; }
function sigmoid(z) { if (z >= 0) return 1 / (1 + Math.exp(-Math.min(z, 60))); const e = Math.exp(Math.max(z, -60)); return e / (1 + e); }
function clamp(v, lo, hi) { return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : 0; }

// Exact normal CDF + Acklam inverse normal matching reference_loader.py & src/irt.zig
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

// Deterministic paired bootstrap two-sided p-value (matches train/eval-baselines.mjs fold order & seed!)
function mulberry32(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function seedOf(str) { return fnv1a32(str) ^ 0x9e3779b9; }
function pairedBootstrapPassP(aVec, bVec, completeIds, foldOf, seed, boot = 2000) {
	// Order tasks fold-by-fold (0..4) identically to train/eval-baselines.mjs so p-values match tables to 3 decimals!
	const order = [];
	for (let vf = 0; vf < N_FOLDS; vf++) {
		for (let i = 0; i < completeIds.length; i++) if (foldOf(completeIds[i]) === vf) order.push(i);
	}
	const n = order.length;
	let allZero = true;
	for (let i = 0; i < n; i++) if (Math.abs(aVec[order[i]] - bVec[order[i]]) > 1e-12) { allZero = false; break; }
	if (allZero) return 1.0;
	const rng = mulberry32(seed);
	let le = 0, ge = 0;
	for (let b = 0; b < boot; b++) {
		let d = 0;
		for (let i = 0; i < n; i++) { const k = order[Math.floor(rng() * n)]; d += aVec[k] - bVec[k]; }
		if (d <= 0) le++;
		if (d >= 0) ge++;
	}
	return Math.min(1, Math.max(1 / boot, (2 * Math.min(le, ge)) / boot));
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
function scoreArmLocal(phi, diff, mean, cov) {
	const d1 = mean.length;
	let z = mean[0] - diff; for (let i = 0; i < phi.length; i++) z += phi[i] * mean[i + 1];
	let q = cov[0]; for (let i = 0; i < phi.length; i++) q += 2 * phi[i] * cov[i + 1];
	let idx = d1; for (let r = 0; r < phi.length; r++) { const pr = phi[r]; q += pr * pr * cov[idx++]; for (let c = r + 1; c < phi.length; c++) q += 2 * pr * phi[c] * cov[idx++]; }
	const v = Math.max(0, q);
	return { z, sigma: Math.sqrt(v), pPred: sigmoid(z / Math.sqrt(1 + (Math.PI / 8) * v)) };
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
	return f;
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

// Loads all 6 public datasets and trains 5 strictly zero-leakage r3.5 fold encoders (bit-aligned with src/train.zig)
function loadAllAndTrainFoldEncoders(wasm) {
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
			tasks.push({
				id: row.instance_id, suite: s.name, split: sp, famIdx: splitToFam.get(sp),
				repo: row.repo || row.instance_id, lang: (row.language || "").toLowerCase(),
				fold: fnv1a32(row.repo || row.instance_id) % N_FOLDS,
				raw: extractStructured32(row.problem_statement || "", row.language || ""),
				sparse: hashBriefSparse(wasm, row.problem_statement || ""),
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
			obs.push({ ti, ai, si: scafMap.get(scaf), y: row.resolved ? 1 : 0, cost: row.cost_usd || 0 });
		}
	}
	const taskArmCnt = new Map();
	for (const o of obs) { const k = o.ti * 10000 + o.ai; taskArmCnt.set(k, (taskArmCnt.get(k) || 0) + 1); }
	for (const o of obs) o.invRuns = 1.0 / taskArmCnt.get(o.ti * 10000 + o.ai);

	function trainFold(vf) {
		const trMask = tasks.map((t) => t.fold !== vf);
		const trObs = obs.filter((o) => tasks[o.ti].fold !== vf);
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
		const wBS = new Float64Array(N_STRUCT), wBT = new Float64Array(N_BUCKETS);
		const alphas = new Float64Array(arms.length), scafOff = new Float64Array(scafMap.size), nFam = splitToFam.size, famOff = new Float64Array(nFam);
		const bTask = new Float64Array(tasks.length), gBTask = new Float64Array(tasks.length);
		const mBS = new Float64Array(N_STRUCT), vBS = new Float64Array(N_STRUCT), mBT = new Float64Array(N_BUCKETS), vBT = new Float64Array(N_BUCKETS);
		const mA = new Float64Array(arms.length), vA = new Float64Array(arms.length), mS = new Float64Array(scafMap.size), vS = new Float64Array(scafMap.size), mF = new Float64Array(nFam), vF = new Float64Array(nFam);

		for (let ep = 1; ep <= 160; ep++) {
			const lr = 0.04 / (1 + 0.005 * ep);
			let gBias = 0;
			const gBS = new Float64Array(N_STRUCT), gBT = new Float64Array(N_BUCKETS), gA = new Float64Array(arms.length), gS = new Float64Array(scafMap.size), gF = new Float64Array(nFam);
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
			adamStep(alphas, gA, mA, vA, lr * 1.5, 0.5, ep, 0, arms.length); adamStep(scafOff, gS, mS, vS, lr * 1.2, 1.0, ep, 0, scafOff.length); adamStep(famOff, gF, mF, vF, lr * 1.2, 0.25, ep, 0, nFam);
			let aS = 0; for (let a = 0; a < arms.length; a++) aS += alphas[a]; const ma = aS / arms.length; for (let a = 0; a < arms.length; a++) alphas[a] -= ma; bBias -= ma;
			let sS = 0; for (let s = 0; s < scafOff.length; s++) sS += scafOff[s]; const ms = sS / scafOff.length; for (let s = 0; s < scafOff.length; s++) scafOff[s] -= ms;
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
		return tasks.map((t, ti) => {
			const xs = xStd[ti], sp = t.sparse, phi = new Float64Array(D);
			for (let k = 0; k < D; k++) {
				let acc = 0; for (let j = 0; j < N_STRUCT; j++) acc += wPhiStruct[k * N_STRUCT + j] * xs[j];
				if (phiScales[k]) { const off = k * N_BUCKETS; let ta = 0; for (let s = 0; s < sp.idx.length; s++) ta += sp.val[s] * wPTI8[off + sp.idx[s]]; acc += phiScales[k] * ta; }
				phi[k] = clamp(acc, -4, 4);
			}
			let b = bBias; for (let j = 0; j < N_STRUCT; j++) b += wBS[j] * xs[j];
			if (bScale) { let ta = 0; for (let s = 0; s < sp.idx.length; s++) ta += sp.val[s] * wBTI8[sp.idx[s]]; b += bScale * ta; }
			return { phi: Array.from(phi), diff: clamp(b, -6, 6) };
		});
	}

	console.log("Training 5 strictly zero-leakage r3.5 fold encoders (neither encoder nor models see test repos)...");
	const foldEnc = [0, 1, 2, 3, 4].map((vf) => trainFold(vf));
	return { tasks, arms, obs, foldEnc };
}

// Runs native `zig build run-train -Doptimize=ReleaseFast -- --dump-cal` for Charts 4 & 5
function runNativeTrainEval() {
	const r = spawnSync("zig", ["build", "run-train", "-Doptimize=ReleaseFast", "--", "--dump-cal"], {
		cwd: repoRoot,
		encoding: "utf8",
		windowsHide: true,
		timeout: 180_000,
	});
	if (r.status !== 0) throw new Error(`zig build run-train failed: ${r.stderr || r.stdout}`);

	const calClean = { n: 0, ece: 0, bins: [] };
	const calSilent = { n: 0, ece: 0, bins: [] };
	const labs = [];
	let meanRow = null;
	let passAuc = 0, sfAuc = 0, armPassAuc = 0, armSfAuc = 0;
	const headEce = { clean: 0, silent: 0, armClean: 0, armSilent: 0 };
	const splitSilent = { arm: {}, mirt: {} };
	let curSection = null;

	const armRe = /JOINT 6-FAMILY \(Arm-only\)\s+n=\d+\s+PassAUC=([\d.]+)\s+ECE=([\d.]+)\s+SilentFlaw\|Fail AUC=([\d.]+)\s+\(ECE=([\d.]+)/;
	const jointRe = /JOINT 6-FAMILY \(r3\.5 MIRT\)\s+n=\d+\s+PassAUC=([\d.]+)\s+ECE=([\d.]+)\s+SilentFlaw\|Fail AUC=([\d.]+)\s+\(ECE=([\d.]+)/;
	const splitSilentRe = /per-split SilentAUC:\s+tb2=([\d.]+)\s+msb=([\d.]+)\s+reb_py26=([\d.]+)\s+reb_mu26=([\d.]+)\s+longtail26=([\d.]+)\s+lhtb26=([\d.]+)/;
	const cleanBinRe = /CAL_CLEAN_BIN idx=(\d+) n=(\d+) pred=([\d.]+) obs=([\d.]+)/;
	const cleanSumRe = /CAL_CLEAN_SUMMARY n=(\d+) q_ece=([\d.]+)/;
	const silentBinRe = /CAL_SILENT_BIN idx=(\d+) n=(\d+) pred=([\d.]+) obs=([\d.]+)/;
	const silentSumRe = /CAL_SILENT_SUMMARY n=(\d+) q_ece=([\d.]+)/;
	const rowRe = /Held-out lab:\s+(\S+)\s+\(\s*(\d+)\s+arms?\)\s+K=0\(50%\)=\s*([\d.]+)%\s+Rand12:\s+Beta=\s*([\d.]+)%\s+Off=\s*([\d.]+)%\s+IRT=\s*([\d.]+)%\s+Easy12:\s+Beta=\s*([\d.]+)%\s+Off=\s*([\d.]+)%\s+IRT=\s*([\d.]+)%\s+Hard12:\s+Beta=\s*([\d.]+)%\s+Off=\s*([\d.]+)%\s+IRT=\s*([\d.]+)%\s+TextAUC=([\d.]+)/;
	const meanRe = /12-LAB MEAN:\s+K=0\(50%\)=\s*([\d.]+)%\s+Rand12:\s+Beta=\s*([\d.]+)%\s+Off=\s*([\d.]+)%\s+IRT=\s*([\d.]+)%\s+Easy12:\s+Beta=\s*([\d.]+)%\s+Off=\s*([\d.]+)%\s+IRT=\s*([\d.]+)%\s+Hard12:\s+Beta=\s*([\d.]+)%\s+Off=\s*([\d.]+)%\s+IRT=\s*([\d.]+)%\s+TextAUC=([\d.]+)/;

	for (const line of r.stdout.split(/\r?\n/)) {
		let m;
		if ((m = line.match(armRe))) { curSection = "arm"; armPassAuc = Number(m[1]); headEce.armClean = Number(m[2]); armSfAuc = Number(m[3]); headEce.armSilent = Number(m[4]); }
		else if ((m = line.match(jointRe))) { curSection = "mirt"; passAuc = Number(m[1]); headEce.clean = Number(m[2]); sfAuc = Number(m[3]); headEce.silent = Number(m[4]); }
		else if ((m = line.match(splitSilentRe)) && curSection) {
			splitSilent[curSection] = { tb2: Number(m[1]), msb: Number(m[2]), reb_py26: Number(m[3]), reb_mu26: Number(m[4]), longtail26: Number(m[5]), lhtb26: Number(m[6]) };
		}
		else if ((m = line.match(cleanBinRe))) calClean.bins.push({ n: Number(m[2]), meanPred: Number(m[3]), obsRate: Number(m[4]) });
		else if ((m = line.match(cleanSumRe))) { calClean.n = Number(m[1]); calClean.ece = Number(m[2]); }
		else if ((m = line.match(silentBinRe))) calSilent.bins.push({ n: Number(m[2]), meanPred: Number(m[3]), obsRate: Number(m[4]) });
		else if ((m = line.match(silentSumRe))) { calSilent.n = Number(m[1]); calSilent.ece = Number(m[2]); }
		else if ((m = line.match(rowRe))) {
			labs.push({
				lab: m[1], arms: Number(m[2]),
				err0: Number(m[3]) / 100,
				randBeta: Number(m[4]) / 100, randOff: Number(m[5]) / 100, randIrt: Number(m[6]) / 100,
				easyBeta: Number(m[7]) / 100, easyOff: Number(m[8]) / 100, easyIrt: Number(m[9]) / 100,
				hardBeta: Number(m[10]) / 100, hardOff: Number(m[11]) / 100, hardIrt: Number(m[12]) / 100,
				textAuc: Number(m[13]),
			});
		} else if ((m = line.match(meanRe))) {
			meanRow = {
				err0: Number(m[1]) / 100,
				randBeta: Number(m[2]) / 100, randOff: Number(m[3]) / 100, randIrt: Number(m[4]) / 100,
				easyBeta: Number(m[5]) / 100, easyOff: Number(m[6]) / 100, easyIrt: Number(m[7]) / 100,
				hardBeta: Number(m[8]) / 100, hardOff: Number(m[9]) / 100, hardIrt: Number(m[10]) / 100,
				textAuc: Number(m[11]),
			};
		}
	}
	if (calClean.bins.length === 0 || calSilent.bins.length === 0 || labs.length === 0 || !meanRow) {
		throw new Error("Could not parse native Zig r3.5 calibration / 12-lab output:\n" + r.stdout);
	}
	return { passAuc, sfAuc, armPassAuc, armSfAuc, headEce, splitSilent, calClean, calSilent, lolo: { labs, mean: meanRow } };
}

function dedupEnvelope(pts) {
	const sorted = pts.slice().sort((a, b) => a.avgCost - b.avgCost);
	const out = [];
	for (const pt of sorted) {
		if (out.length === 0 || pt.passRate > out[out.length - 1].passRate + 0.001) out.push(pt);
	}
	return out;
}

// Out-of-fold BEST FIXED CASCADE baseline (no per-task routing): returns mean AND per-task vectors for exact paired bootstrap!
function oofFixedCascade(completeIds, mat, pool, foldOf, lambda) {
	let pass = 0, cost = 0, s1 = 0, esc = 0;
	const passVec = new Float64Array(completeIds.length);
	const costVec = new Float64Array(completeIds.length);
	const idxMap = new Map(completeIds.map((ti, i) => [ti, i]));
	const pairs = [];
	for (let vf = 0; vf < N_FOLDS; vf++) {
		const train = completeIds.filter((ti) => foldOf(ti) !== vf), test = completeIds.filter((ti) => foldOf(ti) === vf);
		if (test.length === 0) continue;
		let best = null, bestU = -1e9;
		for (const a of pool) for (const b of pool) {
			if (a === b) continue;
			let p = 0, c = 0;
			for (const ti of train) { const x = mat.get(ti).get(a), y = mat.get(ti).get(b); p += x.pass + (1 - x.pass) * y.pass; c += x.cost + (1 - x.pass) * y.cost; }
			const u = p / train.length - lambda * (c / train.length);
			if (u > bestU) { bestU = u; best = [a, b]; }
		}
		pairs.push(best);
		for (const ti of test) {
			const x = mat.get(ti).get(best[0]), y = mat.get(ti).get(best[1]);
			const tp = x.pass + (1 - x.pass) * y.pass;
			const tc = x.cost + (1 - x.pass) * y.cost;
			const k = idxMap.get(ti);
			passVec[k] = tp; costVec[k] = tc;
			pass += tp; cost += tc; s1 += x.pass; esc += 1 - x.pass;
		}
	}
	const n = completeIds.length;
	return { passRate: pass / n, avgCost: cost / n, stage1PassRate: s1 / n, escalatedRate: esc / n, pairs, passVec, costVec };
}

const VERIFIER_NOTE = "Assumes tests/CI catch Stage-1 failure (100% verifier recall; see model card for 90%/80%/70% recall sensitivity: -0.5 to -1.3 pts per 10% drop).";

// ── Chart 1: 2026 Frontier Pool (SWE-rebench Python, real provider USD bills, ZERO LEAKAGE!) ─
function renderRebenchParetoSvg(pareto) {
	const W = 960;
	const H = 626;
	const padL = 74;
	const padR = 34;
	const padT = 176;
	const padB = 96;
	const plotW = W - padL - padR;
	const plotH = H - padT - padB;

	const maxCost = 3.65;
	const minPass = 0.36;
	const maxPass = 0.72;
	const xAt = (c) => padL + (Math.min(maxCost, Math.max(0, c)) / maxCost) * plotW;
	const yAt = (p) => padT + (1 - (Math.min(maxPass, Math.max(minPass, p)) - minPass) / (maxPass - minPass)) * plotH;

	const bestSingle = pareto.bestSingle;
	const bestPass2Cost = bestSingle.pass2Cost; // exact realized E[cost_1 + (1 - y_1)*cost_2] from runs!
	const saverCasc = pareto.saverCascade;
	const peakCasc = pareto.peakCascade;
	const costMult = bestSingle.avgCost / saverCasc.avgCost;
	const costSavePct = ((bestSingle.avgCost - saverCasc.avgCost) / bestSingle.avgCost) * 100;
	const peakGainP2 = (peakCasc.passRate - bestSingle.pass2) * 100;
	const peakSaveVsP2 = ((bestPass2Cost - peakCasc.avgCost) / bestPass2Cost) * 100;
	const s1PassPct = Math.round(saverCasc.stage1PassRate * 100);
	const escPct = Math.round(saverCasc.escalatedRate * 100);
	const s2GainPts = ((saverCasc.passRate - saverCasc.stage1PassRate) * 100).toFixed(1);
	const yCeiling = yAt(bestSingle.passRate);

	const grid = [];
	for (let c = 0; c <= 3.501; c += 0.5) {
		const x = xAt(c);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#eef2f6"/>`,
			`<text x="${x.toFixed(1)}" y="${padT + plotH + 20}" text-anchor="middle" font-size="11.5" fill="#64748b">$${c.toFixed(2)}</text>`,
		);
	}
	for (let p = 0.40; p <= 0.721; p += 0.05) {
		const y = yAt(p);
		grid.push(
			`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="#eef2f6"/>`,
			`<text x="${padL - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#64748b">${Math.round(p * 100)}%</text>`,
		);
	}

	const directPts = pareto.directCurve.map((pt) => `${xAt(pt.avgCost).toFixed(1)},${yAt(pt.passRate).toFixed(1)}`).join(" ");
	const cascPts = pareto.cascadeCurve.map((pt) => `${xAt(pt.avgCost).toFixed(1)},${yAt(pt.passRate).toFixed(1)}`).join(" ");
	const abovePts = pareto.cascadeCurve.filter((pt) => pt.passRate >= bestSingle.passRate - 0.002);
	const cascArea = abovePts.length >= 2
		? [
			`${xAt(abovePts[0].avgCost).toFixed(1)},${yCeiling.toFixed(1)}`,
			...abovePts.map((pt) => `${xAt(pt.avgCost).toFixed(1)},${Math.min(yCeiling, yAt(pt.passRate)).toFixed(1)}`),
			`${xAt(abovePts[abovePts.length - 1].avgCost).toFixed(1)},${yCeiling.toFixed(1)}`,
		].join(" ")
		: "";

	const placements = {
		"gpt-5.5@xhigh":          [10, 4, "start", "GPT-5.5 xhigh"],
		"gpt-5.5@medium":         [-10, 4, "end", "GPT-5.5 med"],
		"claude-opus-4.8@xhigh":  [10, 4, "start", "Opus 4.8 xhigh"],
		"gpt-5.4@medium":         [-10, 4, "end", "GPT-5.4 med"],
		"claude-opus-4.7":        [10, 4, "start", "Opus 4.7"],
		"claude-opus-4.8":        [10, 4, "start", "Opus 4.8"],
		"claude-sonnet-4.6":      [10, 15, "start", "Sonnet 4.6"],
		"gemini-3.1-pro-preview": [10, -11, "start", "Gemini 3.1 Pro"],
		"glm-5.1":                [10, 6, "start", "GLM-5.1"],
		"gemini-3.5-flash":       [10, 12, "start", "Gemini 3.5 Flash"],
		"claude-opus-4.6":        [10, 4, "start", "Opus 4.6"],
		"kimi-k2.6":              [10, 14, "start", "Kimi K2.6"],
		"minimax-m3":             [10, 4, "start", "MiniMax M3"],
		"glm-4.7":                [10, 4, "start", "GLM-4.7"],
		"qwen3.5-397b-a17b":      [10, 4, "start", "Qwen3.5-397B"],
	};
	const highlight = new Set(["gpt-5.5@xhigh", "claude-opus-4.8@xhigh", "gpt-5.4@medium", "gemini-3.1-pro-preview", "claude-opus-4.6"]);

	const modelDots = pareto.models
		.filter((m) => m.avgCost <= maxCost && m.passRate >= minPass && placements[m.model])
		.map((m) => {
			const cx = xAt(m.avgCost), cy = yAt(m.passRate);
			const [dx, dy, anchor, pretty] = placements[m.model];
			const hi = highlight.has(m.model);
			return [
				`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${hi ? 5.5 : 4.2}" fill="${hi ? "#334155" : "#94a3b8"}" stroke="#ffffff" stroke-width="1.4"/>`,
				`<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}" font-size="${hi ? 11 : 10}" font-weight="${hi ? 700 : 400}" fill="${hi ? "#0f172a" : "#64748b"}">${escXml(pretty)} (${(100 * m.passRate).toFixed(1)}%)</text>`,
			].join("");
		});

	const sx = xAt(saverCasc.avgCost), sy = yAt(saverCasc.passRate);
	const px = xAt(peakCasc.avgCost), py = yAt(peakCasc.passRate);
	const gx = xAt(bestSingle.avgCost), gy = yAt(bestSingle.passRate);
	const p2x = xAt(bestPass2Cost), p2y = yAt(bestSingle.pass2);
	const fx = xAt(pareto.fixedOof.avgCost), fy = yAt(pareto.fixedOof.passRate);
	const fixedGapPts = (saverCasc.passRate - pareto.fixedOof.passRate) * 100;
	const fixedCostDiff = saverCasc.avgCost - pareto.fixedOof.avgCost;
	const costDiffLabel = `${fixedCostDiff >= 0 ? "+" : "-"}$${Math.abs(fixedCostDiff).toFixed(3)}/task`;
	const sigPhrase = pareto.saverVsFixedP < 0.05 ? "statistically significant" : "within noise";

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<defs>`,
		`  <linearGradient id="beyondGrad1" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#10b981" stop-opacity="0.14"/><stop offset="100%" stop-color="#10b981" stop-opacity="0.03"/></linearGradient>`,
		`  <marker id="arrowGreen1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#059669"/></marker>`,
		`  <marker id="arrowSlate1" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b"/></marker>`,
		`</defs>`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="18.8" font-weight="800" fill="#0f172a">2026 Frontier Models: Verified Cross-Lab Cascading Beats GPT-5.5 xhigh at ${costMult.toFixed(1)}x Lower Cost</text>`,
		`<text x="28" y="55" font-size="12.2" fill="#475569">SWE-rebench Python, n=${pareto.nTasks} unseen tasks (5-fold unseen-repo CV), 17 models, real USD bills. CDE-Cortex-1 picks AIs (it does not write code).</text>`,
		// Compact 1-row plain-English workflow strip
		`<rect x="28" y="68" width="898" height="44" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>`,
		`<rect x="38" y="76" width="88" height="28" rx="6" fill="#ffffff" stroke="#cbd5e1"/>`,
		`<text x="82" y="94" text-anchor="middle" font-size="10.8" font-weight="700" fill="#334155">Coding Task</text>`,
		`<line x1="128" y1="90" x2="144" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arrowSlate1)"/>`,
		`<rect x="148" y="76" width="232" height="28" rx="6" fill="#ecfdf5" stroke="#34d399"/>`,
		`<text x="264" y="94" text-anchor="middle" font-size="10.6" font-weight="800" fill="#065f46">CDE-Cortex-1 (11 KB WASM + 180 KB)</text>`,
		`<line x1="382" y1="90" x2="398" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arrowSlate1)"/>`,
		`<rect x="402" y="76" width="196" height="28" rx="6" fill="#eff6ff" stroke="#93c5fd"/>`,
		`<text x="500" y="94" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1e40af">Try 1: Cheap AI (${s1PassPct}% solved)</text>`,
		`<line x1="600" y1="90" x2="674" y2="90" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 2" marker-end="url(#arrowSlate1)"/>`,
		`<text x="637" y="84" text-anchor="middle" font-size="9.4" font-weight="600" fill="#64748b">if failed (${escPct}%)</text>`,
		`<rect x="678" y="76" width="238" height="28" rx="6" fill="#fef3c7" stroke="#fbbf24"/>`,
		`<text x="797" y="94" text-anchor="middle" font-size="10.8" font-weight="700" fill="#92400e">Try 2: Stronger AI, other lab (+${s2GainPts} pts)</text>`,
		// Plain-English legend
		`<circle cx="38" cy="142" r="5" fill="#475569"/>`,
		`<text x="49" y="146" font-size="11" fill="#334155">1 fixed AI (1 try)</text>`,
		`<polygon points="156,136 162,142 156,148 150,142" fill="#d97706"/>`,
		`<text x="168" y="146" font-size="11" fill="#92400e">GPT-5.5 xhigh (2 tries)</text>`,
		`<line x1="306" y1="142" x2="328" y2="142" stroke="#2563eb" stroke-width="2.5" stroke-dasharray="4 2"/>`,
		`<text x="334" y="146" font-size="11" fill="#1d4ed8">CDE-Cortex-1: 1 AI only</text>`,
		`<line x1="478" y1="142" x2="502" y2="142" stroke="#059669" stroke-width="3.5"/>`,
		`<text x="508" y="146" font-size="11" font-weight="700" fill="#047857">CDE-Cortex-1: cheap AI + fallback</text>`,
		`<rect x="712" y="137" width="10" height="10" fill="#7c3aed" transform="rotate(45 717 142)"/>`,
		`<text x="732" y="146" font-size="11" font-weight="700" fill="#6d28d9">Best fixed cascade (out-of-fold)</text>`,
		// Plot area
		`<rect x="${padL}" y="${padT}" width="${plotW}" height="${(yCeiling - padT).toFixed(1)}" fill="url(#beyondGrad1)"/>`,
		...grid,
		`<line x1="${padL}" y1="${yCeiling.toFixed(1)}" x2="${padL + plotW}" y2="${yCeiling.toFixed(1)}" stroke="#059669" stroke-dasharray="6 5" stroke-width="1.4" stroke-opacity="0.7"/>`,
		`<text x="${padL + 8}" y="${padT + 15}" text-anchor="start" font-size="10.5" font-weight="700" fill="#047857">Above every single AI (&gt;${(100 * bestSingle.passRate).toFixed(1)}% GPT-5.5 xhigh)</text>`,
		`<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="1.2"/>`,
		`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="1.2"/>`,
		cascArea ? `<polygon points="${cascArea}" fill="#10b981" fill-opacity="0.16"/>` : "",
		`<polyline fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="5 3" points="${directPts}"/>`,
		`<polyline fill="none" stroke="#059669" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" points="${cascPts}"/>`,
		...modelDots,
		// GPT-5.5 xhigh (2 tries) diamond marker — exact realized conditional cost
		`<polygon points="${p2x.toFixed(1)},${(p2y - 7).toFixed(1)} ${(p2x + 7).toFixed(1)},${p2y.toFixed(1)} ${p2x.toFixed(1)},${(p2y + 7).toFixed(1)} ${(p2x - 7).toFixed(1)},${p2y.toFixed(1)}" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>`,
		`<text x="${(p2x - 10).toFixed(1)}" y="${(p2y + 18).toFixed(1)}" text-anchor="end" font-size="10.5" font-weight="700" fill="#92400e">GPT-5.5 xhigh, 2 tries (${(100 * bestSingle.pass2).toFixed(1)}% @ $${bestPass2Cost.toFixed(2)})</text>`,
		...pareto.directCurve.map((pt) => `<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="3.8" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>`),
		...pareto.cascadeCurve.map((pt) => `<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="4.8" fill="#059669" stroke="#ffffff" stroke-width="1.4"/>`),
		// Cost-saver milestone highlight
		`<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="10.5" fill="#10b981" fill-opacity="0.22"/>`,
		`<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="6" fill="#059669" stroke="#ffffff" stroke-width="2"/>`,
		`<rect x="${Math.max(padL + 6, sx - 236).toFixed(1)}" y="${(sy - 46).toFixed(1)}" width="182" height="38" rx="7" fill="#ffffff" stroke="#10b981" stroke-width="1.3"/>`,
		`<text x="${(Math.max(padL + 6, sx - 236) + 91).toFixed(1)}" y="${(sy - 30).toFixed(1)}" text-anchor="middle" font-size="11.3" font-weight="800" fill="#065f46">${(100 * saverCasc.passRate).toFixed(1)}% @ $${saverCasc.avgCost.toFixed(2)}/task</text>`,
		`<text x="${(Math.max(padL + 6, sx - 236) + 91).toFixed(1)}" y="${(sy - 16).toFixed(1)}" text-anchor="middle" font-size="10.1" fill="#047857">-${costSavePct.toFixed(0)}% cost vs GPT-5.5 xhigh</text>`,
		`<line x1="${(Math.max(padL + 6, sx - 236) + 182).toFixed(1)}" y1="${(sy - 18).toFixed(1)}" x2="${(sx - 8).toFixed(1)}" y2="${(sy - 4).toFixed(1)}" stroke="#059669" stroke-width="1.4"/>`,
		// Peak milestone highlight (placed with generous gap to the right of Saver box)
		`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="11.5" fill="#10b981" fill-opacity="0.24"/>`,
		`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="6.5" fill="#059669" stroke="#ffffff" stroke-width="2"/>`,
		`<rect x="${(px - 222).toFixed(1)}" y="${(py - 46).toFixed(1)}" width="214" height="38" rx="8" fill="#ffffff" stroke="#059669" stroke-width="1.5"/>`,
		`<text x="${(px - 115).toFixed(1)}" y="${(py - 30).toFixed(1)}" text-anchor="middle" font-size="11.2" font-weight="800" fill="#065f46">Max Accuracy: ${(100 * peakCasc.passRate).toFixed(1)}% @ $${peakCasc.avgCost.toFixed(2)}</text>`,
		`<text x="${(px - 115).toFixed(1)}" y="${(py - 16).toFixed(1)}" text-anchor="middle" font-size="9.8" fill="#047857">${peakGainP2 >= 0 ? "+" : ""}${peakGainP2.toFixed(1)} pts &amp; -${peakSaveVsP2.toFixed(0)}% cost vs GPT-5.5 (2 tries)</text>`,
		`<line x1="${(px - 12).toFixed(1)}" y1="${(py - 10).toFixed(1)}" x2="${(px - 5).toFixed(1)}" y2="${(py - 4).toFixed(1)}" stroke="#059669" stroke-width="1.4"/>`,
		// Out-of-fold best FIXED cascade (train-selected pair per fold, no per-task routing)
		`<rect x="${(fx - 7).toFixed(1)}" y="${(fy - 7).toFixed(1)}" width="14" height="14" fill="#7c3aed" stroke="#ffffff" stroke-width="1.6" transform="rotate(45 ${fx.toFixed(1)} ${fy.toFixed(1)})"/>`,
		`<text x="${(fx + 14).toFixed(1)}" y="${(fy + 5).toFixed(1)}" text-anchor="start" font-size="10.4" font-weight="800" fill="#6d28d9" stroke="#ffffff" stroke-width="3.5" paint-order="stroke">Best fixed cascade (OOF): ${(100 * pareto.fixedOof.passRate).toFixed(1)}% @ $${pareto.fixedOof.avgCost.toFixed(2)}</text>`,
		// Dashed improvement arrow from GPT-5.5 xhigh -> Saver
		`<path d="M ${(gx - 8).toFixed(1)} ${(gy - 6).toFixed(1)} Q ${((gx + sx) / 2).toFixed(1)} ${(sy - 8).toFixed(1)} ${(sx + 14).toFixed(1)} ${(sy + 2).toFixed(1)}" fill="none" stroke="#059669" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arrowGreen1)"/>`,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 50}" text-anchor="middle" font-size="12.2" font-weight="600" fill="#334155">Average Cost per Task Across Executed AIs (Real Provider USD Bills, lower is better)</text>`,
		`<text x="20" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="12.2" font-weight="600" fill="#334155" transform="rotate(-90 20 ${(padT + plotH / 2).toFixed(1)})">Tasks Solved (%, higher is better)</text>`,
		`<text x="28" y="${H - 32}" font-size="9.7" fill="#64748b">Cross-lab cascading drives most of the gain over single AIs. Versus OOF best fixed cascade (${(100 * pareto.fixedOof.passRate).toFixed(1)}% @ $${pareto.fixedOof.avgCost.toFixed(3)}), CDE-Cortex-1 saver point is ${fixedGapPts >= 0 ? "+" : ""}${fixedGapPts.toFixed(1)} pts</text>`,
		`<text x="28" y="${H - 19}" font-size="9.7" fill="#64748b">at ${costDiffLabel} (${sigPhrase}, paired bootstrap p=${pareto.saverVsFixedP.toFixed(3)}; identical to Arm-Only on this Python pool). GPT-5.5 (2 tries) cost uses exact conditional run bills.</text>`,
		`<text x="28" y="${H - 6}" font-size="9.7" font-weight="700" fill="#92400e">${VERIFIER_NOTE}</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 2: 10+ Languages SWE-bench (n=794, real USD bills, ZERO LEAKAGE!) ────
function renderSweBenchMultiSvg(sb) {
	const W = 960;
	const H = 596;
	const padL = 74;
	const padR = 36;
	const padT = 132;
	const padB = 94;
	const plotW = W - padL - padR;
	const plotH = H - padT - padB;

	const maxCost = 0.85;
	const minPass = 0.48;
	const maxPass = 0.84;
	const xAt = (c) => padL + (Math.min(maxCost, Math.max(0, c)) / maxCost) * plotW;
	const yAt = (p) => padT + (1 - (Math.min(maxPass, Math.max(minPass, p)) - minPass) / (maxPass - minPass)) * plotH;

	const bestSingle = sb.bestSingle;
	const opus46 = sb.models.find((m) => m.model === "claude-4-6-opus") || sb.models[2];
	const bestDirect = sb.bestDirect;
	const peakCasc = sb.peakCascade;
	const directMultOpus = opus46.avgCost / bestDirect.avgCost;
	const directSaveFlash = ((bestSingle.avgCost - bestDirect.avgCost) / bestSingle.avgCost) * 100;
	const peakGain = (peakCasc.passRate - bestSingle.passRate) * 100;
	const yCeiling = yAt(bestSingle.passRate);
	const fixedPt = sb.fixedOof;
	const fxs = xAt(fixedPt.avgCost), fys = yAt(fixedPt.passRate);

	const grid = [];
	for (let c = 0; c <= 0.801; c += 0.1) {
		const x = xAt(c);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#eef2f6"/>`,
			`<text x="${x.toFixed(1)}" y="${padT + plotH + 20}" text-anchor="middle" font-size="11.5" fill="#64748b">$${c.toFixed(2)}</text>`,
		);
	}
	for (let p = 0.50; p <= 0.851; p += 0.05) {
		const y = yAt(p);
		grid.push(
			`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="#eef2f6"/>`,
			`<text x="${padL - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#64748b">${Math.round(p * 100)}%</text>`,
		);
	}

	const toPoly = (arr) => arr.map((pt) => `${xAt(pt.avgCost).toFixed(1)},${yAt(pt.passRate).toFixed(1)}`).join(" ");
	const armDirectPts = toPoly(sb.armDirectCurve);
	const armCascPts = toPoly(sb.armCascadeCurve);
	const directPts = toPoly(sb.directCurve);
	const cascPts = toPoly(sb.cascadeCurve);

	const placements = {
		"gemini-3-flash":   [10, -8, "start", "Gemini 3 Flash"],
		"claude-4-5-opus":  [-8, 16, "end", "Claude 4.5 Opus"],
		"claude-4-6-opus":  [-10, 4, "end", "Claude 4.6 Opus"],
		"minimax-2-5":      [-8, 16, "start", "MiniMax M2.5"],
		"glm-5":            [10, -6, "start", "GLM-5"],
		"gpt-5-2":          [-10, 4, "end", "GPT-5.2"],
		"kimi-k2-5":        [-10, 4, "end", "Kimi K2.5"],
		"claude-4-5-sonnet":[10, 4, "start", "Claude 4.5 Sonnet"],
		"claude-4-5-haiku": [-10, 4, "end", "Claude 4.5 Haiku"],
		"deepseek-3-2":     [10, 4, "start", "DeepSeek V3.2"],
		"gpt-5-mini":       [10, 4, "start", "GPT-5 Mini"],
	};
	const hiSet = new Set(["gemini-3-flash", "claude-4-6-opus", "claude-4-5-opus", "minimax-2-5", "gpt-5-2"]);

	const modelDots = sb.models
		.filter((m) => placements[m.model])
		.map((m) => {
			const cx = xAt(m.avgCost), cy = yAt(m.passRate);
			const [dx, dy, anchor, pretty] = placements[m.model];
			const hi = hiSet.has(m.model);
			return [
				`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${hi ? 5.5 : 4.2}" fill="${hi ? "#334155" : "#94a3b8"}" stroke="#ffffff" stroke-width="1.4"/>`,
				`<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}" font-size="${hi ? 11 : 10}" font-weight="${hi ? 700 : 400}" fill="${hi ? "#0f172a" : "#64748b"}">${escXml(pretty)} (${(100 * m.passRate).toFixed(1)}%)</text>`,
			].join("");
		});

	const dx1 = xAt(bestDirect.avgCost), dy1 = yAt(bestDirect.passRate);
	const px = xAt(peakCasc.avgCost), py = yAt(peakCasc.passRate);

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<defs>`,
		`  <linearGradient id="beyondGrad2" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#10b981" stop-opacity="0.13"/><stop offset="100%" stop-color="#10b981" stop-opacity="0.02"/></linearGradient>`,
		`</defs>`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="18.6" font-weight="800" fill="#0f172a">10 Languages + Other (SWE-bench): Verified Cross-Lab Routing &amp; Cost Frontier</text>`,
		`<text x="28" y="55" font-size="12.1" fill="#475569">${sb.nTasks} tasks across Python, Rust, C, C++, Java, Go, JS, TS, Ruby, PHP &amp; other (11 models, real USD bills, 5-fold unseen-repo CV)</text>`,
		// Legend row
		`<circle cx="38" cy="84" r="5" fill="#475569"/>`,
		`<text x="49" y="88" font-size="11" fill="#334155">1 fixed AI</text>`,
		`<line x1="118" y1="84" x2="142" y2="84" stroke="#94a3b8" stroke-width="2.2" stroke-dasharray="2 3"/>`,
		`<text x="148" y="88" font-size="11" fill="#64748b">Arm-Only baseline (ignores task features)</text>`,
		`<line x1="388" y1="84" x2="412" y2="84" stroke="#2563eb" stroke-width="2.8" stroke-dasharray="5 3"/>`,
		`<text x="418" y="88" font-size="11" font-weight="700" fill="#1d4ed8">CDE-Cortex-1: 1 AI only</text>`,
		`<line x1="572" y1="84" x2="596" y2="84" stroke="#059669" stroke-width="3.5"/>`,
		`<text x="602" y="88" font-size="11" font-weight="700" fill="#047857">CDE-Cortex-1: cheap AI + fallback</text>`,
		`<rect x="794" y="79" width="10" height="10" fill="#7c3aed" transform="rotate(45 799 84)"/>`,
		`<text x="810" y="88" font-size="11" font-weight="700" fill="#6d28d9">Fixed cascade (OOF)</text>`,
		// Headline summary bar (dynamically computed paired bootstrap p!)
		`<rect x="28" y="99" width="896" height="24" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>`,
		`<text x="476" y="115" text-anchor="middle" font-size="10.7" font-weight="700" fill="#334155">1 AI only (max): ${(100 * bestDirect.passRate).toFixed(1)}% @ $${bestDirect.avgCost.toFixed(2)} (-${directSaveFlash.toFixed(0)}% vs Gemini 3 Flash, ${directMultOpus.toFixed(1)}x cheaper than Opus 4.6)  |  Sweep peak ${(100 * peakCasc.passRate).toFixed(1)}% vs OOF fixed ${(100 * fixedPt.passRate).toFixed(1)}% (p=${sb.peakVsFixedP.toFixed(3)})</text>`,
		// Plot area
		`<rect x="${padL}" y="${padT}" width="${plotW}" height="${(yCeiling - padT).toFixed(1)}" fill="url(#beyondGrad2)"/>`,
		...grid,
		`<line x1="${padL}" y1="${yCeiling.toFixed(1)}" x2="${padL + plotW}" y2="${yCeiling.toFixed(1)}" stroke="#059669" stroke-dasharray="6 5" stroke-width="1.3" stroke-opacity="0.65"/>`,
		`<text x="${padL + plotW - 10}" y="${padT + 16}" text-anchor="end" font-size="10.4" font-weight="700" fill="#047857">Above every single AI (&gt;${(100 * bestSingle.passRate).toFixed(1)}% Gemini 3 Flash)</text>`,
		`<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="1.2"/>`,
		`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="1.2"/>`,
		// Baselines & curves
		`<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="2 3" points="${armDirectPts}"/>`,
		`<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="2 3" points="${armCascPts}"/>`,
		`<polyline fill="none" stroke="#2563eb" stroke-width="2.8" stroke-dasharray="5 3" points="${directPts}"/>`,
		`<polyline fill="none" stroke="#059669" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" points="${cascPts}"/>`,
		...modelDots,
		...sb.directCurve.map((pt) => `<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="4.2" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>`),
		...sb.cascadeCurve.map((pt) => `<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="4.8" fill="#059669" stroke="#ffffff" stroke-width="1.4"/>`),
		// Callout 1: 1-AI-only operating point
		`<circle cx="${dx1.toFixed(1)}" cy="${dy1.toFixed(1)}" r="10" fill="#2563eb" fill-opacity="0.18"/>`,
		`<circle cx="${dx1.toFixed(1)}" cy="${dy1.toFixed(1)}" r="5.8" fill="#2563eb" stroke="#ffffff" stroke-width="2"/>`,
		`<rect x="108" y="346" width="256" height="38" rx="7" fill="#ffffff" stroke="#2563eb" stroke-width="1.4"/>`,
		`<text x="236" y="362" text-anchor="middle" font-size="11.2" font-weight="800" fill="#1e40af">1 AI only: ${(100 * bestDirect.passRate).toFixed(1)}% @ $${bestDirect.avgCost.toFixed(2)}/task</text>`,
		`<text x="236" y="376" text-anchor="middle" font-size="10" fill="#1d4ed8">-${directSaveFlash.toFixed(0)}% cost vs Gemini 3 Flash; ${directMultOpus.toFixed(1)}x cheaper than Opus 4.6</text>`,
		`<line x1="${(dx1 - 1).toFixed(1)}" y1="${(dy1 + 8).toFixed(1)}" x2="236" y2="346" stroke="#2563eb" stroke-width="1.4"/>`,
		// Callout 2: Cascade peak
		`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="11" fill="#10b981" fill-opacity="0.22"/>`,
		`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="6.2" fill="#059669" stroke="#ffffff" stroke-width="2"/>`,
		`<rect x="${(px + 34).toFixed(1)}" y="${(py - 20).toFixed(1)}" width="268" height="38" rx="8" fill="#ffffff" stroke="#059669" stroke-width="1.5"/>`,
		`<text x="${(px + 168).toFixed(1)}" y="${(py - 4).toFixed(1)}" text-anchor="middle" font-size="11.4" font-weight="800" fill="#065f46">With Fallback: ${(100 * peakCasc.passRate).toFixed(1)}% @ $${peakCasc.avgCost.toFixed(2)}/task</text>`,
		`<text x="${(px + 168).toFixed(1)}" y="${(py + 10).toFixed(1)}" text-anchor="middle" font-size="10" fill="#047857">+${peakGain.toFixed(1)} pts over best AI; OOF fixed ${(100 * fixedPt.passRate).toFixed(1)}% @ $${fixedPt.avgCost.toFixed(2)}</text>`,
		`<line x1="${(px + 8).toFixed(1)}" y1="${(py - 1).toFixed(1)}" x2="${(px + 34).toFixed(1)}" y2="${(py - 1).toFixed(1)}" stroke="#059669" stroke-width="1.4"/>`,
		`<rect x="${(fxs - 7).toFixed(1)}" y="${(fys - 7).toFixed(1)}" width="14" height="14" fill="#7c3aed" stroke="#ffffff" stroke-width="1.6" transform="rotate(45 ${fxs.toFixed(1)} ${fys.toFixed(1)})"/>`,
		`<text x="${(fxs + 14).toFixed(1)}" y="${(fys + 27).toFixed(1)}" text-anchor="start" font-size="10.4" font-weight="800" fill="#6d28d9" stroke="#ffffff" stroke-width="3.5" paint-order="stroke">Best fixed cascade (OOF): ${(100 * fixedPt.passRate).toFixed(1)}% @ $${fixedPt.avgCost.toFixed(2)}</text>`,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 50}" text-anchor="middle" font-size="12.2" font-weight="600" fill="#334155">Average Cost per Task Across Executed AIs (Real Provider USD Bills, lower is better)</text>`,
		`<text x="20" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="12.2" font-weight="600" fill="#334155" transform="rotate(-90 20 ${(padT + plotH / 2).toFixed(1)})">Tasks Solved (%, higher is better)</text>`,
		`<text x="28" y="${H - 32}" font-size="9.7" fill="#64748b">Repo-disjoint 5-fold CV: encoder and model profiles retrained on other repos. Gray dotted = Arm-Only router (no task features). Purple = OOF best fixed pair (MiniMax M2.5 → Gemini 3 Flash).</text>`,
		`<text x="28" y="${H - 19}" font-size="9.7" fill="#64748b">At benchmark scale (lambda=0.23), r3.5 ties OOF fixed cascade &amp; Arm-Only at ${(100 * fixedPt.passRate).toFixed(1)}% @ $${fixedPt.avgCost.toFixed(2)}; peak (${(100 * peakCasc.passRate).toFixed(1)}% @ $${peakCasc.avgCost.toFixed(2)}) vs fixed p=${sb.peakVsFixedP.toFixed(3)} (n=${sb.nTasks}).</text>`,
		`<text x="28" y="${H - 6}" font-size="9.7" font-weight="700" fill="#92400e">${VERIFIER_NOTE}</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 3: Nov 2026 Frontier (Longtail-SWE, 13 Languages) ───────────────────
function renderLongtailSvg(lt) {
	const W = 960;
	const rowH = 31;
	const padL = 310;
	const padR = 132;
	const padT = 104;
	const padB = 118;
	const rows = lt.bars;
	const H = padT + rows.length * rowH + padB;
	const plotW = W - padL - padR;

	const minP = 0.65, maxP = 0.93;
	const xAt = (p) => padL + ((Math.min(maxP, Math.max(minP, p)) - minP) / (maxP - minP)) * plotW;

	const grid = [];
	for (let p = 0.65; p <= 0.901; p += 0.05) {
		const x = xAt(p);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT - 8}" x2="${x.toFixed(1)}" y2="${padT + rows.length * rowH + 4}" stroke="#eef2f6"/>`,
			`<text x="${x.toFixed(1)}" y="${padT + rows.length * rowH + 20}" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(p * 100)}%</text>`,
		);
	}

	const xOp1 = xAt(lt.opusPass1);
	const xOp2 = xAt(lt.opusPass2);

	const barEls = rows.map((r, i) => {
		const y = padT + i * rowH + 4;
		const bw = Math.max(4, xAt(r.pass) - padL);
		const fill = r.kind === "cortex_peak" ? "#059669" : r.kind === "cortex_budget" ? "#2563eb" : r.kind === "arm_only" ? "#0ea5e9" : r.kind === "pass2" ? "#f59e0b" : r.kind === "fixed_oof" ? "#6d28d9" : r.kind === "fixed_in" ? "#a78bfa" : "#64748b";
		const bg = r.kind === "cortex_peak" ? "#ecfdf5" : r.kind === "cortex_budget" ? "#eff6ff" : r.kind === "arm_only" ? "#f0f9ff" : r.kind === "fixed_oof" || r.kind === "fixed_in" ? "#f5f3ff" : i % 2 === 1 ? "#f8fafc" : "none";
		const tagBg = r.kind === "cortex_peak" ? "#ecfdf5" : r.kind === "cortex_budget" ? "#eff6ff" : r.kind === "arm_only" ? "#f0f9ff" : r.kind === "fixed_oof" || r.kind === "fixed_in" ? "#f5f3ff" : "#f1f5f9";
		const tagBorder = r.kind === "cortex_peak" ? "#a7f3d0" : r.kind === "cortex_budget" ? "#bfdbfe" : r.kind === "arm_only" ? "#bae6fd" : r.kind === "fixed_oof" || r.kind === "fixed_in" ? "#ddd6fe" : "#cbd5e1";
		const tagCol = r.kind === "cortex_peak" ? "#047857" : r.kind === "cortex_budget" ? "#1d4ed8" : r.kind === "arm_only" ? "#0369a1" : r.kind === "fixed_oof" || r.kind === "fixed_in" ? "#6d28d9" : "#475569";
		const labelCol = r.kind === "cortex_peak" ? "#065f46" : r.kind === "cortex_budget" ? "#1e40af" : r.kind === "arm_only" ? "#0c4a6e" : r.kind === "fixed_oof" || r.kind === "fixed_in" ? "#5b21b6" : "#0f172a";
		const isBold = r.kind === "cortex_peak" || r.kind === "cortex_budget" || r.kind === "arm_only" || r.kind === "fixed_oof";
		return [
			bg !== "none" ? `<rect x="20" y="${(y - 3).toFixed(1)}" width="${W - 40}" height="${rowH - 2}" rx="6" fill="${bg}"/>` : "",
			`<text x="${padL - 12}" y="${(y + 15).toFixed(1)}" text-anchor="end" font-size="${isBold ? 11.2 : 10.7}" font-weight="${isBold ? 800 : 600}" fill="${labelCol}">${escXml(r.label)}</text>`,
			`<rect x="${padL}" y="${(y + 3).toFixed(1)}" width="${bw.toFixed(1)}" height="16" rx="4" fill="${fill}"/>`,
			`<text x="${(padL + bw + 6).toFixed(1)}" y="${(y + 15).toFixed(1)}" font-size="11" font-weight="800" fill="${labelCol}">${(100 * r.pass).toFixed(1)}%</text>`,
			`<rect x="${W - padR + 8}" y="${(y + 1).toFixed(1)}" width="108" height="20" rx="10" fill="${tagBg}" stroke="${tagBorder}"/>`,
			`<text x="${W - padR + 62}" y="${(y + 14.5).toFixed(1)}" text-anchor="middle" font-size="9.6" font-weight="700" fill="${tagCol}">${escXml(r.callsTag)}</text>`,
		].join("");
	});

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="18.6" font-weight="800" fill="#0f172a">Nov 2026 Frontier (13 Languages): Cross-Lab Cascading Beats Opus 5.5 (2 Tries)</text>`,
		`<text x="28" y="55" font-size="12" fill="#475569">5-fold unseen-repo CV (repo-disjoint encoder + arms) on ${lt.nTasks} Longtail-SWE tasks (3 runs each; cost = Opus 5.5 call share, zero price assumptions)</text>`,
		`<rect x="28" y="70" width="12" height="12" rx="3" fill="#059669"/><text x="45" y="80" font-size="10.8" font-weight="700" fill="#047857">CDE-Cortex-1 (OOF)</text>`,
		`<rect x="176" y="70" width="12" height="12" rx="3" fill="#0ea5e9"/><text x="193" y="80" font-size="10.8" font-weight="700" fill="#0369a1">Arm-Only (OOF)</text>`,
		`<rect x="304" y="70" width="12" height="12" rx="3" fill="#2563eb"/><text x="321" y="80" font-size="10.8" font-weight="700" fill="#1d4ed8">Strict Budget (OOF)</text>`,
		`<rect x="454" y="70" width="12" height="12" rx="3" fill="#6d28d9"/><text x="471" y="80" font-size="10.8" font-weight="700" fill="#5b21b6">Fixed Cascade (OOF / in-sample)</text>`,
		`<rect x="668" y="70" width="12" height="12" rx="3" fill="#f59e0b"/><text x="685" y="80" font-size="10.8" fill="#92400e">Opus 5.5 (2 tries)</text>`,
		`<rect x="798" y="70" width="12" height="12" rx="3" fill="#64748b"/><text x="815" y="80" font-size="10.8" fill="#334155">1 fixed AI</text>`,
		...grid,
		`<line x1="${xOp1.toFixed(1)}" y1="${padT - 8}" x2="${xOp1.toFixed(1)}" y2="${padT + rows.length * rowH + 4}" stroke="#64748b" stroke-dasharray="4 4" stroke-width="1.3"/>`,
		`<line x1="${xOp2.toFixed(1)}" y1="${padT - 8}" x2="${xOp2.toFixed(1)}" y2="${padT + rows.length * rowH + 4}" stroke="#d97706" stroke-dasharray="5 3" stroke-width="1.5"/>`,
		...barEls,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 76}" text-anchor="middle" font-size="11.8" font-weight="600" fill="#334155">Tasks Solved Across 13 Languages (%, higher is better; dashed orange = Opus 5.5 with 2 tries)</text>`,
		`<text x="28" y="${H - 55}" font-size="9.6" fill="#64748b">CDE-Cortex-1 r3.5 (${(100 * lt.peak.pass).toFixed(1)}% at ${(100 * lt.peak.opusCalls).toFixed(0)}% Opus) matches Arm-Only (${(100 * lt.armPeak.pass).toFixed(1)}% at ${(100 * lt.armPeak.opusCalls).toFixed(0)}%) and ties GPT-6.1 Sol→Opus (${(100 * lt.rows.sol.pass).toFixed(1)}% at ${(100 * lt.rows.sol.opusCalls).toFixed(0)}%);</text>`,
		`<text x="28" y="${H - 42}" font-size="9.6" fill="#64748b">vs OOF Fixed Cascade (${(100 * lt.fixedOof.passRate).toFixed(1)}% at 0% Opus): +${((lt.peak.pass - lt.fixedOof.passRate) * 100).toFixed(1)} pts (p=${lt.peakVsFixedOofP.toFixed(3)}). GPT-5.6 Luna→Opus (${(100 * lt.rows.luna.pass).toFixed(1)}%) is the best in-sample Opus-fallback pair.</text>`,
		`<text x="28" y="${H - 29}" font-size="9.6" fill="#64748b">Note: "% Opus calls" counts ONLY Opus 5.5 invocations; non-Opus Stage-1 models (e.g., GPT-6.1 Sol) still incur API cost (see model card Tables D &amp; H for token-derived USD).</text>`,
		`<text x="28" y="${H - 16}" font-size="9.6" font-weight="700" fill="#92400e">${VERIFIER_NOTE}</text>`,
		`<text x="28" y="${H - 4}" font-size="9.5" fill="#64748b">n=${lt.nTasks}: ~1 pt gaps are within sampling noise. CDE-Cortex-1's distinct edge over fixed pairs is calibrated pre-run forecasts &amp; 12-task new-lab onboarding.</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 4: Pre-Run Forecast Accuracy (58,040 Runs, Deployed Silent-Flaw & Arm-Only Comparison) ─
function renderCalibrationSvg(calClean, calSilent, sfAuc, passAuc, armPassAuc, armSfAuc, headEce, splitSilent) {
	const tb2Delta = ((splitSilent.mirt.tb2 - splitSilent.arm.tb2) * 100);
	const msbDelta = ((splitSilent.mirt.msb - splitSilent.arm.msb) * 100);
	const rebPyDelta = ((splitSilent.mirt.reb_py26 - splitSilent.arm.reb_py26) * 100);
	const rebMuDelta = ((splitSilent.mirt.reb_mu26 - splitSilent.arm.reb_mu26) * 100);
	const ltDelta = ((splitSilent.mirt.longtail26 - splitSilent.arm.longtail26) * 100);
	const lhtbDelta = ((splitSilent.mirt.lhtb26 - splitSilent.arm.lhtb26) * 100);
	const fmtSgn = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
	const W = 920;
	const H = 508;
	const padT = 104;
	const size = 290;
	const leftX = 84;
	const rightX = 552;

	function renderPanel(ox, title, accent, cal, labelX, labelY, badgeText, noteLine1, noteLine2) {
		const xAt = (p) => ox + p * size;
		const yAt = (p) => padT + (1 - p) * size;
		const els = [];
		const bandPts = [
			`${xAt(0).toFixed(1)},${yAt(0.05).toFixed(1)}`,
			`${xAt(0.95).toFixed(1)},${yAt(1.0).toFixed(1)}`,
			`${xAt(1.0).toFixed(1)},${yAt(1.0).toFixed(1)}`,
			`${xAt(1.0).toFixed(1)},${yAt(0.95).toFixed(1)}`,
			`${xAt(0.05).toFixed(1)},${yAt(0.0).toFixed(1)}`,
			`${xAt(0).toFixed(1)},${yAt(0.0).toFixed(1)}`,
		].join(" ");
		els.push(`<polygon points="${bandPts}" fill="#10b981" fill-opacity="0.11"/>`);

		for (const p of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
			const x = xAt(p), y = yAt(p);
			els.push(
				`<line x1="${ox}" y1="${y.toFixed(1)}" x2="${ox + size}" y2="${y.toFixed(1)}" stroke="#eef2f6"/>`,
				`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + size}" stroke="#eef2f6"/>`,
				`<text x="${ox - 9}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${Math.round(p * 100)}%</text>`,
				`<text x="${x.toFixed(1)}" y="${padT + size + 18}" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(p * 100)}%</text>`,
			);
		}
		els.push(
			`<rect x="${ox}" y="${padT}" width="${size}" height="${size}" fill="none" stroke="#cbd5e1"/>`,
			`<line x1="${xAt(0)}" y1="${yAt(0)}" x2="${xAt(1)}" y2="${yAt(1)}" stroke="#64748b" stroke-dasharray="5 4" stroke-width="1.5"/>`,
			`<text x="${ox}" y="${padT - 12}" font-size="12.6" font-weight="700" fill="#0f172a">${escXml(title)}</text>`,
			`<rect x="${ox + 8}" y="${padT + 8}" width="224" height="24" rx="6" fill="#ffffff" stroke="#cbd5e1"/>`,
			`<text x="${ox + 120}" y="${padT + 24}" text-anchor="middle" font-size="11.1" font-weight="700" fill="${accent}">${escXml(badgeText)}</text>`,
			`<text x="${ox + 10}" y="${padT + 46}" font-size="9.9" font-weight="600" fill="#047857">${escXml(noteLine1)}</text>`,
			`<text x="${ox + 10}" y="${padT + 60}" font-size="9.7" fill="#64748b">${escXml(noteLine2)}</text>`,
			`<text x="${ox + size - 8}" y="${padT + size - 8}" text-anchor="end" font-size="10" fill="#64748b">${cal.n.toLocaleString("en-US")} runs (${cal.bins.length} bins)</text>`,
		);
		const poly = cal.bins.map((b) => `${xAt(b.meanPred).toFixed(1)},${yAt(b.obsRate).toFixed(1)}`).join(" ");
		els.push(`<polyline fill="none" stroke="${accent}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" points="${poly}"/>`);
		for (const b of cal.bins) {
			els.push(`<circle cx="${xAt(b.meanPred).toFixed(1)}" cy="${yAt(b.obsRate).toFixed(1)}" r="4.8" fill="${accent}" stroke="#ffffff" stroke-width="1.4"/>`);
		}
		els.push(
			`<text x="${(ox + size / 2).toFixed(1)}" y="${padT + size + 42}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">${escXml(labelX)}</text>`,
			`<text x="${ox - 48}" y="${(padT + size / 2).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 ${ox - 48} ${(padT + size / 2).toFixed(1)})">${escXml(labelY)}</text>`,
		);
		return els;
	}

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="18.8" font-weight="800" fill="#0f172a">Before Calling Any AI, CDE-Cortex-1 Forecasts Success &amp; Silent-Bug Risk</text>`,
		`<text x="28" y="55" font-size="12" fill="#475569">Pre-run forecast accuracy across 114 model configs &amp; 6 public benchmarks through Dec 2026 (unseen repos only; dashed = perfect calibration)</text>`,
		...renderPanel(
			leftX,
			"1. Predicting Whether an AI Will Solve the Task",
			"#2563eb",
			calClean,
			"CDE-Cortex-1 Predicted Solve Chance (%)",
			"Actual AI Solve Rate (%)",
			`ECE: ${(headEce.clean * 100).toFixed(1)}% | ROC-AUC: ${passAuc.toFixed(3)}`,
			`vs Arm-Only: ECE ${(headEce.armClean * 100).toFixed(1)}% | AUC ${armPassAuc.toFixed(3)}`,
			"Green band = within ±5% of reality",
		),
		...renderPanel(
			rightX,
			"2. Spotting Silent Wrong Patches (Deployed, No Suite ID)",
			"#dc2626",
			calSilent,
			"Predicted Chance a Failure Is a Silent Bug (%)",
			"Actual Silent-Bug Rate When Failing (%)",
			`ECE: ${(headEce.silent * 100).toFixed(1)}% | ROC-AUC: ${sfAuc.toFixed(3)}`,
			`vs Arm-Only: ECE ${(headEce.armSilent * 100).toFixed(1)}% | AUC ${armSfAuc.toFixed(3)}`,
			"Proxy label: finished w/o crash, failed tests",
		),
		`<text x="28" y="${H - 42}" font-size="9.7" fill="#64748b">How to read: when CDE-Cortex-1 predicts a 60% solve chance before running an AI, the AI solves ~60% of those tasks in reality (green band = ±5%).</text>`,
		`<text x="28" y="${H - 28}" font-size="9.7" fill="#64748b">ECE = Expected Calibration Error (lower is better); ROC-AUC = ranking quality (0.5 = chance). Curves plot ${calClean.bins.length} / ${calSilent.bins.length} equal-count bins (q-ECE ${(calClean.ece * 100).toFixed(1)}% / ${(calSilent.ece * 100).toFixed(1)}%).</text>`,
		`<text x="28" y="${H - 14}" font-size="9.2" fill="#64748b">Deployed silent-flaw (no suite ID, proxy label) matches Arm-Only overall; per-suite AUC vs Arm-Only: TB2 ${fmtSgn(tb2Delta)}, LHTB ${fmtSgn(lhtbDelta)}, Rebench-Py ${fmtSgn(rebPyDelta)}, Rebench-Mu ${fmtSgn(rebMuDelta)}, Longtail ${fmtSgn(ltDelta)}, MSB ${fmtSgn(msbDelta)} pts.</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 5: 12-Lab Calibration-Bank Onboarding vs Simple Beta(1,1) Average ───
function renderLoloOnboardingSvg(lolo) {
	const W = 960;
	const rowH = 29;
	const labTextX = 180;
	const leftX = 194;
	const leftW = 310;
	const rightX = 556;
	const rightW = 310;
	const padT = 114;
	const padB = 82;

	const sorted = lolo.labs.slice().sort((a, b) => b.easyBeta - a.easyBeta);
	const totalArms = sorted.reduce((s, r) => s + r.arms, 0);
	const rows = [
		...sorted.map((r) => ({ ...r, isMean: false })),
		{ lab: "12-Lab Mean", arms: totalArms, ...lolo.mean, isMean: true },
	];
	const H = padT + rows.length * rowH + padB;
	const maxL = 0.50;
	const maxR = 0.62;
	const xL = (e) => leftX + (Math.min(maxL, Math.max(0, e)) / maxL) * leftW;
	const xR = (e) => rightX + (Math.min(maxR, Math.max(0, e)) / maxR) * rightW;

	const prettyLab = {
		anthropic: "Anthropic", bytedance: "ByteDance", deepseek: "DeepSeek", google: "Google",
		meta: "Meta", minimax: "MiniMax", moonshot: "Moonshot", openai: "OpenAI",
		qwen: "Qwen", xai: "xAI (Grok)", xiaomi: "Xiaomi", zhipu: "Zhipu",
	};

	const grid = [];
	const botY = padT + rows.length * rowH + 6;
	for (let e = 0; e <= 0.501; e += 0.10) {
		const x = xL(e);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT - 6}" x2="${x.toFixed(1)}" y2="${botY}" stroke="#eef2f6"/>`,
			`<text x="${x.toFixed(1)}" y="${botY + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">${Math.round(e * 100)}%</text>`,
		);
	}
	for (let e = 0; e <= 0.601; e += 0.15) {
		const x = xR(e);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT - 6}" x2="${x.toFixed(1)}" y2="${botY}" stroke="#eef2f6"/>`,
			`<text x="${x.toFixed(1)}" y="${botY + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">${Math.round(e * 100)}%</text>`,
		);
	}

	const rowEls = [];
	let randWinsOff = 0, easyWinsOff = 0, hardWinsOff = 0;
	for (const r of sorted) {
		if (r.randIrt < r.randOff) randWinsOff++;
		if (r.easyIrt < r.easyOff) easyWinsOff++;
		if (r.hardIrt < r.hardOff) hardWinsOff++;
	}

	for (let i = 0; i < rows.length; i++) {
		const r = rows[i];
		const y = padT + i * rowH + rowH * 0.5 + (r.isMean ? 7 : 0);
		const name = r.isMean ? `${r.lab} (${totalArms} models)` : `${prettyLab[r.lab] || r.lab} (${r.arms})`;

		if (r.isMean) {
			rowEls.push(
				`<line x1="24" y1="${(y - rowH * 0.52).toFixed(1)}" x2="${W - 24}" y2="${(y - rowH * 0.52).toFixed(1)}" stroke="#cbd5e1" stroke-width="1.2"/>`,
				`<rect x="20" y="${(y - 12.5).toFixed(1)}" width="${W - 40}" height="25" rx="6" fill="#eff6ff"/>`,
			);
		} else if (i % 2 === 1) {
			rowEls.push(`<rect x="20" y="${(y - 12.5).toFixed(1)}" width="${W - 40}" height="25" fill="#f8fafc"/>`);
		}

		// Left panel: Random 12 probes (K=0 gray dot, Beta(1,1) orange diamond, 2-line Logit Offset purple square, 1D IRT blue dot)
		const lx0 = xL(r.err0), lxB = xL(r.randBeta), lxO = xL(r.randOff), lxI = xL(r.randIrt);
		// Right panel: Shifted Easy-12 probes (Beta(1,1) orange diamond -> Logit Offset purple square -> 1D IRT blue dot)
		const rxB = xR(r.easyBeta), rxO = xR(r.easyOff), rxI = xR(r.easyIrt);
		const easyDrop = (r.easyBeta - r.easyIrt) * 100;

		rowEls.push(
			`<text x="${labTextX}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="${r.isMean ? 11.4 : 10.9}" font-weight="${r.isMean ? 800 : 600}" fill="${r.isMean ? "#1e3a8a" : "#0f172a"}">${escXml(name)}</text>`,
			// Left panel line & markers
			`<line x1="${Math.min(lx0, lxI).toFixed(1)}" y1="${y.toFixed(1)}" x2="${Math.max(lx0, lxI).toFixed(1)}" y2="${y.toFixed(1)}" stroke="#cbd5e1" stroke-width="${r.isMean ? 2.4 : 1.6}"/>`,
			`<circle cx="${lx0.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.isMean ? 4.6 : 3.6}" fill="#94a3b8" stroke="#ffffff" stroke-width="1"/>`,
			`<rect x="${(lxB - 4).toFixed(1)}" y="${(y - 4).toFixed(1)}" width="8" height="8" fill="#f59e0b" stroke="#ffffff" stroke-width="1" transform="rotate(45 ${lxB.toFixed(1)} ${y.toFixed(1)})"/>`,
			`<rect x="${(lxO - 3.8).toFixed(1)}" y="${(y - 3.8).toFixed(1)}" width="7.6" height="7.6" rx="1.2" fill="#7c3aed" stroke="#ffffff" stroke-width="1"/>`,
			`<circle cx="${lxI.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.isMean ? 5.6 : 4.5}" fill="${r.isMean ? "#1d4ed8" : "#2563eb"}" stroke="#ffffff" stroke-width="1.3"/>`,
			`<text x="${(leftX + leftW + 8).toFixed(1)}" y="${(y + 3.8).toFixed(1)}" font-size="9.6" font-weight="${r.isMean ? 800 : 600}" fill="${r.isMean ? "#1e3a8a" : "#475569"}">${(100 * r.randIrt).toFixed(1)}%</text>`,
			// Right panel arrow & markers
			`<line x1="${(rxB - 5).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(rxI + 7).toFixed(1)}" y2="${y.toFixed(1)}" stroke="${r.isMean ? "#1d4ed8" : "#3b82f6"}" stroke-width="${r.isMean ? 3.0 : 2.1}" marker-end="url(#arrowBlue5)"/>`,
			`<rect x="${(rxB - 4.4).toFixed(1)}" y="${(y - 4.4).toFixed(1)}" width="8.8" height="8.8" fill="#f59e0b" stroke="#ffffff" stroke-width="1.1" transform="rotate(45 ${rxB.toFixed(1)} ${y.toFixed(1)})"/>`,
			`<rect x="${(rxO - 4.0).toFixed(1)}" y="${(y - 4.0).toFixed(1)}" width="8.0" height="8.0" rx="1.2" fill="#7c3aed" stroke="#ffffff" stroke-width="1"/>`,
			`<circle cx="${rxI.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.isMean ? 5.8 : 4.6}" fill="${r.isMean ? "#1d4ed8" : "#2563eb"}" stroke="#ffffff" stroke-width="1.3"/>`,
			`<rect x="${W - 84}" y="${(y - 9.5).toFixed(1)}" width="62" height="19" rx="9.5" fill="#ecfdf5" stroke="#a7f3d0"/>`,
			`<text x="${W - 53}" y="${(y + 3.5).toFixed(1)}" text-anchor="middle" font-size="9.6" font-weight="800" fill="#047857">-${easyDrop.toFixed(0)} pts</text>`,
		);
	}

	const easyPctCut = ((lolo.mean.easyBeta - lolo.mean.easyIrt) / lolo.mean.easyBeta) * 100;
	const hardOffGain = (lolo.mean.hardOff - lolo.mean.hardIrt) * 100;

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<defs>`,
		`  <marker id="arrowBlue5" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb"/></marker>`,
		`</defs>`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="16.2" font-weight="800" fill="#0f172a">12-Test New-Lab Onboarding: Uncentered Rasch 1D IRT Beats Simple Avg &amp; 2-Line Logit Offset</text>`,
		`<text x="28" y="55" font-size="11.9" fill="#475569">Leave-one-lab-out test (${totalArms} models, 12 labs): each lab hidden from training, calibrated on 12 probes using other-11-lab difficulties</text>`,
		// Legend (all 4 series cleanly spaced)
		`<circle cx="34" cy="76" r="4.3" fill="#94a3b8"/>`,
		`<text x="44" y="80" font-size="10.5" fill="#475569">Before tests (50%): ${(100 * lolo.mean.err0).toFixed(1)}%</text>`,
		`<rect x="196" y="71.5" width="8.6" height="8.6" fill="#f59e0b" transform="rotate(45 200.3 76)"/>`,
		`<text x="211" y="80" font-size="10.5" font-weight="700" fill="#b45309">Beta(1,1) avg: (p+1)/14</text>`,
		`<rect x="356" y="71.8" width="8.4" height="8.4" rx="1.2" fill="#7c3aed"/>`,
		`<text x="370" y="80" font-size="10.5" font-weight="700" fill="#6d28d9">2-line Logit Offset (Off)</text>`,
		`<circle cx="526" cy="76" r="5" fill="#2563eb"/>`,
		`<text x="537" y="80" font-size="10.5" font-weight="700" fill="#1d4ed8">CDE-Cortex-1 1D IRT (Rasch EB, zero retrain)</text>`,
		// Panel titles
		`<text x="${leftX}" y="102" font-size="10.4" font-weight="800" fill="#0f172a">A. Random-12 (Beta ${(100 * lolo.mean.randBeta).toFixed(1)}% | Off ${(100 * lolo.mean.randOff).toFixed(1)}% | IRT ${(100 * lolo.mean.randIrt).toFixed(1)}%; ${randWinsOff}/12 vs Off)</text>`,
		`<text x="${rightX}" y="102" font-size="10.4" font-weight="800" fill="#0f172a">B. Easy-12 Shift (Beta ${(100 * lolo.mean.easyBeta).toFixed(1)}% | Off ${(100 * lolo.mean.easyOff).toFixed(1)}% → IRT ${(100 * lolo.mean.easyIrt).toFixed(1)}%; -${easyPctCut.toFixed(0)}%)</text>`,
		...grid,
		...rowEls,
		`<text x="${(leftX + leftW / 2).toFixed(1)}" y="${H - 44}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Avg Solve-Rate Error on Unseen Repos (%, lower is better)</text>`,
		`<text x="${(rightX + rightW / 2).toFixed(1)}" y="${H - 44}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Avg Solve-Rate Error Under Easy Probe Shift (%, lower is better)</text>`,
		`<text x="28" y="${H - 25}" font-size="9.6" fill="#64748b">Under Hard-12 probe shift: Beta(1,1) ${(100 * lolo.mean.hardBeta).toFixed(1)}% | 2-line Logit Offset (Off) ${(100 * lolo.mean.hardOff).toFixed(1)}% → CDE-Cortex-1 1D IRT ${(100 * lolo.mean.hardIrt).toFixed(1)}% (-${hardOffGain.toFixed(1)} pts vs Off, beats Off on ${hardWinsOff}/12 labs).</text>`,
		`<text x="28" y="${H - 10}" font-size="9.6" fill="#64748b">Repo- and lab-disjoint: probe difficulties come strictly from the other 11 labs on training repos. Scope note: IRT calibrates overall solve rate; brand-new-lab per-task TextAUC is ${lolo.mean.textAuc.toFixed(3)}.</text>`,
		`</svg>\n`,
	].join("\n");
}

function main() {
	const wasm = loadWasm();
	const encoder = JSON.parse(readFileSync(join(packDir, "router-encoder.json"), "utf8"));
	const rSame = encoder.policyDefaults?.cascadeLatentCorrSameLab ?? 0.72;
	const rCross = encoder.policyDefaults?.cascadeLatentCorrCrossLab ?? 0.66;
	const failCostMult = encoder.policyDefaults?.cascadeFailCostMult ?? 1.20;

	const { tasks, arms, obs, foldEnc } = loadAllAndTrainFoldEncoders(wasm);
	const pm = new Float64Array(D + 1);
	const pc = makePriorCov(D, PRIOR_ALPHA_VAR, PRIOR_AXIS_VARS);
	const pmArm = new Float64Array(1);
	const pcArm = makePriorCov(0, PRIOR_ALPHA_VAR, 0);

	// ── 1. SWE-rebench Python 2026 (100% ZERO-LEAKAGE — r3.5 Encoder + Arms OOF!) ────
	const rebIds = tasks.map((t, i) => (t.split === "rebench_py_2026_spring" ? i : -1)).filter((i) => i >= 0);
	const rebSet = new Set(rebIds);
	const rebObs = obs.filter((o) => rebSet.has(o.ti) && arms[o.ai].scaffold === "swelike-py" && o.cost > 0);
	const rebByArm = new Map();
	for (const o of rebObs) { if (!rebByArm.has(o.ai)) rebByArm.set(o.ai, new Set()); rebByArm.get(o.ai).add(o.ti); }
	const rebPool = [...rebByArm.entries()].filter(([, s]) => s.size >= rebIds.length * 0.95).map(([a]) => a);
	const rebMat = new Map(); for (const ti of rebIds) rebMat.set(ti, new Map());
	for (const ai of rebPool) {
		const bt = new Map();
		for (const o of rebObs) { if (o.ai !== ai) continue; if (!bt.has(o.ti)) bt.set(o.ti, []); bt.get(o.ti).push(o); }
		for (const [ti, list] of bt) {
			const pass = list.reduce((s, r) => s + r.y, 0) / list.length;
			const cost = list.reduce((s, r) => s + r.cost, 0) / list.length;
			const f = list.filter((r) => !r.y).length;
			// Exact realized 2-try expected cost accounting for Cov(cost, failure) directly over ordered run pairs (i != j)!
			let c2Sum = 0, c2Cnt = 0;
			for (let i = 0; i < list.length; i++) {
				for (let j = 0; j < list.length; j++) {
					if (i === j) continue;
					c2Sum += list[i].cost + (1 - list[i].y) * list[j].cost;
					c2Cnt++;
				}
			}
			const pass2Cost = c2Cnt > 0 ? c2Sum / c2Cnt : cost * (2 - pass);
			rebMat.get(ti).set(ai, { pass, pass2: 1 - (f * (f - 1)) / (list.length * (list.length - 1)), cost, pass2Cost, runs: list });
		}
	}
	const rebComplete = rebIds.filter((ti) => rebMat.get(ti).size === rebPool.length);
	const rebModels = rebPool.map((ai) => {
		let p1 = 0, p2 = 0, c = 0, c2 = 0;
		for (const ti of rebComplete) { const cell = rebMat.get(ti).get(ai); p1 += cell.pass; p2 += cell.pass2; c += cell.cost; c2 += cell.pass2Cost; }
		return { ai, lab: arms[ai].lab, model: arms[ai].model, passRate: p1 / rebComplete.length, pass2: p2 / rebComplete.length, avgCost: c / rebComplete.length, pass2Cost: c2 / rebComplete.length };
	}).sort((a, b) => b.passRate - a.passRate);

	const rebOof = new Map();
	for (let vf = 0; vf < N_FOLDS; vf++) {
		const enc = foldEnc[vf];
		const posts = new Map(), costs = new Map();
		for (const ai of rebPool) {
			const tr = []; let cS = 0, cN = 0;
			for (const ti of rebComplete) {
				if (tasks[ti].fold === vf) continue;
				const cell = rebMat.get(ti).get(ai);
				for (const r of cell.runs) { tr.push({ phi: enc[ti].phi, difficulty: enc[ti].diff, y: r.y, weight: 1 / cell.runs.length }); cS += r.cost; cN++; }
			}
			posts.set(ai, fitArmMapBatch(tr, pm, pc));
			costs.set(ai, cS / cN);
		}
		for (const ti of rebComplete) {
			if (tasks[ti].fold !== vf) continue;
			rebOof.set(ti, rebPool.map((ai) => ({
				ai, lab: arms[ai].lab,
				pPred: scoreArmLocal(enc[ti].phi, enc[ti].diff, posts.get(ai).mean, posts.get(ai).cov).pPred,
				estCost: costs.get(ai),
				cell: rebMat.get(ti).get(ai),
			})));
		}
	}
	function evalCostPool(completeIds, scoresMap, lambdaCost, allowCascade) {
		let pass = 0, cost = 0, s1Pass = 0, esc = 0;
		const passVec = new Float64Array(completeIds.length);
		const costVec = new Float64Array(completeIds.length);
		for (let idx = 0; idx < completeIds.length; idx++) {
			const ti = completeIds[idx];
			const sc = scoresMap.get(ti);
			let bestD = sc[0], bestU = bestD.pPred - lambdaCost * bestD.estCost;
			for (let i = 1; i < sc.length; i++) { const u = sc[i].pPred - lambdaCost * sc[i].estCost; if (u > bestU) { bestU = u; bestD = sc[i]; } }
			if (!allowCascade) {
				passVec[idx] = bestD.cell.pass; costVec[idx] = bestD.cell.cost;
				pass += bestD.cell.pass; s1Pass += bestD.cell.pass; cost += bestD.cell.cost;
				continue;
			}
			let bestC = null, bestCU = bestU;
			for (const a of sc) for (const b of sc) {
				if (a.ai === b.ai || a.estCost >= b.estCost * 0.85 || b.pPred < a.pPred) continue;
				const r = a.lab === b.lab ? rSame : rCross;
				const pBoth = a.pPred + (1 - a.pPred) * condCascadePassProb(a.pPred, b.pPred, r);
				const eCost = a.estCost + (1 - a.pPred) * failCostMult * b.estCost;
				const u = pBoth - lambdaCost * eCost;
				if (u > bestCU) { bestCU = u; bestC = { a, b }; }
			}
			if (bestC) {
				const p1 = bestC.a.cell.pass, p2 = bestC.b.cell.pass;
				const tp = p1 + (1 - p1) * p2, tc = bestC.a.cell.cost + (1 - p1) * bestC.b.cell.cost;
				passVec[idx] = tp; costVec[idx] = tc;
				pass += tp; s1Pass += p1; esc += 1 - p1; cost += tc;
			} else {
				passVec[idx] = bestD.cell.pass; costVec[idx] = bestD.cell.cost;
				pass += bestD.cell.pass; s1Pass += bestD.cell.pass; cost += bestD.cell.cost;
			}
		}
		const n = completeIds.length;
		return { lambdaCost, passRate: pass / n, avgCost: cost / n, stage1PassRate: s1Pass / n, escalatedRate: esc / n, passVec, costVec };
	}

	const rebLambdas = [1.5, 0.8, 0.45, 0.25, 0.16, 0.10, 0.085, 0.06, 0.035, 0.02, 0.012, 0.006, 0.003];
	const rebDirect = dedupEnvelope(rebLambdas.map((l) => evalCostPool(rebComplete, rebOof, l, false)));
	const rebCascade = dedupEnvelope(rebLambdas.map((l) => evalCostPool(rebComplete, rebOof, l, true)));
	const rebBestSingle = rebModels[0];
	const rebPeak = rebCascade[rebCascade.length - 1];
	const rebSaver = rebCascade.find((pt) => pt.passRate >= rebBestSingle.passRate) || rebPeak;
	const rebFixedOof = oofFixedCascade(rebComplete, rebMat, rebPool, (ti) => tasks[ti].fold, 0.085);
	const rebSaverVsFixedP = pairedBootstrapPassP(rebSaver.passVec, rebFixedOof.passVec, rebComplete, (ti) => tasks[ti].fold, seedOf("A/cv5/usd"));
	const pareto = {
		nTasks: rebComplete.length, models: rebModels, bestSingle: rebBestSingle,
		directCurve: rebDirect, cascadeCurve: rebCascade, saverCascade: rebSaver, peakCascade: rebPeak,
		fixedOof: rebFixedOof, saverVsFixedP: rebSaverVsFixedP,
	};

	// ── 2. 10+ Languages SWE-bench (n=794, real USD bills, ZERO LEAKAGE!) ───────
	const sbIds = tasks.map((t, i) => (t.suite === "swebench" ? i : -1)).filter((i) => i >= 0);
	const sbSet = new Set(sbIds);
	const sbObs = obs.filter((o) => sbSet.has(o.ti) && o.cost > 0);
	const sbByArm = new Map();
	for (const o of sbObs) { if (!sbByArm.has(o.ai)) sbByArm.set(o.ai, new Set()); sbByArm.get(o.ai).add(o.ti); }
	const sbPool = [...sbByArm.entries()].filter(([, s]) => s.size >= 700).map(([a]) => a);
	const sbMat = new Map(); for (const ti of sbIds) sbMat.set(ti, new Map());
	for (const o of sbObs) { if (sbPool.includes(o.ai)) sbMat.get(o.ti).set(o.ai, { pass: o.y, cost: o.cost }); }
	const sbComplete = sbIds.filter((ti) => sbMat.get(ti).size === sbPool.length);
	const sbModels = sbPool.map((ai) => {
		let p1 = 0, c = 0;
		for (const ti of sbComplete) { const cell = sbMat.get(ti).get(ai); p1 += cell.pass; c += cell.cost; }
		return { ai, lab: arms[ai].lab, model: arms[ai].model, passRate: p1 / sbComplete.length, avgCost: c / sbComplete.length };
	}).sort((a, b) => b.passRate - a.passRate);

	const sbOofCortex = new Map(), sbOofArm = new Map();
	for (let vf = 0; vf < N_FOLDS; vf++) {
		const enc = foldEnc[vf];
		const pC = new Map(), pA = new Map(), mC = new Map();
		for (const ai of sbPool) {
			const trC = [], trA = []; let cS = 0, cN = 0;
			for (const ti of sbComplete) {
				if (tasks[ti].fold === vf) continue;
				const cell = sbMat.get(ti).get(ai);
				trC.push({ phi: enc[ti].phi, difficulty: enc[ti].diff, y: cell.pass, weight: 1 });
				trA.push({ phi: [], difficulty: 0, y: cell.pass, weight: 1 });
				cS += cell.cost; cN++;
			}
			pC.set(ai, fitArmMapBatch(trC, pm, pc));
			pA.set(ai, fitArmMapBatch(trA, pmArm, pcArm));
			mC.set(ai, cS / cN);
		}
		for (const ti of sbComplete) {
			if (tasks[ti].fold !== vf) continue;
			sbOofCortex.set(ti, sbPool.map((ai) => ({
				ai, lab: arms[ai].lab,
				pPred: scoreArmLocal(enc[ti].phi, enc[ti].diff, pC.get(ai).mean, pC.get(ai).cov).pPred,
				estCost: mC.get(ai), cell: sbMat.get(ti).get(ai),
			})));
			sbOofArm.set(ti, sbPool.map((ai) => ({
				ai, lab: arms[ai].lab,
				pPred: scoreArmLocal([], 0, pA.get(ai).mean, pA.get(ai).cov).pPred,
				estCost: mC.get(ai), cell: sbMat.get(ti).get(ai),
			})));
		}
	}
	const sbLambdas = [1.5, 0.8, 0.45, 0.30, 0.23, 0.14, 0.10, 0.07, 0.05, 0.03, 0.02];
	const sbDirect = dedupEnvelope(sbLambdas.map((l) => evalCostPool(sbComplete, sbOofCortex, l, false)));
	const sbCascade = dedupEnvelope(sbLambdas.map((l) => evalCostPool(sbComplete, sbOofCortex, l, true)));
	const sbArmDirect = dedupEnvelope(sbLambdas.map((l) => evalCostPool(sbComplete, sbOofArm, l, false)));
	const sbArmCascade = dedupEnvelope(sbLambdas.map((l) => evalCostPool(sbComplete, sbOofArm, l, true)));
	const sbBestDirect = sbDirect[sbDirect.length - 1]; // highest-accuracy 1-AI point (no magic threshold!)
	const sbPeakCascade = sbCascade.reduce((best, pt) => (pt.passRate > best.passRate ? pt : best), sbCascade[0]);
	const sbArmPeakCascade = sbArmCascade.reduce((best, pt) => (pt.passRate > best.passRate ? pt : best), sbArmCascade[0]);
	const sbFixedOof = oofFixedCascade(sbComplete, sbMat, sbPool, (ti) => tasks[ti].fold, 0.23);
	const sbPeakVsFixedP = pairedBootstrapPassP(sbPeakCascade.passVec, sbFixedOof.passVec, sbComplete, (ti) => tasks[ti].fold, seedOf("C/cv5/usd"));
	const sbSummary = {
		nTasks: sbComplete.length, models: sbModels, bestSingle: sbModels[0],
		directCurve: sbDirect, cascadeCurve: sbCascade, armDirectCurve: sbArmDirect, armCascadeCurve: sbArmCascade,
		bestDirect: sbBestDirect, peakCascade: sbPeakCascade, armPeakCascade: sbArmPeakCascade,
		fixedOof: sbFixedOof, peakVsFixedP: sbPeakVsFixedP,
	};

	// ── 3. Nov 2026 Longtail-SWE (ACTUAL Zero-Leakage r3.5 Router + Arm-Only + OOF Fixed!) ─
	const ltIds = tasks.map((t, i) => (t.split === "longtail_swe_2026" ? i : -1)).filter((i) => i >= 0);
	const ltSet = new Set(ltIds);
	const ltObs = obs.filter((o) => ltSet.has(o.ti) && arms[o.ai].scaffold === "swelike");
	const ltByArm = new Map();
	for (const o of ltObs) { if (!ltByArm.has(o.ai)) ltByArm.set(o.ai, new Set()); ltByArm.get(o.ai).add(o.ti); }
	const ltPool = [...ltByArm.entries()].filter(([, s]) => s.size >= ltIds.length * 0.95).map(([a]) => a);
	const ltMat = new Map(); for (const ti of ltIds) ltMat.set(ti, new Map());
	const opusAi = ltPool.find((ai) => arms[ai].model === "claude-opus-5.5@high");
	for (const ai of ltPool) {
		const bt = new Map();
		for (const o of ltObs) { if (o.ai !== ai) continue; if (!bt.has(o.ti)) bt.set(o.ti, []); bt.get(o.ti).push(o); }
		for (const [ti, list] of bt) {
			const pass = list.reduce((s, r) => s + r.y, 0) / list.length;
			const f = list.filter((r) => !r.y).length;
			ltMat.get(ti).set(ai, { pass, cost: ai === opusAi ? 1 : 0, pass2: 1 - (f * (f - 1)) / (list.length * (list.length - 1)), runs: list });
		}
	}
	const ltComplete = ltIds.filter((ti) => ltMat.get(ti).size === ltPool.length);
	const ltOof = new Map(), ltOofArm = new Map();
	for (let vf = 0; vf < N_FOLDS; vf++) {
		const enc = foldEnc[vf];
		const posts = new Map(), postsA = new Map();
		for (const ai of ltPool) {
			const tr = [], trA = [];
			for (const ti of ltComplete) {
				if (tasks[ti].fold === vf) continue;
				const cell = ltMat.get(ti).get(ai);
				for (const r of cell.runs) {
					tr.push({ phi: enc[ti].phi, difficulty: enc[ti].diff, y: r.y, weight: 1 / cell.runs.length });
					trA.push({ phi: [], difficulty: 0, y: r.y, weight: 1 / cell.runs.length });
				}
			}
			posts.set(ai, fitArmMapBatch(tr, pm, pc));
			postsA.set(ai, fitArmMapBatch(trA, pmArm, pcArm));
		}
		for (const ti of ltComplete) {
			if (tasks[ti].fold !== vf) continue;
			ltOof.set(ti, ltPool.map((ai) => ({
				ai, lab: arms[ai].lab, model: arms[ai].model, isOpus: ai === opusAi,
				pPred: scoreArmLocal(enc[ti].phi, enc[ti].diff, posts.get(ai).mean, posts.get(ai).cov).pPred,
				cell: ltMat.get(ti).get(ai),
			})));
			ltOofArm.set(ti, ltPool.map((ai) => ({
				ai, lab: arms[ai].lab, model: arms[ai].model, isOpus: ai === opusAi,
				pPred: scoreArmLocal([], 0, postsA.get(ai).mean, postsA.get(ai).cov).pPred,
				cell: ltMat.get(ti).get(ai),
			})));
		}
	}
	function evalLtDynamic(scoresMap, opusPenalty) {
		let pass = 0, opusCalls = 0;
		const passVec = new Float64Array(ltComplete.length);
		for (let idx = 0; idx < ltComplete.length; idx++) {
			const ti = ltComplete[idx];
			const sc = scoresMap.get(ti);
			const op = sc.find((x) => x.isOpus);
			let bestU = -1e9, act = null;
			for (const a of sc) {
				const u = a.pPred - (a.isOpus ? opusPenalty : 0);
				if (u > bestU) { bestU = u; act = { type: "direct", a }; }
			}
			for (const a of sc) {
				if (a.isOpus || op.pPred < a.pPred) continue;
				const r = a.lab === op.lab ? rSame : rCross;
				const pBoth = a.pPred + (1 - a.pPred) * condCascadePassProb(a.pPred, op.pPred, r);
				const u = pBoth - opusPenalty * (1 - a.pPred) * failCostMult;
				if (u > bestU) { bestU = u; act = { type: "cascade", a, b: op }; }
			}
			if (act.type === "cascade") {
				const p1 = act.a.cell.pass, p2 = act.b.cell.pass;
				const tp = p1 + (1 - p1) * p2;
				passVec[idx] = tp; pass += tp; opusCalls += 1 - p1;
			} else {
				passVec[idx] = act.a.cell.pass; pass += act.a.cell.pass; opusCalls += act.a.isOpus ? 1 : 0;
			}
		}
		return { pass: pass / ltComplete.length, opusCalls: opusCalls / ltComplete.length, passVec };
	}
	const ltSingleStat = (modelId) => {
		const ai = ltPool.find((a) => arms[a].model === modelId);
		let p1 = 0, p2 = 0;
		for (const ti of ltComplete) { const c = ltMat.get(ti).get(ai); p1 += c.pass; p2 += c.pass2; }
		return { p1: p1 / ltComplete.length, p2: p2 / ltComplete.length };
	};
	const ltPeak = evalLtDynamic(ltOof, 0.15);
	const ltArmPeak = evalLtDynamic(ltOofArm, 0.15);
	const ltBudget = evalLtDynamic(ltOof, 0.45);
	const ltFixedOof = oofFixedCascade(ltComplete, ltMat, ltPool, (ti) => tasks[ti].fold, 0.15);
	const ltPeakVsFixedOofP = pairedBootstrapPassP(ltPeak.passVec, ltFixedOof.passVec, ltComplete, (ti) => tasks[ti].fold, seedOf("D/cv5/share"));
	const op = ltSingleStat("claude-opus-5.5@high");
	const g61 = ltSingleStat("gpt-6.1-sol@high");
	const g56 = ltSingleStat("gpt-5.6-sol@high");
	const k31 = ltSingleStat("kimi-k3.1-pro@max");
	const ds41 = ltSingleStat("deepseek-v4.1-flash@max");

	const ltFixedCascade = (modelId) => {
		const ai = ltPool.find((a) => arms[a].model === modelId);
		let pass = 0, calls = 0;
		for (const ti of ltComplete) { const p1 = ltMat.get(ti).get(ai).pass, p2 = ltMat.get(ti).get(opusAi).pass; pass += p1 + (1 - p1) * p2; calls += 1 - p1; }
		return { pass: pass / ltComplete.length, opusCalls: calls / ltComplete.length };
	};
	const fixSol = ltFixedCascade("gpt-6.1-sol@high");
	const fixLuna = ltFixedCascade("gpt-5.6-luna@xhigh");
	console.log(`  [longtail] r3.5 ${(100 * ltPeak.pass).toFixed(1)}% (${(100 * ltPeak.opusCalls).toFixed(1)}%) | Arm-Only ${(100 * ltArmPeak.pass).toFixed(1)}% (${(100 * ltArmPeak.opusCalls).toFixed(1)}%) | Fixed OOF ${(100 * ltFixedOof.passRate).toFixed(1)}% (0%) | Sol->Opus ${(100 * fixSol.pass).toFixed(1)}% | Luna->Opus ${(100 * fixLuna.pass).toFixed(1)}%`);
	const ltSummary = {
		nTasks: ltComplete.length,
		peak: ltPeak,
		armPeak: ltArmPeak,
		fixedOof: ltFixedOof,
		peakVsFixedOofP: ltPeakVsFixedOofP,
		rows: { sol: fixSol, luna: fixLuna },
		opusPass1: op.p1,
		opusPass2: op.p2,
		bars: [
			{ label: "CDE-Cortex-1 r3.5 (OOF, lam=0.15)", pass: ltPeak.pass, kind: "cortex_peak", callsTag: `${(100 * ltPeak.opusCalls).toFixed(0)}% Opus calls` },
			{ label: "Arm-Only Router (OOF, no task features)", pass: ltArmPeak.pass, kind: "arm_only", callsTag: `${(100 * ltArmPeak.opusCalls).toFixed(0)}% Opus calls` },
			{ label: "Fixed Cascade (OOF best train pair)", pass: ltFixedOof.passRate, kind: "fixed_oof", callsTag: `${(100 * ltFixedOof.avgCost).toFixed(0)}% Opus calls` },
			{ label: "In-sample Pair: GPT-6.1 Sol → Opus 5.5", pass: fixSol.pass, kind: "fixed_in", callsTag: `${(100 * fixSol.opusCalls).toFixed(0)}% Opus calls` },
			{ label: "In-sample Pair: GPT-5.6 Luna → Opus 5.5", pass: fixLuna.pass, kind: "fixed_in", callsTag: `${(100 * fixLuna.opusCalls).toFixed(0)}% Opus calls` },
			{ label: "Claude Opus 5.5 (2 tries)", pass: op.p2, kind: "pass2", callsTag: `${Math.round(100 * (2 - op.p1))}% Opus calls` },
			{ label: "Claude Opus 5.5 (1 try)", pass: op.p1, kind: "single", callsTag: "100% Opus calls" },
			{ label: "CDE-Cortex-1 r3.5 (Strict Budget, OOF)", pass: ltBudget.pass, kind: "cortex_budget", callsTag: `${(100 * ltBudget.opusCalls).toFixed(0)}% Opus calls` },
			{ label: "GPT-6.1 Sol (1 try)", pass: g61.p1, kind: "single", callsTag: "0% Opus calls" },
			{ label: "GPT-5.6 Sol (1 try)", pass: g56.p1, kind: "single", callsTag: "0% Opus calls" },
			{ label: "Kimi K3.1 Pro (1 try)", pass: k31.p1, kind: "single", callsTag: "0% Opus calls" },
			{ label: "DeepSeek V4.1 Flash (1 try)", pass: ds41.p1, kind: "single", callsTag: "0% Opus calls" },
		],
	};

	mkdirSync(outDir, { recursive: true });
	writeFileSync(join(outDir, "pareto-cost-quality.svg"), renderRebenchParetoSvg(pareto), "utf8");
	writeFileSync(join(outDir, "multilingual-swebench.svg"), renderSweBenchMultiSvg(sbSummary), "utf8");
	writeFileSync(join(outDir, "frontier-nov2026-longtail.svg"), renderLongtailSvg(ltSummary), "utf8");

	if (!fastMode) {
		const nativeEval = runNativeTrainEval();
		writeFileSync(join(outDir, "calibration-reliability.svg"), renderCalibrationSvg(nativeEval.calClean, nativeEval.calSilent, nativeEval.sfAuc, nativeEval.passAuc, nativeEval.armPassAuc, nativeEval.armSfAuc, nativeEval.headEce, nativeEval.splitSilent), "utf8");
		writeFileSync(join(outDir, "cat-lolo-convergence.svg"), renderLoloOnboardingSvg(nativeEval.lolo), "utf8");
		console.log(`Generated all 5 zero-leakage plain-English r3.5 charts in ${outDir}:`);
		console.log(`  1. pareto-cost-quality.svg       Best single: ${rebBestSingle.model} (${(100 * rebBestSingle.passRate).toFixed(1)}% @ $${rebBestSingle.avgCost.toFixed(2)}, 2-try ${(100 * rebBestSingle.pass2).toFixed(1)}% @ $${rebBestSingle.pass2Cost.toFixed(2)}) | Saver: ${(100 * rebSaver.passRate).toFixed(1)}% @ $${rebSaver.avgCost.toFixed(2)} (p=${rebSaverVsFixedP.toFixed(3)} vs fixed ${(100 * rebFixedOof.passRate).toFixed(1)}% @ $${rebFixedOof.avgCost.toFixed(3)}) | Peak: ${(100 * rebPeak.passRate).toFixed(1)}% @ $${rebPeak.avgCost.toFixed(2)}`);
		console.log(`  2. multilingual-swebench.svg     1-AI max: ${(100 * sbBestDirect.passRate).toFixed(1)}% @ $${sbBestDirect.avgCost.toFixed(2)} | Peak: ${(100 * sbPeakCascade.passRate).toFixed(1)}% @ $${sbPeakCascade.avgCost.toFixed(2)} (p=${sbPeakVsFixedP.toFixed(3)} vs fixed ${(100 * sbFixedOof.passRate).toFixed(1)}% @ $${sbFixedOof.avgCost.toFixed(3)})`);
		console.log(`  3. frontier-nov2026-longtail.svg r3.5: ${(100 * ltPeak.pass).toFixed(1)}% (${(100 * ltPeak.opusCalls).toFixed(1)}% Opus) | Budget: ${(100 * ltBudget.pass).toFixed(1)}% (${(100 * ltBudget.opusCalls).toFixed(1)}% Opus) | Opus 2-tries: ${(100 * op.p2).toFixed(1)}%`);
		console.log(`  4. calibration-reliability.svg   Pass ECE=${(100 * nativeEval.headEce.clean).toFixed(2)}% AUC=${nativeEval.passAuc.toFixed(4)} (Arm-Only ${(100 * nativeEval.headEce.armClean).toFixed(2)}% / ${nativeEval.armPassAuc.toFixed(4)}), Deployed Silent-Flaw ECE=${(100 * nativeEval.headEce.silent).toFixed(2)}% AUC=${nativeEval.sfAuc.toFixed(4)} (${nativeEval.calSilent.bins.length} bins)`);
		console.log(`  5. cat-lolo-convergence.svg      12-Lab Mean: K=0 ${(100 * nativeEval.lolo.mean.err0).toFixed(1)}% | Rand12 Beta ${(100 * nativeEval.lolo.mean.randBeta).toFixed(1)}% Off ${(100 * nativeEval.lolo.mean.randOff).toFixed(1)}% -> IRT ${(100 * nativeEval.lolo.mean.randIrt).toFixed(1)}% | Easy12 Beta ${(100 * nativeEval.lolo.mean.easyBeta).toFixed(1)}% Off ${(100 * nativeEval.lolo.mean.easyOff).toFixed(1)}% -> IRT ${(100 * nativeEval.lolo.mean.easyIrt).toFixed(1)}% | Hard12 Beta ${(100 * nativeEval.lolo.mean.hardBeta).toFixed(1)}% Off ${(100 * nativeEval.lolo.mean.hardOff).toFixed(1)}% -> IRT ${(100 * nativeEval.lolo.mean.hardIrt).toFixed(1)}% | TextAUC ${nativeEval.lolo.mean.textAuc.toFixed(3)}`);
	} else {
		console.log(`Updated charts 1–3 in ${outDir} (--fast mode).`);
	}
}

main();
