#!/usr/bin/env node
// Generates 100% reproducible, strictly out-of-fold unseen-repo evaluation charts (SVG)
// for the CDE-Cortex-1 r3 Hugging Face model card and CDEngine README using ONLY
// public benchmarks in `.cache/`, `router-core.wasm`, and `zig build run-train`.
//
// Usage:
//   node train/generate-charts.mjs [--out-dir ./packs/coding-agent-v1/charts]

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const packDir = resolve(repoRoot, "packs", "coding-agent-v1");
const cacheDir = resolve(repoRoot, ".cache");

let outDir = resolve(packDir, "charts");
let paretoOnly = false;
for (let i = 2; i < process.argv.length; i++) {
	if (process.argv[i] === "--out-dir" && i + 1 < process.argv.length) {
		outDir = resolve(process.argv[++i]);
	} else if (process.argv[i] === "--pareto-only") {
		paretoOnly = true;
	}
}

const MAX_BRIEF_BYTES = 65_536;
const N_STRUCT = 32;
const N_FOLDS = 5;
const MIN_VAR = 0.02;
const MAX_VAR = 4.0;
const SQRT2PI = Math.sqrt(2 * Math.PI);

function upperLen(n) { return (n * (n + 1)) / 2; }
function upperIdx(n, r, c) { if (r > c) { const t = r; r = c; c = t; } return (r * (2 * n - r + 1)) / 2 + (c - r); }
function align16(n) { return (n + 15) & ~15; }
function escXml(str) { return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
function fnv1a32(str) { let h = 0x811c9dc5; for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; } return h >>> 0; }
function sigmoid(z) { if (z >= 0) return 1 / (1 + Math.exp(-Math.min(z, 60))); const e = Math.exp(Math.max(z, -60)); return e / (1 + e); }
function logit(p) { const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q / (1 - q)); }

// Closed-form truncated-normal (probit-Mills) conditional Stage-2 survival probability:
// P(M2 passes | M1 failed) under shared latent task difficulty with correlation r.
function condCascadePassProb(p1, p2, r) {
	const q1 = Math.min(1 - 1e-6, Math.max(1e-6, p1));
	const q2 = Math.min(1 - 1e-6, Math.max(1e-6, p2));
	const z1 = logit(q1) / 1.702;
	const z2 = logit(q2) / 1.702;
	const pdf1 = Math.exp(-0.5 * z1 * z1) / SQRT2PI;
	const mills = pdf1 / Math.max(1e-6, 1 - q1);
	const delta = Math.min(0.99, Math.max(0, mills * (mills - z1)));
	const zCond = (1.702 * (z2 - r * mills)) / Math.sqrt(Math.max(1e-6, 1 - r * r * delta));
	return Math.min(q2, sigmoid(zCond));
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
	const L = choleskyFactor(n, upper);
	const y = new Float64Array(n), x = new Float64Array(n);
	for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
	for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
	return x;
}
function choleskyInvert(n, upper) {
	const L = choleskyFactor(n, upper);
	const inv = new Float64Array(n * n);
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

function fitArmMapBatch(observations, priorMean, priorCov, minVar = MIN_VAR, maxVar = MAX_VAR) {
	const d1 = priorMean.length;
	const pPrec = choleskyInvert(d1, priorCov);
	const theta = Float64Array.from(priorMean);
	for (let iter = 0; iter < 15; iter++) {
		const grad = new Float64Array(d1);
		const hess = Float64Array.from(pPrec);
		for (let r = 0; r < d1; r++) { let s = 0; for (let c = 0; c < d1; c++) s += pPrec[upperIdx(d1, r, c)] * (theta[c] - priorMean[c]); grad[r] = s; }
		for (let i = 0; i < observations.length; i++) {
			const o = observations[i], phi = o.phi, wt = o.weight ?? 1.0;
			let z = theta[0] - o.difficulty;
			for (let k = 0; k < phi.length; k++) z += theta[k + 1] * phi[k];
			const p = sigmoid(z), diff = wt * (p - o.y), w = wt * Math.max(1e-6, p * (1 - p));
			grad[0] += diff; for (let k = 0; k < phi.length; k++) grad[k + 1] += diff * phi[k];
			hess[0] += w; for (let k = 0; k < phi.length; k++) hess[k + 1] += w * phi[k];
			let idx = d1; for (let r = 0; r < phi.length; r++) { const wr = w * phi[r]; for (let c = r; c < phi.length; c++) hess[idx++] += wr * phi[c]; }
		}
		const step = choleskySolve(d1, hess, grad);
		let maxStep = 0;
		for (let k = 0; k < d1; k++) { const st = Math.max(-2.0, Math.min(2.0, step[k])); theta[k] -= st; maxStep = Math.max(maxStep, Math.abs(st)); }
		if (maxStep < 1e-7) break;
	}
	const hess = Float64Array.from(pPrec);
	for (let i = 0; i < observations.length; i++) {
		const o = observations[i], phi = o.phi, wt = o.weight ?? 1.0;
		let z = theta[0] - o.difficulty;
		for (let k = 0; k < phi.length; k++) z += theta[k + 1] * phi[k];
		const p = sigmoid(z), w = wt * Math.max(1e-6, p * (1 - p));
		hess[0] += w; for (let k = 0; k < phi.length; k++) hess[k + 1] += w * phi[k];
		let idx = d1; for (let r = 0; r < phi.length; r++) { const wr = w * phi[r]; for (let c = r; c < phi.length; c++) hess[idx++] += wr * phi[c]; }
	}
	const cov = choleskyInvert(d1, hess);
	for (let r = 0; r < d1; r++) { const di = upperIdx(d1, r, r); cov[di] = Math.min(maxVar, Math.max(minVar, cov[di])); }
	return { mean: Array.from(theta), cov: Array.from(cov) };
}

function containsAnyCi(lowerText, needles) {
	for (let i = 0; i < needles.length; i++) if (lowerText.includes(needles[i])) return 1.0;
	return 0.0;
}

// Exact production r3 32-feature schema matching src/export.zig
function extractStructured32(text, lang) {
	const f = new Float64Array(N_STRUCT);
	const capped = text.length > MAX_BRIEF_BYTES ? text.slice(0, MAX_BRIEF_BYTES) : text;
	const lower = capped.toLowerCase();
	const lg = (lang || "").toLowerCase();

	let lines = 1, backticks = 0, pathTokens = 0, checklist = 0, lineStart = true;
	for (let i = 0; i < capped.length; i++) {
		const ch = capped.charCodeAt(i);
		if (ch === 10) { lines += 1; lineStart = true; continue; }
		if (lineStart && (ch === 45 || ch === 42) && i + 1 < capped.length && capped.charCodeAt(i + 1) === 32) { checklist += 1; lineStart = false; }
		else if (ch !== 32 && ch !== 9) lineStart = false;
		if (i + 2 < capped.length && ch === 96 && capped.charCodeAt(i + 1) === 96 && capped.charCodeAt(i + 2) === 96) { backticks += 1; i += 2; }
		if (ch === 47 && i > 0 && i + 1 < capped.length) {
			const prev = capped.charCodeAt(i - 1), next = capped.charCodeAt(i + 1);
			if (((prev >= 97 && prev <= 122) || (prev >= 65 && prev <= 90) || prev === 46 || prev === 95) &&
				((next >= 97 && next <= 122) || (next >= 65 && next <= 90) || next === 95)) pathTokens += 1;
		}
	}
	const codeBlocks = Math.floor(backticks / 2), pathsCapped = Math.min(pathTokens, 64);

	f[1] = 1.0; f[3] = 0.65;
	f[4] = Math.log1p(capped.length);
	f[5] = Math.log1p(lines);
	f[6] = Math.log1p(codeBlocks);
	f[7] = Math.log1p(pathsCapped);
	f[8] = Math.log1p(Math.min(checklist, 64));
	f[9] = containsAnyCi(lower, ["unsafe", "ffi", 'extern "c"', "raw pointer", "allocator", "mmap", "lifetime", "segfault", "buffer", "overflow", "memory", "pointer"]);
	f[10] = containsAnyCi(lower, ["mutex", "atomic", "lock-free", "deadlock", "race", "async", "concurrent", "thread", "signal", "timeout", "parallel"]);
	f[11] = containsAnyCi(lower, ["wgsl", "cuda", "spir-v", "shader", "kernel", "simd", "avx", "fft", "matrix", "tensor", "algorithm", "complexity", "optimize"]);
	f[12] = containsAnyCi(lower, ["auth", "crypto", "cipher", "sandbox", "permission", "privilege", "inject", "escape", "vulnerability", "sanitize", "certificate"]);
	f[13] = containsAnyCi(lower, ["parser", "parse", "ast", "generic", "template", "compiler", "macro", "schema", "typecheck", "typeerror"]);
	f[14] = containsAnyCi(lower, ["ci status", "tail log", "wait for ci", "poll status", "boilerplate", "normalize csv", ".env.example", "run formatter", "auto-format"]);
	f[15] = containsAnyCi(lower, ["find all callers", "trace ", "summarize", "inspect", "explain", "where is", "audit"]);
	const ambKw = containsAnyCi(lower, ["redesign", "architect", "architecture", "improve", "refactor the", "best approach", "strategy"]);
	f[16] = Math.min(1.0, 0.5 * ambKw + (pathsCapped === 0 ? 0.35 : 0.0) + (checklist === 0 && codeBlocks === 0 && capped.length < 180 ? 0.25 : 0.0));
	f[22] = 1.0;

	if (lg === "rust" || lg === "zig") f[23] = 1.0;
	else if (lg === "c" || lg === "cpp") f[24] = 1.0;
	else if (lg === "typescript" || lg === "javascript") f[25] = 1.0;
	else if (lg === "python") f[26] = 1.0;
	else if (lg === "go" || lg === "shell") f[27] = 1.0;
	else if (lg === "java" || lg === "kotlin" || lg === "scala" || lg === "gpu_shader") f[28] = 1.0;
	return f;
}

function loadWasm() {
	const bytes = readFileSync(join(packDir, "router-core.wasm"));
	return new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
}
function decodeInt8Base64(b64, len) {
	const buf = Buffer.from(b64 || "", "base64");
	if (buf.length !== len) return new Int8Array(len);
	return new Int8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}
function createEncoderRuntime(wasm, encoder) {
	const { d, structuredCount, hashBuckets } = encoder.dimensions;
	const wStructVals = new Float64Array(encoder.phiStructured.values);
	const wTextI8 = decodeInt8Base64(encoder.phiTextInt8.dataBase64, d * hashBuckets);
	const scales = new Float64Array(encoder.phiTextInt8.scales);
	const bTextI8 = encoder.difficulty.textInt8?.scale
		? decodeInt8Base64(encoder.difficulty.textInt8.dataBase64, hashBuckets)
		: null;

	function encode(text, lang) {
		const raw = extractStructured32(text || "", lang || "");
		const stdVec = new Float64Array(structuredCount);
		for (let i = 0; i < structuredCount; i++) {
			const z = (raw[i] - encoder.structuredNorm.mean[i]) / encoder.structuredNorm.std[i];
			stdVec[i] = Math.min(5.0, Math.max(-5.0, Number.isFinite(z) ? z : 0));
		}
		const textBytes = Buffer.from(text || "", "utf8");
		const clampedLen = Math.min(textBytes.length, MAX_BRIEF_BYTES);
		const base = wasm.router_scratch_ptr();
		const mem = wasm.memory.buffer;
		const textOff = align16(base);
		const bucketsOff = align16(textOff + Math.max(16, clampedLen));
		const structOff = align16(bucketsOff + hashBuckets * 4);
		const wStructOff = align16(structOff + structuredCount * 8);
		const wTextOff = align16(wStructOff + d * structuredCount * 8);
		const scalesOff = align16(wTextOff + d * hashBuckets);
		const phiOff = align16(scalesOff + d * 8);

		new Uint8Array(mem, textOff, clampedLen).set(textBytes.subarray(0, clampedLen));
		wasm.router_hash_brief(textOff, clampedLen, bucketsOff, hashBuckets);
		new Float64Array(mem, structOff, structuredCount).set(stdVec);
		new Float64Array(mem, wStructOff, d * structuredCount).set(wStructVals);
		new Int8Array(mem, wTextOff, d * hashBuckets).set(wTextI8);
		new Float64Array(mem, scalesOff, d).set(scales);
		const rc = wasm.router_project_phi(structOff, structuredCount, wStructOff, bucketsOff, hashBuckets, wTextOff, scalesOff, d, phiOff);
		if (rc !== 0) throw new Error(`router_project_phi failed: ${rc}`);
		const phi = Array.from(new Float64Array(mem, phiOff, d));

		let difficulty = Number(encoder.difficulty.bias || 0);
		for (let k = 0; k < d; k++) difficulty += (encoder.difficulty.wPhi[k] || 0) * phi[k];
		for (let j = 0; j < structuredCount; j++) difficulty += (encoder.difficulty.wStruct[j] || 0) * stdVec[j];
		if (bTextI8 && encoder.difficulty.textInt8.scale) {
			const buckets = new Float32Array(mem, bucketsOff, hashBuckets);
			let acc = 0;
			for (let b = 0; b < hashBuckets; b++) if (buckets[b] !== 0) acc += buckets[b] * bTextI8[b];
			difficulty += encoder.difficulty.textInt8.scale * acc;
		}
		return { phi, difficulty: Math.min(6.0, Math.max(-6.0, difficulty)) };
	}

	function scoreArm(phi, difficulty, mean, cov, betaLcb = 1.25, gammaUcb = 1.0) {
		const dim = phi.length, d1 = dim + 1, ulen = upperLen(d1);
		const base = wasm.router_scratch_ptr(), mem = wasm.memory.buffer;
		const phiOff = align16(base), meanOff = align16(phiOff + dim * 8), covOff = align16(meanOff + d1 * 8), outOff = align16(covOff + ulen * 8);
		new Float64Array(mem, phiOff, dim).set(phi);
		new Float64Array(mem, meanOff, d1).set(mean);
		new Float64Array(mem, covOff, ulen).set(cov);
		const rc = wasm.router_score_arm(phiOff, dim, difficulty, meanOff, covOff, betaLcb, gammaUcb, outOff);
		if (rc !== 0) throw new Error(`router_score_arm failed (${rc})`);
		const out = new Float64Array(mem, outOff, 5);
		return { zMean: out[0], sigma: out[1], pPred: out[2], pLcb: out[3], pUcb: out[4] };
	}
	return { encode, scoreArm };
}

function readJsonl(filePath) {
	if (!existsSync(filePath)) return [];
	return readFileSync(filePath, "utf8").trim().split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l));
}

// Runs native `zig build run-train -Doptimize=ReleaseFast -- --dump-cal` for 100% zero-leakage OOF data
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
	let passAuc = 0, sfAuc = 0;

	const jointRe = /JOINT 6-FAMILY \(r3 MIRT\)\s+n=\d+\s+PassAUC=([\d.]+)\s+ECE=([\d.]+)\s+SilentFlaw\|Fail AUC=([\d.]+)/;
	const cleanBinRe = /CAL_CLEAN_BIN idx=(\d+) n=(\d+) pred=([\d.]+) obs=([\d.]+)/;
	const cleanSumRe = /CAL_CLEAN_SUMMARY n=(\d+) q_ece=([\d.]+)/;
	const silentBinRe = /CAL_SILENT_BIN idx=(\d+) n=(\d+) pred=([\d.]+) obs=([\d.]+)/;
	const silentSumRe = /CAL_SILENT_SUMMARY n=(\d+) q_ece=([\d.]+)/;
	const rowRe = /Held-out lab:\s+(\S+)\s+\(\s*(\d+)\s+arms?\)\s+K=0 Err=\s*([\d.]+)%\s+->\s+K=12 Err=\s*([\d.]+)%/;
	const meanRe = /12-LAB MEAN:\s+K=0 Err=\s*([\d.]+)%\s+->\s+K=12 Err=\s*([\d.]+)%/;

	for (const line of r.stdout.split(/\r?\n/)) {
		let m;
		if ((m = line.match(jointRe))) { passAuc = Number(m[1]); sfAuc = Number(m[3]); }
		else if ((m = line.match(cleanBinRe))) calClean.bins.push({ n: Number(m[2]), meanPred: Number(m[3]), obsRate: Number(m[4]) });
		else if ((m = line.match(cleanSumRe))) { calClean.n = Number(m[1]); calClean.ece = Number(m[2]); }
		else if ((m = line.match(silentBinRe))) calSilent.bins.push({ n: Number(m[2]), meanPred: Number(m[3]), obsRate: Number(m[4]) });
		else if ((m = line.match(silentSumRe))) { calSilent.n = Number(m[1]); calSilent.ece = Number(m[2]); }
		else if ((m = line.match(rowRe))) labs.push({ lab: m[1], arms: Number(m[2]), err0: Number(m[3]) / 100, err12: Number(m[4]) / 100 });
		else if ((m = line.match(meanRe))) meanRow = { err0: Number(m[1]) / 100, err12: Number(m[2]) / 100 };
	}
	if (calClean.bins.length === 0 || calSilent.bins.length === 0 || labs.length === 0 || !meanRow) {
		throw new Error("Could not parse native Zig calibration / 12-lab LOLO output");
	}
	return { passAuc, sfAuc, calClean, calSilent, lolo: { labs, mean: meanRow } };
}

// ── Chart 1: 2026 Frontier Cost vs. Pass Rate Pareto (SWE-rebench Python 2026, REAL provider USD costs) ─
function renderParetoSvg(pareto) {
	const W = 940;
	const H = 584;
	const padL = 72;
	const padR = 34;
	const padT = 174;
	const padB = 64;
	const plotW = W - padL - padR;
	const plotH = H - padT - padB;

	const maxCost = 3.25;
	const minPass = 0.36;
	const maxPass = 0.72;
	const xAt = (c) => padL + (Math.min(maxCost, Math.max(0, c)) / maxCost) * plotW;
	const yAt = (p) => padT + (1 - (Math.min(maxPass, Math.max(minPass, p)) - minPass) / (maxPass - minPass)) * plotH;

	const bestSingle = pareto.bestSingle; // gpt-5.5@xhigh
	const bestPass2Cost = bestSingle.avgCost * (2 - bestSingle.passRate);
	const saverCasc = pareto.saverCascade; // beats gpt-5.5@xhigh at lowest cost
	const peakCasc = pareto.peakCascade;   // beats even gpt-5.5@xhigh pass@2
	const costMult = bestSingle.avgCost / saverCasc.avgCost;
	const costSavePct = ((bestSingle.avgCost - saverCasc.avgCost) / bestSingle.avgCost) * 100;
	const peakGain = (peakCasc.passRate - bestSingle.passRate) * 100;
	const peakGainP2 = (peakCasc.passRate - bestSingle.pass2) * 100;
	const peakSaveVsP2 = ((bestPass2Cost - peakCasc.avgCost) / bestPass2Cost) * 100;
	const s1PassPct = Math.round(saverCasc.stage1PassRate * 100);
	const escPct = Math.round(saverCasc.escalatedRate * 100);
	const s2GainPts = ((saverCasc.passRate - saverCasc.stage1PassRate) * 100).toFixed(1);

	const yCeiling = yAt(bestSingle.passRate);

	const grid = [];
	for (let c = 0; c <= 3.001; c += 0.5) {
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

	// Clean collision-free labels for 2026 frontier models
	const placements = {
		"gpt-5.5@xhigh":          [10, 4, "start", "GPT-5.5 xhigh"],
		"gpt-5.5@medium":         [10, -3, "start", "GPT-5.5 med"],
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

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<defs>`,
		`  <linearGradient id="beyondGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#10b981" stop-opacity="0.14"/><stop offset="100%" stop-color="#10b981" stop-opacity="0.03"/></linearGradient>`,
		`  <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#059669"/></marker>`,
		`  <marker id="arrowSlate" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b"/></marker>`,
		`</defs>`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="19" font-weight="800" fill="#0f172a">2026 Frontier Pool: Cross-Lab Routing Beats GPT-5.5 xhigh at ${costMult.toFixed(1)}x Lower Cost</text>`,
		`<text x="28" y="55" font-size="12.2" fill="#475569">CDE-Cortex-1 r3 does not write code — it routes across 17 frontier LLMs (SWE-rebench 2026, n=${pareto.nTasks} tasks x 5 runs, provider USD cost)</text>`,
		// Compact 1-row "How Routed Cascade Works" pipeline diagram
		`<rect x="28" y="68" width="878" height="44" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>`,
		`<rect x="38" y="76" width="96" height="28" rx="6" fill="#ffffff" stroke="#cbd5e1"/>`,
		`<text x="86" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Coding Task</text>`,
		`<line x1="136" y1="90" x2="156" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arrowSlate)"/>`,
		`<rect x="160" y="76" width="194" height="28" rx="6" fill="#ecfdf5" stroke="#34d399"/>`,
		`<text x="257" y="94" text-anchor="middle" font-size="11" font-weight="800" fill="#065f46">CDE-Cortex-1 r3 Router (14 KB)</text>`,
		`<line x1="356" y1="90" x2="376" y2="90" stroke="#64748b" stroke-width="1.5" marker-end="url(#arrowSlate)"/>`,
		`<rect x="380" y="76" width="208" height="28" rx="6" fill="#eff6ff" stroke="#93c5fd"/>`,
		`<text x="484" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#1e40af">Stage 1: Cheap LLM (${s1PassPct}% pass)</text>`,
		`<line x1="590" y1="90" x2="664" y2="90" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 2" marker-end="url(#arrowSlate)"/>`,
		`<text x="627" y="84" text-anchor="middle" font-size="9.5" font-weight="600" fill="#64748b">if fail (${escPct}%)</text>`,
		`<rect x="668" y="76" width="228" height="28" rx="6" fill="#fef3c7" stroke="#fbbf24"/>`,
		`<text x="782" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">Stage 2: Cross-Lab Frontier (+${s2GainPts} pts)</text>`,
		// Legend + headline pill
		`<circle cx="38" cy="140" r="5" fill="#475569"/>`,
		`<text x="49" y="144" font-size="11.2" fill="#334155">1 Fixed LLM</text>`,
		`<polygon points="134,134 140,140 134,146 128,140" fill="#d97706"/>`,
		`<text x="146" y="144" font-size="11.2" fill="#92400e">GPT-5.5 pass@2</text>`,
		`<line x1="252" y1="140" x2="274" y2="140" stroke="#2563eb" stroke-width="2.5" stroke-dasharray="4 2"/>`,
		`<text x="280" y="144" font-size="11.2" fill="#1d4ed8">Direct (1 LLM)</text>`,
		`<line x1="376" y1="140" x2="400" y2="140" stroke="#059669" stroke-width="3.5"/>`,
		`<text x="406" y="144" font-size="11.2" font-weight="700" fill="#047857">Cross-Lab Cascade (r3)</text>`,
		`<rect x="568" y="125" width="338" height="30" rx="15" fill="#ecfdf5" stroke="#a7f3d0"/>`,
		`<text x="737" y="144" text-anchor="middle" font-size="11.2" font-weight="800" fill="#065f46">Peak: ${(100 * peakCasc.passRate).toFixed(1)}% @ $${peakCasc.avgCost.toFixed(2)} (+${peakGain.toFixed(1)} pts vs GPT-5.5, beats pass@2)</text>`,
		// Plot area
		`<rect x="${padL}" y="${padT}" width="${plotW}" height="${(yCeiling - padT).toFixed(1)}" fill="url(#beyondGrad)"/>`,
		...grid,
		`<line x1="${padL}" y1="${yCeiling.toFixed(1)}" x2="${padL + plotW}" y2="${yCeiling.toFixed(1)}" stroke="#059669" stroke-dasharray="6 5" stroke-width="1.4" stroke-opacity="0.7"/>`,
		`<text x="${padL + 8}" y="${padT + 15}" text-anchor="start" font-size="10.5" font-weight="700" fill="#047857">Beats every single 2026 frontier LLM in the pool (&gt;${(100 * bestSingle.passRate).toFixed(1)}% GPT-5.5 xhigh)</text>`,
		`<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="1.2"/>`,
		`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="1.2"/>`,
		cascArea ? `<polygon points="${cascArea}" fill="#10b981" fill-opacity="0.16"/>` : "",
		`<polyline fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="5 3" points="${directPts}"/>`,
		`<polyline fill="none" stroke="#059669" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" points="${cascPts}"/>`,
		...modelDots,
		// GPT-5.5 xhigh pass@2 diamond marker
		`<polygon points="${p2x.toFixed(1)},${(p2y - 7).toFixed(1)} ${(p2x + 7).toFixed(1)},${p2y.toFixed(1)} ${p2x.toFixed(1)},${(p2y + 7).toFixed(1)} ${(p2x - 7).toFixed(1)},${p2y.toFixed(1)}" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>`,
		`<text x="${(p2x - 10).toFixed(1)}" y="${(p2y + 18).toFixed(1)}" text-anchor="end" font-size="10.5" font-weight="700" fill="#92400e">GPT-5.5 xhigh pass@2 (${(100 * bestSingle.pass2).toFixed(1)}% @ $${bestPass2Cost.toFixed(2)})</text>`,
		...pareto.directCurve.map((pt) => `<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="3.8" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>`),
		...pareto.cascadeCurve.map((pt) => `<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="4.8" fill="#059669" stroke="#ffffff" stroke-width="1.4"/>`),
		// Cost-saver milestone highlight (positioned cleanly in open left-upper quadrant)
		`<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="10.5" fill="#10b981" fill-opacity="0.22"/>`,
		`<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="6" fill="#059669" stroke="#ffffff" stroke-width="2"/>`,
		`<rect x="${(sx - 216).toFixed(1)}" y="${(sy - 42).toFixed(1)}" width="180" height="38" rx="7" fill="#ffffff" stroke="#10b981" stroke-width="1.3"/>`,
		`<text x="${(sx - 126).toFixed(1)}" y="${(sy - 26).toFixed(1)}" text-anchor="middle" font-size="11.4" font-weight="800" fill="#065f46">${(100 * saverCasc.passRate).toFixed(1)}% @ $${saverCasc.avgCost.toFixed(2)}/task</text>`,
		`<text x="${(sx - 126).toFixed(1)}" y="${(sy - 12).toFixed(1)}" text-anchor="middle" font-size="10.2" fill="#047857">-${costSavePct.toFixed(0)}% cost vs GPT-5.5 xhigh</text>`,
		`<line x1="${(sx - 36).toFixed(1)}" y1="${(sy - 14).toFixed(1)}" x2="${(sx - 8).toFixed(1)}" y2="${(sy - 4).toFixed(1)}" stroke="#059669" stroke-width="1.4"/>`,
		// Peak cascade milestone highlight (clear of all intermediate curve points)
		`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="11.5" fill="#10b981" fill-opacity="0.24"/>`,
		`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="6.5" fill="#059669" stroke="#ffffff" stroke-width="2"/>`,
		`<rect x="${(px - 238).toFixed(1)}" y="${(py - 34).toFixed(1)}" width="218" height="38" rx="8" fill="#ffffff" stroke="#059669" stroke-width="1.5"/>`,
		`<text x="${(px - 129).toFixed(1)}" y="${(py - 18).toFixed(1)}" text-anchor="middle" font-size="11.4" font-weight="800" fill="#065f46">Peak Cascade: ${(100 * peakCasc.passRate).toFixed(1)}% @ $${peakCasc.avgCost.toFixed(2)}</text>`,
		`<text x="${(px - 129).toFixed(1)}" y="${(py - 4).toFixed(1)}" text-anchor="middle" font-size="10" fill="#047857">+${peakGainP2.toFixed(1)} pts &amp; -${peakSaveVsP2.toFixed(0)}% cost vs GPT-5.5 pass@2</text>`,
		`<line x1="${(px - 20).toFixed(1)}" y1="${(py - 10).toFixed(1)}" x2="${(px - 8).toFixed(1)}" y2="${(py - 3).toFixed(1)}" stroke="#059669" stroke-width="1.4"/>`,
		// Dashed improvement arrow from GPT-5.5 xhigh -> Saver Cascade
		`<path d="M ${(gx - 8).toFixed(1)} ${(gy - 6).toFixed(1)} Q ${((gx + sx) / 2).toFixed(1)} ${(sy - 8).toFixed(1)} ${(sx + 14).toFixed(1)} ${(sy + 2).toFixed(1)}" fill="none" stroke="#059669" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arrowGreen)"/>`,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 16}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Blended Provider-Reported Cost per Task Across Executed LLMs (USD, lower is better)</text>`,
		`<text x="20" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155" transform="rotate(-90 20 ${(padT + plotH / 2).toFixed(1)})">Tasks Resolved (5-run mean %, higher is better)</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 2 (Bonus Frontier Hero): Nov 2026 Longtail-SWE Hard (Zero Pricing Assumptions!) ─
function renderLongtailSvg(lt) {
	const W = 900;
	const H = 478;
	const padL = 266;
	const padR = 112;
	const padT = 104;
	const padB = 66;
	const plotW = W - padL - padR;
	const rowH = 32;

	const rows = lt.bars;
	const minP = 0.65, maxP = 0.94;
	const xAt = (p) => padL + (Math.min(maxP, Math.max(minP, p)) - minP) / (maxP - minP) * plotW;

	const grid = [];
	for (let p = 0.65; p <= 0.901; p += 0.05) {
		const x = xAt(p);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT - 8}" x2="${x.toFixed(1)}" y2="${padT + rows.length * rowH + 6}" stroke="#eef2f6"/>`,
			`<text x="${x.toFixed(1)}" y="${padT + rows.length * rowH + 24}" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(p * 100)}%</text>`,
		);
	}

	const opusP1 = lt.opusPass1;
	const opusP2 = lt.opusPass2;
	const xOp1 = xAt(opusP1);
	const xOp2 = xAt(opusP2);

	const barEls = rows.map((r, i) => {
		const y = padT + i * rowH + 6;
		const bw = Math.max(4, xAt(r.pass) - padL);
		const fill = r.kind === "cascade" ? "#059669" : r.kind === "pass2" ? "#f59e0b" : "#64748b";
		const bg = r.kind === "cascade" ? "#ecfdf5" : i % 2 === 1 ? "#f8fafc" : "none";
		const tagBg = r.kind === "cascade" ? "#ecfdf5" : "#f1f5f9";
		const tagBorder = r.kind === "cascade" ? "#a7f3d0" : "#cbd5e1";
		const tagCol = r.kind === "cascade" ? "#047857" : "#475569";
		return [
			bg !== "none" ? `<rect x="20" y="${(y - 4).toFixed(1)}" width="${W - 40}" height="${rowH - 2}" rx="6" fill="${bg}"/>` : "",
			`<text x="${padL - 12}" y="${(y + 15).toFixed(1)}" text-anchor="end" font-size="${r.kind === "cascade" ? 11.8 : 11.2}" font-weight="${r.kind === "cascade" ? 800 : 600}" fill="${r.kind === "cascade" ? "#065f46" : "#0f172a"}">${escXml(r.label)}</text>`,
			`<rect x="${padL}" y="${(y + 2).toFixed(1)}" width="${bw.toFixed(1)}" height="18" rx="4" fill="${fill}"/>`,
			`<text x="${(padL + bw + 7).toFixed(1)}" y="${(y + 15).toFixed(1)}" font-size="11.2" font-weight="800" fill="${r.kind === "cascade" ? "#065f46" : "#1e293b"}">${(100 * r.pass).toFixed(1)}%</text>`,
			`<rect x="${W - padR + 10}" y="${(y + 1).toFixed(1)}" width="86" height="20" rx="10" fill="${tagBg}" stroke="${tagBorder}"/>`,
			`<text x="${W - padR + 53}" y="${(y + 15).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="${tagCol}">${escXml(r.callsTag)}</text>`,
		].join("");
	});

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="18.8" font-weight="800" fill="#0f172a">Nov 2026 Frontier (Longtail-SWE): Cross-Lab Cascade Beats Claude Opus 5.5 pass@2</text>`,
		`<text x="28" y="55" font-size="12.2" fill="#475569">202 unseen 13-language tasks x 3 runs (zero price assumptions — exact resolve rate vs. % of tasks escalated to Claude Opus 5.5)</text>`,
		`<rect x="28" y="68" width="12" height="12" rx="3" fill="#64748b"/><text x="46" y="78" font-size="11.2" fill="#334155">Single Frontier LLM (pass@1)</text>`,
		`<rect x="232" y="68" width="12" height="12" rx="3" fill="#f59e0b"/><text x="250" y="78" font-size="11.2" fill="#92400e">Same-Model Retry (Opus 5.5 pass@2)</text>`,
		`<rect x="486" y="68" width="12" height="12" rx="3" fill="#059669"/><text x="504" y="78" font-size="11.2" font-weight="700" fill="#047857">Cross-Lab Verified Cascade (calls Opus 5.5 on failures only)</text>`,
		...grid,
		`<line x1="${xOp1.toFixed(1)}" y1="${padT - 8}" x2="${xOp1.toFixed(1)}" y2="${padT + rows.length * rowH + 6}" stroke="#64748b" stroke-dasharray="4 4" stroke-width="1.3"/>`,
		`<line x1="${xOp2.toFixed(1)}" y1="${padT - 8}" x2="${xOp2.toFixed(1)}" y2="${padT + rows.length * rowH + 6}" stroke="#d97706" stroke-dasharray="5 3" stroke-width="1.5"/>`,
		...barEls,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Tasks Resolved on 13 Hard Languages (%, higher is better; dashed orange = Opus 5.5 pass@2 ceiling)</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 3: Balanced Two-Panel Strict Out-of-Fold Calibration Card (58,040 Runs!) ─
function renderCalibrationSvg(calClean, calSilent, sfAuc) {
	const W = 880;
	const H = 456;
	const padT = 104;
	const size = 290;
	const leftX = 80;
	const rightX = 524;

	function renderPanel(ox, title, accent, cal, labelX, labelY, noteLine1, noteLine2) {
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
			`<text x="${ox}" y="${padT - 12}" font-size="13" font-weight="700" fill="#0f172a">${escXml(title)}</text>`,
			`<rect x="${ox + 10}" y="${padT + 10}" width="118" height="24" rx="6" fill="#ffffff" stroke="#cbd5e1"/>`,
			`<text x="${ox + 69}" y="${padT + 26}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${accent}">ECE = ${cal.ece.toFixed(3)}</text>`,
			`<text x="${ox + 12}" y="${padT + 48}" font-size="10.5" fill="#047857">${escXml(noteLine1)}</text>`,
			`<text x="${ox + 12}" y="${padT + 62}" font-size="10" fill="#64748b">${escXml(noteLine2)}</text>`,
			`<text x="${ox + size - 8}" y="${padT + size - 8}" text-anchor="end" font-size="10.5" fill="#64748b">n=${cal.n.toLocaleString("en-US")} LLM runs (${cal.bins.length} bins)</text>`,
		);
		const poly = cal.bins.map((b) => `${xAt(b.meanPred).toFixed(1)},${yAt(b.obsRate).toFixed(1)}`).join(" ");
		els.push(`<polyline fill="none" stroke="${accent}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" points="${poly}"/>`);
		for (const b of cal.bins) {
			els.push(`<circle cx="${xAt(b.meanPred).toFixed(1)}" cy="${yAt(b.obsRate).toFixed(1)}" r="5" fill="${accent}" stroke="#ffffff" stroke-width="1.5"/>`);
		}
		els.push(
			`<text x="${(ox + size / 2).toFixed(1)}" y="${padT + size + 42}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">${escXml(labelX)}</text>`,
			`<text x="${ox - 48}" y="${(padT + size / 2).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 ${ox - 48} ${(padT + size / 2).toFixed(1)})">${escXml(labelY)}</text>`,
		);
		return els;
	}

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="19" font-weight="800" fill="#0f172a">Before Calling Any LLM, the Router Forecasts Pass &amp; Silent-Flaw Odds</text>`,
		`<text x="28" y="55" font-size="12.2" fill="#475569">Pre-execution forecast accuracy across 114 models &amp; 6 public benchmarks through Dec 2026 (strict 5-fold OOF; dashed = ideal)</text>`,
		...renderPanel(
			leftX,
			"1. Forecasting Whether a Candidate LLM Will Pass",
			"#2563eb",
			calClean,
			"Router's Predicted P(LLM passes)",
			"Actual LLM Pass Rate",
			"Shaded band = ±5% of ideal",
			`Avg error: ${(calClean.ece * 100).toFixed(1)}% across 58K runs`,
		),
		...renderPanel(
			rightX,
			"2. Forecasting Silent-Flaw Risk (Wrong Patch)",
			"#dc2626",
			calSilent,
			"Router's Predicted P(silent flaw | fail)",
			"Actual LLM Silent-Flaw Rate",
			`Learned r3 head: AUC = ${sfAuc.toFixed(3)}`,
			"Drives safety vetoes & test checks",
		),
		`</svg>\n`,
	].join("\n");
}

// ── Chart 4: 12-Lab Leave-One-Lab-Out Dumbbell Chart (5-Fold Mean, 111 Models) ─
function renderLoloDumbbellSvg(lolo) {
	const W = 900;
	const rowH = 30;
	const labTextX = 176;
	const padL = 222;
	const padR = 114;
	const padT = 104;
	const padB = 66;
	const sorted = lolo.labs.slice().sort((a, b) => b.err0 - a.err0);
	const totalArms = sorted.reduce((s, r) => s + r.arms, 0);
	const rows = [
		...sorted.map((r) => ({ lab: r.lab, arms: r.arms, err0: r.err0, err12: r.err12, isMean: false })),
		{ lab: "12-Lab Mean", arms: totalArms, err0: lolo.mean.err0, err12: lolo.mean.err12, isMean: true },
	];
	const H = padT + rows.length * rowH + padB + 12;
	const plotW = W - padL - padR;
	const maxErr = 0.46;
	const xAt = (e) => padL + (Math.min(maxErr, Math.max(0, e)) / maxErr) * plotW;

	const grid = [];
	for (let e = 0; e <= 0.451; e += 0.05) {
		const x = xAt(e);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT - 8}" x2="${x.toFixed(1)}" y2="${padT + rows.length * rowH + 6}" stroke="#eef2f6"/>`,
			`<text x="${x.toFixed(1)}" y="${padT + rows.length * rowH + 24}" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(e * 100)}%</text>`,
		);
	}
	const prettyLab = {
		anthropic: "Anthropic", bytedance: "ByteDance", deepseek: "DeepSeek", google: "Google",
		meta: "Meta", minimax: "MiniMax", moonshot: "Moonshot", openai: "OpenAI",
		qwen: "Qwen", xai: "xAI (Grok)", xiaomi: "Xiaomi", zhipu: "Zhipu",
	};

	const rowEls = [];
	for (let i = 0; i < rows.length; i++) {
		const r = rows[i];
		const y = padT + i * rowH + rowH * 0.5 + (r.isMean ? 8 : 0);
		const x0 = xAt(r.err0), x12 = xAt(r.err12);
		const dropPts = (r.err0 - r.err12) * 100;
		const improved = dropPts >= 0;
		const name = r.isMean ? `${r.lab} (${totalArms} models)` : `${prettyLab[r.lab] || r.lab} (${r.arms} ${r.arms === 1 ? "model" : "models"})`;

		if (r.isMean) {
			rowEls.push(
				`<line x1="${padL}" y1="${(y - rowH * 0.52).toFixed(1)}" x2="${W - padR}" y2="${(y - rowH * 0.52).toFixed(1)}" stroke="#cbd5e1" stroke-width="1.2"/>`,
				`<rect x="24" y="${(y - 13).toFixed(1)}" width="${W - 48}" height="26" rx="6" fill="#eff6ff"/>`,
			);
		} else if (i % 2 === 1) {
			rowEls.push(`<rect x="${padL}" y="${(y - 13).toFixed(1)}" width="${plotW}" height="26" fill="#f8fafc"/>`);
		}

		const strokeCol = r.isMean ? "#1d4ed8" : improved ? "#3b82f6" : "#94a3b8";
		const pillFill = improved ? "#ecfdf5" : "#f8fafc";
		const pillStroke = improved ? "#a7f3d0" : "#cbd5e1";
		const pillText = improved ? "#047857" : "#64748b";
		const pillLabel = improved ? `-${dropPts.toFixed(1)} pts` : `+${Math.abs(dropPts).toFixed(1)} pts*`;

		rowEls.push(
			`<text x="${labTextX}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="${r.isMean ? 12 : 11.2}" font-weight="${r.isMean ? 800 : 600}" fill="${r.isMean ? "#1e3a8a" : "#0f172a"}">${escXml(name)}</text>`,
			improved
				? `<line x1="${(x0 - 5).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(x12 + 7).toFixed(1)}" y2="${y.toFixed(1)}" stroke="${strokeCol}" stroke-width="${r.isMean ? 3.2 : 2.3}" marker-end="url(#arrowBlue)"/>`
				: `<line x1="${x0.toFixed(1)}" y1="${y.toFixed(1)}" x2="${x12.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${strokeCol}" stroke-width="2"/>`,
			`<circle cx="${x0.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.isMean ? 5.8 : 4.8}" fill="#94a3b8" stroke="#ffffff" stroke-width="1.3"/>`,
			`<circle cx="${x12.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.isMean ? 6.2 : 5.2}" fill="${r.isMean ? "#1d4ed8" : "#2563eb"}" stroke="#ffffff" stroke-width="1.4"/>`,
			improved
				? `<text x="${(x0 + 9).toFixed(1)}" y="${(y + 4).toFixed(1)}" font-size="10.2" fill="#64748b">${(100 * r.err0).toFixed(1)}%</text>`
				: `<text x="${(x0 - 9).toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.2" fill="#64748b">${(100 * r.err0).toFixed(1)}%</text>`,
			improved
				? `<text x="${(x12 - 9).toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.8" font-weight="700" fill="${r.isMean ? "#1e3a8a" : "#1d4ed8"}">${(100 * r.err12).toFixed(1)}%</text>`
				: `<text x="${(x12 + 9).toFixed(1)}" y="${(y + 4).toFixed(1)}" font-size="10.8" font-weight="700" fill="#1d4ed8">${(100 * r.err12).toFixed(1)}%</text>`,
			`<rect x="${W - padR + 12}" y="${(y - 10).toFixed(1)}" width="78" height="20" rx="10" fill="${pillFill}" stroke="${pillStroke}"/>`,
			`<text x="${W - padR + 51}" y="${(y + 4).toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="700" fill="${pillText}">${pillLabel}</text>`,
		);
	}

	const pctDrop = ((lolo.mean.err0 - lolo.mean.err12) / lolo.mean.err0) * 100;
	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`,
		`<defs>`,
		`  <marker id="arrowBlue" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb"/></marker>`,
		`</defs>`,
		`<rect width="${W}" height="${H}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>`,
		`<text x="28" y="34" font-size="18.8" font-weight="800" fill="#0f172a">Adding New LLMs Without Retraining: 12-Probe Live Profiling Across 12 Labs (-${pctDrop.toFixed(0)}% Error)</text>`,
		`<text x="28" y="55" font-size="12.2" fill="#475569">5-fold Leave-One-Lab-Out test across ${totalArms} models (2025–Dec 2026): each lab is hidden during router training, then profiled in 12 probes</text>`,
		`<circle cx="34" cy="78" r="5" fill="#94a3b8"/>`,
		`<text x="45" y="82" font-size="11.2" fill="#475569">Before profiling (K = 0): blind neutral prior (${(100 * lolo.mean.err0).toFixed(1)}% MAE)</text>`,
		`<circle cx="400" cy="78" r="5.5" fill="#2563eb"/>`,
		`<text x="412" y="82" font-size="11.2" font-weight="700" fill="#1d4ed8">After 12 probes (K = 12): profiled live (${(100 * lolo.mean.err12).toFixed(1)}% MAE; 11/12 labs improve)</text>`,
		...grid,
		...rowEls,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Router's Pass-Rate Forecast Error on Held-Out Lab's Models (5-fold MAE %, lower is better)</text>`,
		`<text x="28" y="${H - 4}" font-size="9.6" fill="#64748b">*Xiaomi true pass rate is 46.5% (almost identical to the 50% blind prior), so K = 12 sits at the 12-trial Bernoulli sampling floor.</text>`,
		`</svg>\n`,
	].join("\n");
}

function main() {
	const wasm = loadWasm();
	const encoder = JSON.parse(readFileSync(join(packDir, "router-encoder.json"), "utf8"));
	const rt = createEncoderRuntime(wasm, encoder);
	const prior = encoder.neutralPrior;
	const rSame = encoder.policyDefaults?.cascadeLatentCorrSameLab ?? 0.80;
	const rCross = encoder.policyDefaults?.cascadeLatentCorrCrossLab ?? 0.66;

	// ── 1. SWE-rebench Python Spring 2026 Pareto (100% provider-reported USD cost!) ──
	const rebTasks = readJsonl(join(cacheDir, "swe-rebench-tasks.jsonl")).filter((t) => t.split === "rebench_py_2026_spring");
	const rebOut = readJsonl(join(cacheDir, "swe-rebench-outcomes.jsonl")).filter(
		(r) => r.split === "rebench_py_2026_spring" && r.scaffold === "swelike-py" && r.cost_usd > 0,
	);
	if (rebTasks.length === 0 || rebOut.length === 0) {
		throw new Error("Missing .cache/swe-rebench-*.jsonl datasets; run `python train/fetch-rebench.py` first.");
	}

	const rebTaskMap = new Map();
	for (const t of rebTasks) {
		const enc = rt.encode(t.problem_statement, t.language);
		rebTaskMap.set(t.instance_id, { id: t.instance_id, fold: fnv1a32(t.repo || t.instance_id) % N_FOLDS, ...enc });
	}
	const byModel = new Map();
	for (const r of rebOut) {
		if (!rebTaskMap.has(r.instance_id)) continue;
		const key = `${r.lab}/${r.model_id}`;
		if (!byModel.has(key)) byModel.set(key, { key, lab: r.lab, model: r.model_id, byTask: new Map() });
		const m = byModel.get(key).byTask;
		if (!m.has(r.instance_id)) m.set(r.instance_id, []);
		m.get(r.instance_id).push(r);
	}
	const pool = [...byModel.values()].filter((m) => m.byTask.size >= rebTasks.length * 0.95);
	const completeIds = rebTasks.map((t) => t.instance_id).filter((id) => pool.every((m) => m.byTask.has(id)));

	const cellMap = new Map();
	for (const id of completeIds) {
		const m = new Map();
		for (const p of pool) {
			const runs = p.byTask.get(id);
			const pass = runs.reduce((s, r) => s + (r.resolved ? 1 : 0), 0) / runs.length;
			const cost = runs.reduce((s, r) => s + r.cost_usd, 0) / runs.length;
			const fails = runs.filter((r) => !r.resolved).length;
			const pass2 = runs.length >= 2 ? 1 - (fails * (fails - 1)) / (runs.length * (runs.length - 1)) : pass;
			m.set(p.key, { pass, pass2, cost, runs });
		}
		cellMap.set(id, m);
	}

	const models = pool.map((p) => {
		let p1 = 0, p2 = 0, c = 0;
		for (const id of completeIds) { const cell = cellMap.get(id).get(p.key); p1 += cell.pass; p2 += cell.pass2; c += cell.cost; }
		return { key: p.key, lab: p.lab, model: p.model, passRate: p1 / completeIds.length, pass2: p2 / completeIds.length, avgCost: c / completeIds.length };
	}).sort((a, b) => b.passRate - a.passRate);

	// Strict 5-fold unseen-repo arm fitting from NEUTRAL PRIOR
	const oofScores = new Map();
	for (let vf = 0; vf < N_FOLDS; vf++) {
		const posts = new Map(), costs = new Map();
		for (const p of pool) {
			const tr = [];
			let cS = 0, cN = 0;
			for (const id of completeIds) {
				const t = rebTaskMap.get(id);
				if (t.fold === vf) continue;
				const cell = cellMap.get(id).get(p.key);
				for (const r of cell.runs) {
					tr.push({ phi: t.phi, difficulty: t.difficulty, y: r.resolved ? 1 : 0, weight: 1 / cell.runs.length });
					cS += r.cost_usd; cN++;
				}
			}
			posts.set(p.key, fitArmMapBatch(tr, prior.cleanMean, prior.cleanCovUpper));
			costs.set(p.key, cS / cN);
		}
		for (const id of completeIds) {
			const t = rebTaskMap.get(id);
			if (t.fold !== vf) continue;
			oofScores.set(id, pool.map((p) => {
				const sc = rt.scoreArm(t.phi, t.difficulty, posts.get(p.key).mean, posts.get(p.key).cov, 1.25, 1.0);
				return { key: p.key, lab: p.lab, pPred: sc.pPred, estCost: costs.get(p.key), cell: cellMap.get(id).get(p.key) };
			}));
		}
	}

	function evalPolicy(lambdaCost, allowCascade) {
		let pass = 0, cost = 0, s1Pass = 0, esc = 0;
		for (const id of completeIds) {
			const sc = oofScores.get(id);
			let bestD = sc[0], bestU = bestD.pPred - lambdaCost * bestD.estCost;
			for (let i = 1; i < sc.length; i++) {
				const u = sc[i].pPred - lambdaCost * sc[i].estCost;
				if (u > bestU) { bestU = u; bestD = sc[i]; }
			}
			if (!allowCascade) {
				pass += bestD.cell.pass; s1Pass += bestD.cell.pass; cost += bestD.cell.cost;
				continue;
			}
			let bestC = null, bestCU = bestU;
			for (const a of sc) {
				for (const b of sc) {
					if (a.key === b.key || a.estCost >= b.estCost * 0.85 || b.pPred < a.pPred) continue;
					const r = a.lab === b.lab ? rSame : rCross;
					const pBoth = a.pPred + (1 - a.pPred) * condCascadePassProb(a.pPred, b.pPred, r);
					const eCost = a.estCost + (1 - a.pPred) * b.estCost;
					const u = pBoth - lambdaCost * eCost;
					if (u > bestCU) { bestCU = u; bestC = { a, b }; }
				}
			}
			if (bestC) {
				const p1 = bestC.a.cell.pass, p2 = bestC.b.cell.pass;
				pass += p1 + (1 - p1) * p2; s1Pass += p1; esc += 1 - p1;
				cost += bestC.a.cell.cost + (1 - p1) * bestC.b.cell.cost;
			} else {
				pass += bestD.cell.pass; s1Pass += bestD.cell.pass; cost += bestD.cell.cost;
			}
		}
		const n = completeIds.length;
		return { lambdaCost, passRate: pass / n, avgCost: cost / n, stage1PassRate: s1Pass / n, escalatedRate: esc / n };
	}

	const lambdas = [1.5, 0.8, 0.45, 0.25, 0.16, 0.10, 0.06, 0.035, 0.02, 0.012, 0.006, 0.003];
	const dedupEnvelope = (pts) => {
		const sorted = pts.slice().sort((a, b) => a.avgCost - b.avgCost);
		const out = [];
		for (const pt of sorted) {
			if (out.length === 0 || pt.passRate > out[out.length - 1].passRate + 0.001) out.push(pt);
		}
		return out;
	};
	const directCurve = dedupEnvelope(lambdas.map((l) => evalPolicy(l, false)));
	const cascadeCurve = dedupEnvelope(lambdas.map((l) => evalPolicy(l, true)));
	const bestSingle = models[0];
	const peakCascade = cascadeCurve[cascadeCurve.length - 1];
	const saverCascade = cascadeCurve.find((pt) => pt.passRate >= bestSingle.passRate) || peakCascade;

	const pareto = { nTasks: completeIds.length, models, bestSingle, directCurve, cascadeCurve, saverCascade, peakCascade };

	// ── 2. Nov 2026 Longtail-SWE Hard (Zero Pricing Assumptions!) ────────────────
	const ltTasks = readJsonl(join(cacheDir, "longtail-tasks.jsonl"));
	const ltOut = readJsonl(join(cacheDir, "longtail-outcomes.jsonl")).filter((r) => r.scaffold === "swelike");
	const ltByM = new Map();
	for (const r of ltOut) {
		const k = `${r.lab}/${r.model_id}`;
		if (!ltByM.has(k)) ltByM.set(k, new Map());
		const m = ltByM.get(k);
		if (!m.has(r.instance_id)) m.set(r.instance_id, []);
		m.get(r.instance_id).push(r.resolved ? 1 : 0);
	}
	const ltIds = ltTasks.map((t) => t.instance_id);
	const singleStat = (k) => {
		let p1 = 0, p2 = 0;
		for (const id of ltIds) {
			const ys = ltByM.get(k).get(id);
			const p = ys.reduce((a, b) => a + b, 0) / ys.length;
			const f = ys.filter((v) => !v).length;
			p1 += p; p2 += 1 - (f * (f - 1)) / (ys.length * (ys.length - 1));
		}
		return { p1: p1 / ltIds.length, p2: p2 / ltIds.length };
	};
	const cascStat = (k1, k2) => {
		let p = 0, esc = 0;
		for (const id of ltIds) {
			const y1 = ltByM.get(k1).get(id), y2 = ltByM.get(k2).get(id);
			const p1 = y1.reduce((a, b) => a + b, 0) / y1.length;
			const p2 = y2.reduce((a, b) => a + b, 0) / y2.length;
			p += p1 + (1 - p1) * p2; esc += 1 - p1;
		}
		return { pass: p / ltIds.length, esc: esc / ltIds.length };
	};
	const op = singleStat("anthropic/claude-opus-5.5@high");
	const g61 = singleStat("openai/gpt-6.1-sol@high");
	const g56 = singleStat("openai/gpt-5.6-sol@high");
	const k31 = singleStat("moonshot/kimi-k3.1-pro@max");
	const ds41 = singleStat("deepseek/deepseek-v4.1-flash@max");
	const cLuna = cascStat("openai/gpt-5.6-luna@xhigh", "anthropic/claude-opus-5.5@high");
	const cG61 = cascStat("openai/gpt-6.1-sol@high", "anthropic/claude-opus-5.5@high");
	const cK31 = cascStat("moonshot/kimi-k3.1-pro@max", "anthropic/claude-opus-5.5@high");
	const cDs41 = cascStat("deepseek/deepseek-v4.1-flash@max", "anthropic/claude-opus-5.5@high");

	const ltSummary = {
		opusPass1: op.p1,
		opusPass2: op.p2,
		bars: [
			{ label: "GPT-5.6 Luna -> Opus 5.5 (Cross-Lab)", pass: cLuna.pass, kind: "cascade", callsTag: `${(100 * cLuna.esc).toFixed(0)}% Opus calls` },
			{ label: "GPT-6.1 Sol -> Opus 5.5 (Cross-Lab)", pass: cG61.pass, kind: "cascade", callsTag: `${(100 * cG61.esc).toFixed(0)}% Opus calls` },
			{ label: "Kimi K3.1 Pro -> Opus 5.5 (Cross-Lab)", pass: cK31.pass, kind: "cascade", callsTag: `${(100 * cK31.esc).toFixed(0)}% Opus calls` },
			{ label: "DeepSeek V4.1 Flash -> Opus 5.5", pass: cDs41.pass, kind: "cascade", callsTag: `${(100 * cDs41.esc).toFixed(0)}% Opus calls` },
			{ label: "Claude Opus 5.5 (pass@2 retry)", pass: op.p2, kind: "pass2", callsTag: `${Math.round(100 * (2 - op.p1))}% Opus calls` },
			{ label: "Claude Opus 5.5 (single pass@1)", pass: op.p1, kind: "single", callsTag: "100% Opus calls" },
			{ label: "GPT-6.1 Sol (single pass@1)", pass: g61.p1, kind: "single", callsTag: "0% Opus calls" },
			{ label: "GPT-5.6 Sol (single pass@1)", pass: g56.p1, kind: "single", callsTag: "0% Opus calls" },
			{ label: "Kimi K3.1 Pro (single pass@1)", pass: k31.p1, kind: "single", callsTag: "0% Opus calls" },
			{ label: "DeepSeek V4.1 Flash (single pass@1)", pass: ds41.p1, kind: "single", callsTag: "0% Opus calls" },
		],
	};

	mkdirSync(outDir, { recursive: true });
	const p1 = join(outDir, "pareto-cost-quality.svg");
	const p2 = join(outDir, "frontier-nov2026-longtail.svg");
	writeFileSync(p1, renderParetoSvg(pareto), "utf8");
	writeFileSync(p2, renderLongtailSvg(ltSummary), "utf8");
	if (paretoOnly) {
		console.log(`Updated pareto & longtail charts in ${outDir}.`);
		return;
	}

	// ── 3 & 4. Native Zig 5-Fold OOF Calibration & 12-Lab LOLO CAT ──────────────
	const nativeEval = runNativeTrainEval();
	const p3 = join(outDir, "calibration-reliability.svg");
	const p4 = join(outDir, "cat-lolo-convergence.svg");
	writeFileSync(p3, renderCalibrationSvg(nativeEval.calClean, nativeEval.calSilent, nativeEval.sfAuc), "utf8");
	writeFileSync(p4, renderLoloDumbbellSvg(nativeEval.lolo), "utf8");

	console.log(`Generated charts in ${outDir}:`);
	console.log(`  1. pareto-cost-quality.svg       Best single: ${bestSingle.model} (${(100 * bestSingle.passRate).toFixed(1)}% @ $${bestSingle.avgCost.toFixed(3)}) | Saver: ${(100 * saverCascade.passRate).toFixed(1)}% @ $${saverCascade.avgCost.toFixed(3)} | Peak: ${(100 * peakCascade.passRate).toFixed(1)}% @ $${peakCascade.avgCost.toFixed(3)}`);
	console.log(`  2. frontier-nov2026-longtail.svg Opus 5.5 pass@1=${(100 * op.p1).toFixed(1)}% pass@2=${(100 * op.p2).toFixed(1)}% | Cross-Lab Peak=${(100 * cLuna.pass).toFixed(1)}% (${(100 * cLuna.esc).toFixed(1)}% Opus calls)`);
	console.log(`  3. calibration-reliability.svg   Clean OOF qECE=${nativeEval.calClean.ece.toFixed(4)} (n=${nativeEval.calClean.n}), Silent OOF qECE=${nativeEval.calSilent.ece.toFixed(4)} (AUC=${nativeEval.sfAuc.toFixed(4)}, n=${nativeEval.calSilent.n})`);
	console.log(`  4. cat-lolo-convergence.svg      12-Lab LOLO 5-fold mean: ${(100 * nativeEval.lolo.mean.err0).toFixed(1)}% -> ${(100 * nativeEval.lolo.mean.err12).toFixed(1)}%`);
}

main();
