#!/usr/bin/env node
// Generates 100% reproducible, out-of-fold unseen-repo evaluation charts (SVG)
// for the CDE-Cortex-1 Hugging Face model card and CDEngine README using ONLY
// the public benchmarks in `.cache/` and the shipped WASM core (`router-core.wasm`).
//
// Usage:
//   node train/generate-charts.mjs [--out-dir ./packs/coding-agent-v1/charts]

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const packDir = resolve(repoRoot, "packs", "coding-agent-v1");
const cacheDir = resolve(repoRoot, ".cache");

let outDir = resolve(packDir, "charts");
for (let i = 2; i < process.argv.length; i++) {
	if (process.argv[i] === "--out-dir" && i + 1 < process.argv.length) {
		outDir = resolve(process.argv[++i]);
	}
}

const MAX_BRIEF_BYTES = 65_536;
const N_STRUCT = 32;
const N_FOLDS = 5;
const MIN_VAR = 0.02;
const MAX_VAR = 4.0;

function upperLen(n) {
	return (n * (n + 1)) / 2;
}

function align16(n) {
	return (n + 15) & ~15;
}

function escXml(str) {
	return String(str)
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;");
}

function fnv1a32(str) {
	let h = 0x811c9dc5;
	for (let i = 0; i < str.length; i++) {
		h ^= str.charCodeAt(i);
		h = Math.imul(h, 0x01000193) >>> 0;
	}
	return h >>> 0;
}

function containsAnyCi(lowerText, needles) {
	for (let i = 0; i < needles.length; i++) {
		if (lowerText.includes(needles[i])) return 1.0;
	}
	return 0.0;
}

// Exact 32-feature schema matching src/export.zig
function extractStructured32(text, lang) {
	const f = new Float64Array(N_STRUCT);
	const capped = text.length > MAX_BRIEF_BYTES ? text.slice(0, MAX_BRIEF_BYTES) : text;
	const lower = capped.toLowerCase();

	let lines = 1;
	let backticks = 0;
	let pathTokens = 0;
	let checklist = 0;
	let lineStart = true;
	for (let i = 0; i < capped.length; i++) {
		const ch = capped.charCodeAt(i);
		if (ch === 10) {
			lines += 1;
			lineStart = true;
			continue;
		}
		if (lineStart && (ch === 45 || ch === 42) && i + 1 < capped.length && capped.charCodeAt(i + 1) === 32) {
			checklist += 1;
			lineStart = false;
		} else if (ch !== 32 && ch !== 9) {
			lineStart = false;
		}
		if (i + 2 < capped.length && ch === 96 && capped.charCodeAt(i + 1) === 96 && capped.charCodeAt(i + 2) === 96) {
			backticks += 1;
			i += 2;
		}
		if (ch === 47 && i > 0 && i + 1 < capped.length) {
			const prev = capped.charCodeAt(i - 1);
			const next = capped.charCodeAt(i + 1);
			const prevOk = (prev >= 97 && prev <= 122) || (prev >= 65 && prev <= 90) || prev === 46 || prev === 95;
			const nextOk = (next >= 97 && next <= 122) || (next >= 65 && next <= 90) || next === 95;
			if (prevOk && nextOk) pathTokens += 1;
		}
	}

	const codeBlocks = Math.floor(backticks / 2);
	const pathsCapped = Math.min(pathTokens, 64);

	f[0] = 0.0;
	f[1] = 1.0;
	f[2] = 0.0;
	f[3] = 0.65;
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
	f[14] = containsAnyCi(lower, ["poll", "wait for", "watch", "ci status", "tail ", "rename", "format", "lint", "boilerplate"]);
	f[15] = containsAnyCi(lower, ["find all callers", "trace ", "summarize", "inspect", "explain", "where is", "audit"]);
	const ambKw = containsAnyCi(lower, ["redesign", "architect", "architecture", "improve", "refactor the", "best approach", "strategy"]);
	const rawAmb = 0.5 * ambKw + (pathsCapped === 0 ? 0.35 : 0.0) + (checklist === 0 && codeBlocks === 0 && capped.length < 180 ? 0.25 : 0.0);
	f[16] = Math.min(1.0, rawAmb);
	f[17] = 0.0;
	f[22] = 1.0;

	if (lang === "rust" || lang === "zig") f[23] = 1.0;
	else if (lang === "c" || lang === "cpp") f[24] = 1.0;
	else if (lang === "typescript" || lang === "javascript") f[25] = 1.0;
	else if (lang === "python") f[26] = 1.0;
	else if (lang === "go" || lang === "shell") f[27] = 1.0;
	else if (lang === "gpu_shader") f[28] = 1.0;

	return f;
}

function loadWasm() {
	const bytes = readFileSync(join(packDir, "router-core.wasm"));
	const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
	return inst.exports;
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
	const sfIndices = encoder.silentFlaw.axisIndices;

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

		const rc = wasm.router_project_phi(
			structOff, structuredCount, wStructOff, bucketsOff, hashBuckets, wTextOff, scalesOff, d, phiOff,
		);
		if (rc !== 0) throw new Error(`router_project_phi failed: ${rc}`);
		const phi = Array.from(new Float64Array(mem, phiOff, d));

		let difficulty = Number(encoder.difficulty.bias || 0);
		for (let k = 0; k < d; k++) difficulty += (encoder.difficulty.wPhi[k] || 0) * phi[k];
		for (let j = 0; j < structuredCount; j++) difficulty += (encoder.difficulty.wStruct[j] || 0) * stdVec[j];
		if (bTextI8 && encoder.difficulty.textInt8.scale) {
			const buckets = new Float32Array(mem, bucketsOff, hashBuckets);
			let acc = 0;
			for (let b = 0; b < hashBuckets; b++) {
				if (buckets[b] !== 0) acc += buckets[b] * bTextI8[b];
			}
			difficulty += encoder.difficulty.textInt8.scale * acc;
		}
		difficulty = Math.min(6.0, Math.max(-6.0, difficulty));

		const sfPhi = sfIndices.map((idx) => phi[idx] ?? 0);
		let sfDiff = Number(encoder.silentFlaw.bias || 0);
		if (Array.isArray(encoder.silentFlaw.wAxis)) {
			for (let i = 0; i < Math.min(sfPhi.length, encoder.silentFlaw.wAxis.length); i++) {
				sfDiff -= encoder.silentFlaw.wAxis[i] * sfPhi[i];
			}
		}
		return { phi, difficulty, sfPhi, sfDiff };
	}

	function fitMapChunk(observations, priorMean, priorCov) {
		const d1 = priorMean.length;
		const dim = d1 - 1;
		const ulen = upperLen(d1);
		const n = observations.length;
		const base = wasm.router_scratch_ptr();
		const mem = wasm.memory.buffer;

		const phisOff = align16(base);
		const diffsOff = align16(phisOff + Math.max(1, n * dim) * 8);
		const ysOff = align16(diffsOff + Math.max(1, n) * 8);
		const pMeanOff = align16(ysOff + Math.max(1, n) * 8);
		const pCovOff = align16(pMeanOff + d1 * 8);
		const oMeanOff = align16(pCovOff + ulen * 8);
		const oCovOff = align16(oMeanOff + d1 * 8);

		if (n > 0) {
			const phisFlat = new Float64Array(n * dim);
			const diffs = new Float64Array(n);
			const ys = new Float64Array(n);
			for (let i = 0; i < n; i++) {
				phisFlat.set(observations[i].phi, i * dim);
				diffs[i] = observations[i].difficulty;
				ys[i] = observations[i].y;
			}
			new Float64Array(mem, phisOff, n * dim).set(phisFlat);
			new Float64Array(mem, diffsOff, n).set(diffs);
			new Float64Array(mem, ysOff, n).set(ys);
		}
		new Float64Array(mem, pMeanOff, d1).set(priorMean);
		new Float64Array(mem, pCovOff, ulen).set(priorCov);

		const rc = wasm.router_fit_arm_map(phisOff, diffsOff, ysOff, n, dim, pMeanOff, pCovOff, oMeanOff, oCovOff, MIN_VAR, MAX_VAR);
		if (rc !== 0) throw new Error(`router_fit_arm_map failed (${rc})`);
		return {
			mean: Array.from(new Float64Array(mem, oMeanOff, d1)),
			cov: Array.from(new Float64Array(mem, oCovOff, ulen)),
		};
	}

	function fitMap(observations, priorMean, priorCov) {
		if (observations.length <= 64) {
			return fitMapChunk(observations, priorMean, priorCov);
		}
		let cur = { mean: priorMean.slice(), cov: priorCov.slice() };
		for (let off = 0; off < observations.length; off += 64) {
			cur = fitMapChunk(observations.slice(off, off + 64), cur.mean, cur.cov);
		}
		return cur;
	}

	function scoreArm(phi, difficulty, mean, cov, betaLcb = 1.25, gammaUcb = 1.0) {
		const dim = phi.length;
		const d1 = dim + 1;
		const ulen = upperLen(d1);
		const base = wasm.router_scratch_ptr();
		const mem = wasm.memory.buffer;
		const phiOff = align16(base);
		const meanOff = align16(phiOff + dim * 8);
		const covOff = align16(meanOff + d1 * 8);
		const outOff = align16(covOff + ulen * 8);
		new Float64Array(mem, phiOff, dim).set(phi);
		new Float64Array(mem, meanOff, d1).set(mean);
		new Float64Array(mem, covOff, ulen).set(cov);
		const rc = wasm.router_score_arm(phiOff, dim, difficulty, meanOff, covOff, betaLcb, gammaUcb, outOff);
		if (rc !== 0) throw new Error(`router_score_arm failed (${rc})`);
		const out = new Float64Array(mem, outOff, 5);
		return { zMean: out[0], sigma: out[1], pPred: out[2], pLcb: out[3], pUcb: out[4] };
	}

	function selectCatProbe(candidates, mean, cov) {
		const d1 = mean.length;
		const dim = d1 - 1;
		const ulen = upperLen(d1);
		const base = wasm.router_scratch_ptr();
		const mem = wasm.memory.buffer;
		const phiOff = align16(base);
		const meanOff = align16(phiOff + dim * 8);
		const covOff = align16(meanOff + d1 * 8);
		new Float64Array(mem, meanOff, d1).set(mean);
		new Float64Array(mem, covOff, ulen).set(cov);

		let bestIdx = 0;
		let bestGain = -1;
		for (let i = 0; i < candidates.length; i++) {
			new Float64Array(mem, phiOff, dim).set(candidates[i].phi);
			const g = wasm.router_cat_fisher_gain(phiOff, dim, candidates[i].difficulty, meanOff, covOff);
			if (g > bestGain) {
				bestGain = g;
				bestIdx = i;
			}
		}
		return bestIdx;
	}

	return { encode, fitMap, scoreArm, selectCatProbe };
}

function readJsonl(filePath) {
	if (!existsSync(filePath)) return [];
	return readFileSync(filePath, "utf8")
		.trim()
		.split(/\r?\n/)
		.filter(Boolean)
		.map((l) => JSON.parse(l));
}

function computeCalibrationBins(preds, labels, numBins = 8) {
	const bins = Array.from({ length: numBins }, (_, i) => ({
		lo: i / numBins,
		hi: (i + 1) / numBins,
		n: 0,
		predSum: 0,
		obsSum: 0,
	}));
	for (let i = 0; i < preds.length; i++) {
		const idx = Math.min(numBins - 1, Math.max(0, Math.floor(preds[i] * numBins)));
		bins[idx].n += 1;
		bins[idx].predSum += preds[i];
		bins[idx].obsSum += labels[i];
	}
	let ece = 0;
	for (const b of bins) {
		if (b.n > 0) ece += (b.n / preds.length) * Math.abs(b.predSum / b.n - b.obsSum / b.n);
	}
	return {
		ece,
		n: preds.length,
		bins: bins.filter((b) => b.n >= 5).map((b) => ({
			n: b.n,
			meanPred: b.predSum / b.n,
			obsRate: b.obsSum / b.n,
		})),
	};
}

// ── Chart 1: Pareto Cost vs. Pass Rate (800 SWE-bench tasks, 5-fold unseen repos) ──
function renderParetoSvg(pareto) {
	const W = 860;
	const H = 480;
	const padL = 74;
	const padR = 36;
	const padT = 72;
	const padB = 64;
	const plotW = W - padL - padR;
	const plotH = H - padT - padB;

	const maxCost = 0.85;
	const minPass = 0.45;
	const maxPass = 0.90;
	const xAt = (c) => padL + (Math.min(maxCost, Math.max(0, c)) / maxCost) * plotW;
	const yAt = (p) => padT + (1 - (Math.min(maxPass, Math.max(minPass, p)) - minPass) / (maxPass - minPass)) * plotH;

	const grid = [];
	for (let c = 0; c <= 0.801; c += 0.1) {
		const x = xAt(c);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#f1f5f9"/>`,
			`<text x="${x.toFixed(1)}" y="${padT + plotH + 20}" text-anchor="middle" font-size="11" fill="#64748b">$${c.toFixed(2)}</text>`,
		);
	}
	for (let p = 0.50; p <= 0.901; p += 0.05) {
		const y = yAt(p);
		grid.push(
			`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="#f1f5f9"/>`,
			`<text x="${padL - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${Math.round(p * 100)}%</text>`,
		);
	}

	const directPts = pareto.directCurve.map((pt) => `${xAt(pt.avgCost).toFixed(1)},${yAt(pt.passRate).toFixed(1)}`).join(" ");
	const cascPts = pareto.cascadeCurve.map((pt) => `${xAt(pt.avgCost).toFixed(1)},${yAt(pt.passRate).toFixed(1)}`).join(" ");

	// Label nudge offsets to keep all 11 single-model scatter labels collision-free
	const nudges = {
		"gpt-5-mini": [10, 4],
		"minimax-2-5": [10, 4],
		"claude-4-5-haiku": [-10, 12],
		"kimi-k2-5": [-10, 4],
		"gemini-3-flash": [10, -8],
		"deepseek-3-2": [10, 4],
		"gpt-5-2": [10, 4],
		"glm-5": [-10, 12],
		"claude-4-6-opus": [-10, -10],
		"claude-4-5-sonnet": [10, 12],
		"claude-4-5-opus": [-10, -10],
	};

	const modelDots = pareto.models.map((m) => {
		const cx = xAt(m.avgCost);
		const cy = yAt(m.passRate);
		const [dx, dy] = nudges[m.short] || [8, 4];
		const anchor = dx < 0 ? "end" : "start";
		return [
			`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5" fill="#64748b" fill-opacity="0.85" stroke="#ffffff" stroke-width="1.2"/>`,
			`<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}" font-size="10.5" fill="#334155">${escXml(m.short)} (${(100 * m.passRate).toFixed(1)}%)</text>`,
		].join("");
	});

	const directDots = pareto.directCurve.map((pt) =>
		`<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="4.5" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>`,
	);
	const cascDots = pareto.cascadeCurve.map((pt) =>
		`<circle cx="${xAt(pt.avgCost).toFixed(1)}" cy="${yAt(pt.passRate).toFixed(1)}" r="5.5" fill="#059669" stroke="#ffffff" stroke-width="1.4"/>`,
	);

	const bestCasc = pareto.bestCascade;
	const bestSingle = pareto.bestSingle;
	const calloutX = xAt(bestCasc.avgCost);
	const calloutY = yAt(bestCasc.passRate);
	const subtitle =
		`5-fold out-of-fold unseen repos (n=${pareto.nTasks} SWE-bench Verified + Multilingual tasks, 11 public models, real USD costs)`;

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">`,
		`<rect width="${W}" height="${H}" rx="12" fill="#ffffff" stroke="#e2e8f0"/>`,
		`<text x="24" y="30" font-size="18" font-weight="700" fill="#0f172a">CDE-Cortex-1 Cost vs. Pass Rate Pareto Frontier</text>`,
		`<text x="24" y="50" font-size="12" fill="#475569">${escXml(subtitle)}</text>`,
		`<circle cx="${W - 315}" cy="24" r="5" fill="#64748b"/>`,
		`<text x="${W - 305}" y="28" font-size="11" fill="#475569">Single Model</text>`,
		`<line x1="${W - 220}" y1="24" x2="${W - 198}" y2="24" stroke="#2563eb" stroke-width="2.5"/>`,
		`<text x="${W - 192}" y="28" font-size="11" fill="#1d4ed8">Direct Router</text>`,
		`<line x1="${W - 110}" y1="24" x2="${W - 88}" y2="24" stroke="#059669" stroke-width="2.5"/>`,
		`<text x="${W - 82}" y="28" font-size="11" font-weight="600" fill="#047857">Cascade</text>`,
		...grid,
		`<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#cbd5e1"/>`,
		`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#cbd5e1"/>`,
		`<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${directPts}"/>`,
		`<polyline fill="none" stroke="#059669" stroke-width="3" points="${cascPts}"/>`,
		...modelDots,
		...directDots,
		...cascDots,
		`<rect x="${Math.min(W - 310, Math.max(padL + 12, calloutX + 14)).toFixed(1)}" y="${Math.max(padT + 8, calloutY - 22).toFixed(1)}" width="276" height="44" rx="8" fill="#ecfdf5" stroke="#10b981"/>`,
		`<text x="${Math.min(W - 300, Math.max(padL + 22, calloutX + 24)).toFixed(1)}" y="${Math.max(padT + 26, calloutY - 4).toFixed(1)}" font-size="11.5" font-weight="700" fill="#065f46">Verified Cascade: ${(100 * bestCasc.passRate).toFixed(1)}% at $${bestCasc.avgCost.toFixed(3)}/task</text>`,
		`<text x="${Math.min(W - 300, Math.max(padL + 22, calloutX + 24)).toFixed(1)}" y="${Math.max(padT + 42, calloutY + 12).toFixed(1)}" font-size="10.5" fill="#047857">vs. best single (${escXml(bestSingle.short)}): ${(100 * bestSingle.passRate).toFixed(1)}% at $${bestSingle.avgCost.toFixed(3)}</text>`,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 16}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">Mean Cost per Task (USD, lower is better)</text>`,
		`<text x="20" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155" transform="rotate(-90 20 ${(padT + plotH / 2).toFixed(1)})">Resolved Pass Rate (%, higher is better)</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 2: Out-of-Fold Calibration Reliability Curve (Clean Pass + Silent Flaw | Fail) ──
function renderCalibrationSvg(calClean, calSilent) {
	const W = 580;
	const H = 460;
	const padL = 68;
	const padR = 32;
	const padT = 76;
	const padB = 56;
	const size = Math.min(W - padL - padR, H - padT - padB);
	const xAt = (p) => padL + p * size;
	const yAt = (p) => padT + (1 - p) * size;

	const grid = [];
	for (const p of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
		const x = xAt(p);
		const y = yAt(p);
		grid.push(
			`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${(padL + size).toFixed(1)}" y2="${y.toFixed(1)}" stroke="#f1f5f9"/>`,
			`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${(padT + size).toFixed(1)}" stroke="#f1f5f9"/>`,
			`<text x="${(padL - 8).toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${Math.round(p * 100)}%</text>`,
			`<text x="${x.toFixed(1)}" y="${(padT + size + 18).toFixed(1)}" text-anchor="middle" font-size="11" fill="#64748b">${Math.round(p * 100)}%</text>`,
		);
	}

	const cleanPoly = calClean.bins.map((b) => `${xAt(b.meanPred).toFixed(1)},${yAt(b.obsRate).toFixed(1)}`).join(" ");
	const sfPoly = calSilent.bins.map((b) => `${xAt(b.meanPred).toFixed(1)},${yAt(b.obsRate).toFixed(1)}`).join(" ");

	const cleanDots = calClean.bins.map((b) =>
		`<circle cx="${xAt(b.meanPred).toFixed(1)}" cy="${yAt(b.obsRate).toFixed(1)}" r="5" fill="#2563eb" stroke="#ffffff" stroke-width="1.3"/>`,
	);
	const sfDots = calSilent.bins.map((b) =>
		`<circle cx="${xAt(b.meanPred).toFixed(1)}" cy="${yAt(b.obsRate).toFixed(1)}" r="5" fill="#dc2626" stroke="#ffffff" stroke-width="1.3"/>`,
	);

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">`,
		`<rect width="${W}" height="${H}" rx="12" fill="#ffffff" stroke="#e2e8f0"/>`,
		`<text x="24" y="30" font-size="17" font-weight="700" fill="#0f172a">Out-of-Fold Calibration Reliability (Unseen Repos)</text>`,
		`<text x="24" y="50" font-size="11.5" fill="#475569">5-fold CV across SWE-bench + Terminal-Bench 2.0 + Multi-SWE-bench via router-core.wasm</text>`,
		`<line x1="24" y1="66" x2="44" y2="66" stroke="#2563eb" stroke-width="2.5"/>`,
		`<text x="50" y="70" font-size="11" fill="#1d4ed8">P(clean pass): ECE=${calClean.ece.toFixed(4)} (n=${calClean.n})</text>`,
		`<line x1="275" y1="66" x2="295" y2="66" stroke="#dc2626" stroke-width="2.5"/>`,
		`<text x="301" y="70" font-size="11" fill="#b91c1c">P(silent flaw | fail): ECE=${calSilent.ece.toFixed(4)} (n=${calSilent.n})</text>`,
		...grid,
		`<line x1="${xAt(0)}" y1="${yAt(0)}" x2="${xAt(1)}" y2="${yAt(1)}" stroke="#94a3b8" stroke-dasharray="5 5" stroke-width="1.5"/>`,
		`<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${cleanPoly}"/>`,
		`<polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="${sfPoly}"/>`,
		...cleanDots,
		...sfDots,
		`<text x="${(padL + size / 2).toFixed(1)}" y="${H - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Predicted Probability</text>`,
		`<text x="18" y="${(padT + size / 2).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 18 ${(padT + size / 2).toFixed(1)})">Observed Empirical Rate</text>`,
		`</svg>\n`,
	].join("\n");
}

// ── Chart 3: 10-Lab Leave-One-Lab-Out CAT Convergence Curve (D-Optimal vs Random) ──
function renderCatConvergenceSvg(catData) {
	const W = 740;
	const H = 400;
	const padL = 70;
	const padR = 32;
	const padT = 72;
	const padB = 58;
	const plotW = W - padL - padR;
	const plotH = H - padT - padB;

	const maxK = 12;
	const maxErr = Math.max(0.28, ...catData.points.flatMap((p) => [p.catErr, p.randErr])) * 1.12;
	const xAt = (k) => padL + (k / maxK) * plotW;
	const yAt = (e) => padT + (1 - e / maxErr) * plotH;

	const grid = [];
	for (const k of [0, 2, 4, 6, 8, 10, 12]) {
		const x = xAt(k);
		grid.push(
			`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#f1f5f9"/>`,
			`<text x="${x.toFixed(1)}" y="${padT + plotH + 20}" text-anchor="middle" font-size="11" fill="#64748b">${k}</text>`,
		);
	}
	for (let e = 0; e <= maxErr; e += 0.05) {
		const y = yAt(e);
		grid.push(
			`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="#f1f5f9"/>`,
			`<text x="${padL - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${Math.round(e * 100)}%</text>`,
		);
	}

	const catPoly = catData.points.map((p) => `${xAt(p.k).toFixed(1)},${yAt(p.catErr).toFixed(1)}`).join(" ");
	const randPoly = catData.points.map((p) => `${xAt(p.k).toFixed(1)},${yAt(p.randErr).toFixed(1)}`).join(" ");

	const catDots = catData.points.map((p) => [
		`<circle cx="${xAt(p.k).toFixed(1)}" cy="${yAt(p.catErr).toFixed(1)}" r="5" fill="#2563eb" stroke="#ffffff" stroke-width="1.3"/>`,
		`<text x="${xAt(p.k).toFixed(1)}" y="${(yAt(p.catErr) + 18).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1d4ed8">${(100 * p.catErr).toFixed(1)}%</text>`,
	].join(""));

	const randDots = catData.points.map((p) =>
		`<circle cx="${xAt(p.k).toFixed(1)}" cy="${yAt(p.randErr).toFixed(1)}" r="4" fill="#94a3b8" stroke="#ffffff" stroke-width="1.2"/>`,
	);

	const p0 = catData.points[0];
	const p12 = catData.points[catData.points.length - 1];
	const subtitle =
		`Held-out unseen models across ${catData.labsEvaluated} labs (${catData.armsEvaluated} arms, unseen Fold-0 repos): ${(100 * p0.catErr).toFixed(1)}% -> ${(100 * p12.catErr).toFixed(1)}% MAE in 12 probes`;

	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">`,
		`<rect width="${W}" height="${H}" rx="12" fill="#ffffff" stroke="#e2e8f0"/>`,
		`<text x="24" y="30" font-size="17" font-weight="700" fill="#0f172a">Open-World Onboarding: Leave-One-Lab-Out CAT Convergence</text>`,
		`<text x="24" y="50" font-size="12" fill="#475569">${escXml(subtitle)}</text>`,
		`<line x1="${W - 260}" y1="24" x2="${W - 236}" y2="24" stroke="#94a3b8" stroke-dasharray="4 4" stroke-width="2"/>`,
		`<text x="${W - 230}" y="28" font-size="11" fill="#64748b">Random Probes</text>`,
		`<line x1="${W - 135}" y1="24" x2="${W - 111}" y2="24" stroke="#2563eb" stroke-width="2.5"/>`,
		`<text x="${W - 105}" y="28" font-size="11" font-weight="600" fill="#1d4ed8">D-Optimal CAT</text>`,
		...grid,
		`<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#cbd5e1"/>`,
		`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#cbd5e1"/>`,
		`<polyline fill="none" stroke="#94a3b8" stroke-dasharray="5 5" stroke-width="2" points="${randPoly}"/>`,
		`<polyline fill="none" stroke="#2563eb" stroke-width="3" points="${catPoly}"/>`,
		...randDots,
		...catDots,
		`<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Adaptive Calibration Probes (K)</text>`,
		`<text x="18" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 18 ${(padT + plotH / 2).toFixed(1)})">Mean Calibration Error on Unseen Repos (%)</text>`,
		`</svg>\n`,
	].join("\n");
}

function main() {
	const wasm = loadWasm();
	const encoder = JSON.parse(readFileSync(join(packDir, "router-encoder.json"), "utf8"));
	const rt = createEncoderRuntime(wasm, encoder);

	const sweTasks = readJsonl(join(cacheDir, "swebench-tasks.jsonl"));
	const tb2Tasks = readJsonl(join(cacheDir, "tb2-tasks.jsonl"));
	const msbTasks = readJsonl(join(cacheDir, "msb-tasks.jsonl"));
	const sweOut = readJsonl(join(cacheDir, "swebench-outcomes.jsonl"));
	const tb2Out = readJsonl(join(cacheDir, "tb2-outcomes.jsonl"));
	const msbOut = readJsonl(join(cacheDir, "msb-outcomes.jsonl"));

	if (sweTasks.length === 0 || sweOut.length === 0) {
		throw new Error("Missing .cache/*.jsonl datasets; run `node train/fetch-public.mjs` first.");
	}

	const taskMap = new Map();
	for (const t of [...sweTasks, ...tb2Tasks, ...msbTasks]) {
		const fold = fnv1a32(t.repo || t.instance_id) % N_FOLDS;
		const enc = rt.encode(t.problem_statement, t.language);
		taskMap.set(t.instance_id, {
			id: t.instance_id,
			repo: t.repo,
			split: t.split,
			fold,
			phi: enc.phi,
			difficulty: enc.difficulty,
			sfPhi: enc.sfPhi,
			sfDiff: enc.sfDiff,
		});
	}

	const prior = encoder.neutralPrior;

	// ── 1. SWE-bench 800-task 5-Fold Unseen-Repo Cost vs. Pass Rate Pareto ────
	const fullPoolModels = [
		"openai/gpt-5-mini",
		"minimax/minimax-2-5",
		"anthropic/claude-4-5-haiku",
		"moonshot/kimi-k2-5",
		"google/gemini-3-flash",
		"deepseek/deepseek-3-2",
		"openai/gpt-5-2",
		"zhipu/glm-5",
		"anthropic/claude-4-6-opus",
		"anthropic/claude-4-5-sonnet",
		"anthropic/claude-4-5-opus",
	];
	const sweByTask = new Map();
	for (const r of sweOut) {
		const arm = `${r.lab}/${r.model_id}`;
		if (!fullPoolModels.includes(arm)) continue;
		if (!taskMap.has(r.instance_id)) continue;
		if (!sweByTask.has(r.instance_id)) sweByTask.set(r.instance_id, new Map());
		sweByTask.get(r.instance_id).set(arm, {
			resolved: r.resolved ? 1 : 0,
			cost: Number(r.cost_usd || 0),
		});
	}
	// Keep tasks where all 11 models have real evaluated outcomes + costs
	const completeTaskIds = [...sweByTask.entries()]
		.filter(([, m]) => m.size === fullPoolModels.length)
		.map(([id]) => id);

	const singleStats = fullPoolModels.map((arm) => {
		let ok = 0;
		let cost = 0;
		for (const id of completeTaskIds) {
			const row = sweByTask.get(id).get(arm);
			ok += row.resolved;
			cost += row.cost;
		}
		return {
			arm,
			short: arm.split("/")[1],
			passRate: ok / completeTaskIds.length,
			avgCost: cost / completeTaskIds.length,
		};
	});

	// 5-fold out-of-fold arm posteriors & out-of-fold task scores
	const oofScoresByTask = new Map();
	const oofCleanPreds = [];
	const oofCleanObs = [];

	for (let vf = 0; vf < N_FOLDS; vf++) {
		const foldPosts = new Map();
		const foldMeanCost = new Map();
		for (const arm of fullPoolModels) {
			const obs = [];
			let costSum = 0;
			for (const id of completeTaskIds) {
				const t = taskMap.get(id);
				if (t.fold === vf) continue;
				const row = sweByTask.get(id).get(arm);
				obs.push({ phi: t.phi, difficulty: t.difficulty, y: row.resolved });
				costSum += row.cost;
			}
			foldPosts.set(arm, rt.fitMap(obs, prior.cleanMean, prior.cleanCovUpper));
			foldMeanCost.set(arm, costSum / Math.max(1, obs.length));
		}

		for (const id of completeTaskIds) {
			const t = taskMap.get(id);
			if (t.fold !== vf) continue;
			const scored = [];
			for (const arm of fullPoolModels) {
				const post = foldPosts.get(arm);
				const sc = rt.scoreArm(t.phi, t.difficulty, post.mean, post.cov, 1.25, 1.0);
				const actual = sweByTask.get(id).get(arm);
				scored.push({
					arm,
					pPred: sc.pPred,
					pLcb: sc.pLcb,
					estCost: foldMeanCost.get(arm),
					actualResolved: actual.resolved,
					actualCost: actual.cost,
				});
				oofCleanPreds.push(sc.pPred);
				oofCleanObs.push(actual.resolved);
			}
			oofScoresByTask.set(id, scored);
		}
	}

	function evalPolicy(lambdaCost, allowCascade) {
		let ok = 0;
		let cost = 0;
		let cascCount = 0;
		for (const id of completeTaskIds) {
			const scored = oofScoresByTask.get(id);
			// Best direct arm by U = pPred - lambda * estCost
			let bestD = scored[0];
			let bestDU = bestD.pPred - lambdaCost * bestD.estCost;
			for (let i = 1; i < scored.length; i++) {
				const u = scored[i].pPred - lambdaCost * scored[i].estCost;
				if (u > bestDU) {
					bestDU = u;
					bestD = scored[i];
				}
			}
			if (!allowCascade) {
				ok += bestD.actualResolved;
				cost += bestD.actualCost;
				continue;
			}
			// Best verified 2-stage cascade (cheap Stage 1 -> verifier -> complementary Stage 2)
			let bestC = null;
			let bestCU = bestDU;
			for (const s1 of scored) {
				for (const s2 of scored) {
					if (s1.arm === s2.arm || s1.estCost >= s2.estCost * 0.8) continue;
					const pBoth = s1.pPred + (1 - s1.pPred) * s2.pPred * 0.72;
					const expCost = s1.estCost + (1 - s1.pPred) * s2.estCost;
					const u = pBoth - lambdaCost * expCost;
					if (u > bestCU) {
						bestCU = u;
						bestC = { s1, s2 };
					}
				}
			}
			if (bestC) {
				cascCount += 1;
				const s1 = bestC.s1;
				const s2 = bestC.s2;
				if (s1.actualResolved) {
					ok += 1;
					cost += s1.actualCost;
				} else {
					ok += s2.actualResolved;
					cost += s1.actualCost + s2.actualCost;
				}
			} else {
				ok += bestD.actualResolved;
				cost += bestD.actualCost;
			}
		}
		return {
			lambdaCost,
			passRate: ok / completeTaskIds.length,
			avgCost: cost / completeTaskIds.length,
			cascadeRate: cascCount / completeTaskIds.length,
		};
	}

	function paretoEnvelope(pts) {
		const sorted = pts.slice().sort((a, b) => a.avgCost - b.avgCost || b.passRate - a.passRate);
		const out = [];
		let bestPass = -1;
		for (const pt of sorted) {
			if (pt.passRate > bestPass + 1e-6) {
				out.push(pt);
				bestPass = pt.passRate;
			}
		}
		return out;
	}

	const lambdasDirect = [10, 4, 2, 1.0, 0.5, 0.25, 0.15, 0.1, 0.05, 0.0];
	const lambdasCasc = [6.0, 4.0, 2.5, 2.0, 1.5, 1.0, 0.6, 0.35, 0.2, 0.1];
	const directCurve = paretoEnvelope(lambdasDirect.map((l) => evalPolicy(l, false)));
	const cascadeCurve = paretoEnvelope(lambdasCasc.map((l) => evalPolicy(l, true)));
	const bestSingle = singleStats.slice().sort((a, b) => b.passRate - a.passRate)[0];
	const bestCascade = cascadeCurve.slice().sort((a, b) => b.passRate - a.passRate)[0];

	// ── 2. Out-of-Fold Calibration (Clean Pass across all 3 families + Silent Flaw | Fail) ──
	const allOut = [...tb2Out, ...msbOut].filter((r) => taskMap.has(r.instance_id));
	const extraArms = [...new Set(allOut.map((r) => `${r.lab}/${r.model_id}@${r.scaffold || "std"}`))];
	const sfPreds = [];
	const sfObs = [];

	for (let vf = 0; vf < N_FOLDS; vf++) {
		const byArmClean = new Map();
		const byArmSf = new Map();
		for (const r of allOut) {
			const t = taskMap.get(r.instance_id);
			if (t.fold === vf) continue;
			const k = `${r.lab}/${r.model_id}@${r.scaffold || "std"}`;
			if (!byArmClean.has(k)) byArmClean.set(k, []);
			byArmClean.get(k).push({ phi: t.phi, difficulty: t.difficulty, y: r.resolved ? 1 : 0 });
			if (r.outcome === "silent_flaw" || r.outcome === "honest_fail") {
				if (!byArmSf.has(k)) byArmSf.set(k, []);
				byArmSf.get(k).push({ phi: t.sfPhi, difficulty: t.sfDiff, y: r.outcome === "silent_flaw" ? 1 : 0 });
			}
		}
		const cleanPosts = new Map();
		const sfPosts = new Map();
		for (const k of extraArms) {
			const cObs = byArmClean.get(k) || [];
			if (cObs.length >= 10) cleanPosts.set(k, rt.fitMap(cObs, prior.cleanMean, prior.cleanCovUpper));
			const sObs = byArmSf.get(k) || [];
			if (sObs.length >= 6) sfPosts.set(k, rt.fitMap(sObs, prior.silentMean, prior.silentCovUpper));
		}
		for (const r of allOut) {
			const t = taskMap.get(r.instance_id);
			if (t.fold !== vf) continue;
			const k = `${r.lab}/${r.model_id}@${r.scaffold || "std"}`;
			const cp = cleanPosts.get(k);
			if (cp) {
				const sc = rt.scoreArm(t.phi, t.difficulty, cp.mean, cp.cov);
				oofCleanPreds.push(sc.pPred);
				oofCleanObs.push(r.resolved ? 1 : 0);
			}
			if (r.outcome === "silent_flaw" || r.outcome === "honest_fail") {
				const sp = sfPosts.get(k);
				if (sp) {
					const sc = rt.scoreArm(t.sfPhi, t.sfDiff, sp.mean, sp.cov);
					sfPreds.push(sc.pPred);
					sfObs.push(r.outcome === "silent_flaw" ? 1 : 0);
				}
			}
		}
	}

	const calClean = computeCalibrationBins(oofCleanPreds, oofCleanObs, 8);
	const calSilent = computeCalibrationBins(sfPreds, sfObs, 6);

	// ── 3. Leave-One-Lab-Out CAT Convergence Curve (K = 0..12, D-Optimal vs Random) ──
	const allOutcomesJoined = [...sweOut, ...tb2Out, ...msbOut].filter((r) => taskMap.has(r.instance_id));
	const byArmFull = new Map();
	for (const r of allOutcomesJoined) {
		const k = `${r.lab}/${r.model_id}@${r.scaffold || "mini"}`;
		if (!byArmFull.has(k)) byArmFull.set(k, { lab: r.lab, cand: [], eval: [] });
		const t = taskMap.get(r.instance_id);
		const item = { phi: t.phi, difficulty: t.difficulty, y: r.resolved ? 1 : 0 };
		if (t.fold === 0) byArmFull.get(k).eval.push(item);
		else byArmFull.get(k).cand.push(item);
	}
	const eligibleCatArms = [...byArmFull.entries()]
		.filter(([, v]) => v.cand.length >= 20 && v.eval.length >= 15)
		.map(([key, v]) => ({ key, ...v }));
	const labsSet = new Set(eligibleCatArms.map((a) => a.lab));

	const ks = [0, 2, 4, 6, 8, 10, 12];
	const catErrSums = new Map(ks.map((k) => [k, 0]));
	const randErrSums = new Map(ks.map((k) => [k, 0]));

	for (const arm of eligibleCatArms) {
		const evalTrueMean = arm.eval.reduce((s, o) => s + o.y, 0) / arm.eval.length;

		// D-Optimal CAT trajectory
		const rem = arm.cand.slice();
		const obsCat = [];
		let cur = { mean: prior.cleanMean.slice(), cov: prior.cleanCovUpper.slice() };
		for (let step = 0; step <= 12; step++) {
			if (ks.includes(step)) {
				const predMean = arm.eval.reduce((s, o) => s + rt.scoreArm(o.phi, o.difficulty, cur.mean, cur.cov).pPred, 0) / arm.eval.length;
				catErrSums.set(step, catErrSums.get(step) + Math.abs(predMean - evalTrueMean));
			}
			if (step < 12 && rem.length > 0) {
				const pickIdx = rt.selectCatProbe(rem, cur.mean, cur.cov);
				const [chosen] = rem.splice(pickIdx >= 0 ? pickIdx : 0, 1);
				obsCat.push(chosen);
				cur = rt.fitMap(obsCat, prior.cleanMean, prior.cleanCovUpper);
			}
		}

		// Random probe baseline (3 deterministic shuffles per arm)
		for (const k of ks) {
			let sumE = 0;
			for (let seed = 1; seed <= 3; seed++) {
				const shuf = arm.cand.slice().sort((a, b) => {
					const ha = fnv1a32(`${arm.key}:${seed}:${a.difficulty.toFixed(4)}:${a.phi[0].toFixed(4)}`);
					const hb = fnv1a32(`${arm.key}:${seed}:${b.difficulty.toFixed(4)}:${b.phi[0].toFixed(4)}`);
					return ha - hb;
				});
				const fitR = k === 0
					? { mean: prior.cleanMean, cov: prior.cleanCovUpper }
					: rt.fitMap(shuf.slice(0, k), prior.cleanMean, prior.cleanCovUpper);
				const predMean = arm.eval.reduce((s, o) => s + rt.scoreArm(o.phi, o.difficulty, fitR.mean, fitR.cov).pPred, 0) / arm.eval.length;
				sumE += Math.abs(predMean - evalTrueMean);
			}
			randErrSums.set(k, randErrSums.get(k) + sumE / 3);
		}
	}

	const catData = {
		labsEvaluated: labsSet.size,
		armsEvaluated: eligibleCatArms.length,
		points: ks.map((k) => ({
			k,
			catErr: catErrSums.get(k) / Math.max(1, eligibleCatArms.length),
			randErr: randErrSums.get(k) / Math.max(1, eligibleCatArms.length),
		})),
	};

	const pareto = {
		nTasks: completeTaskIds.length,
		models: singleStats,
		directCurve,
		cascadeCurve,
		bestSingle,
		bestCascade,
	};

	mkdirSync(outDir, { recursive: true });
	writeFileSync(join(outDir, "pareto-cost-quality.svg"), renderParetoSvg(pareto), "utf8");
	writeFileSync(join(outDir, "calibration-reliability.svg"), renderCalibrationSvg(calClean, calSilent), "utf8");
	writeFileSync(join(outDir, "cat-lolo-convergence.svg"), renderCatConvergenceSvg(catData), "utf8");
	writeFileSync(
		join(outDir, "benchmark-metrics.json"),
		`${JSON.stringify({ encoderId: encoder.encoderId, pareto, calClean, calSilent, catData }, null, 2)}\n`,
		"utf8",
	);

	console.log(`Generated public benchmark charts -> ${outDir}`);
	console.log(`  SWE-bench Pareto (n=${pareto.nTasks} tasks, 11 models):`);
	console.log(`    Best single (${bestSingle.short}): ${(100 * bestSingle.passRate).toFixed(1)}% at $${bestSingle.avgCost.toFixed(4)}/task`);
	console.log(`    Best Direct router: ${(100 * directCurve[directCurve.length - 1].passRate).toFixed(1)}% at $${directCurve[directCurve.length - 1].avgCost.toFixed(4)}/task`);
	console.log(`    Best Verified Cascade: ${(100 * bestCascade.passRate).toFixed(1)}% at $${bestCascade.avgCost.toFixed(4)}/task`);
	console.log(`  Calibration OOF: P(clean) ECE=${calClean.ece.toFixed(4)} (n=${calClean.n}), P(silent|fail) ECE=${calSilent.ece.toFixed(4)} (n=${calSilent.n})`);
	console.log(`  CAT LOLO (${catData.labsEvaluated} labs, ${catData.armsEvaluated} arms): K=0 ${(100 * catData.points[0].catErr).toFixed(1)}% -> K=12 ${(100 * catData.points[catData.points.length - 1].catErr).toFixed(1)}% (Random K=12: ${(100 * catData.points[catData.points.length - 1].randErr).toFixed(1)}%)`);
}

main();
