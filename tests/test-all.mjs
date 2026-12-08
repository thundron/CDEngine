#!/usr/bin/env node
// Standalone verification suite for CDEngine:
//   1. Verifies zero-import portable router-core.wasm ABI v1
//   2. Verifies model.safetensors spec compliance (header, contiguous offsets, exact byte sizes)
//   3. Verifies 1e-12 numerical parity across:
//        - router-core.wasm (Zig wasm32-freestanding)
//        - reference_loader.py (from_safetensors -> model.safetensors + config.json)
//        - reference_loader.py (from_files -> router-encoder.json + router-arms.json)
//   4. Runs the 20-task multi-language hidden-oracle calibration benchmark self-test

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const packDir = join(root, "packs", "coding-agent-v1");

// ── 1. Zero-import WASM check ────────────────────────────────────────────────
const wasmBytes = readFileSync(join(packDir, "router-core.wasm"));
const wasmMod = new WebAssembly.Module(wasmBytes);
assert.deepEqual(WebAssembly.Module.imports(wasmMod), [], "router-core.wasm must have zero host imports");
const wasm = new WebAssembly.Instance(wasmMod, {}).exports;
assert.equal(wasm.router_abi_version(), 1);

// ── 2. Safetensors binary spec check ─────────────────────────────────────────
const stBuf = readFileSync(join(packDir, "model.safetensors"));
const headerLen = Number(stBuf.readBigUInt64LE(0));
assert.ok(headerLen > 0 && 8 + headerLen < stBuf.length, "invalid safetensors header length");
const header = JSON.parse(stBuf.subarray(8, 8 + headerLen).toString("utf8"));
assert.equal(header.__metadata__.format, "cdengine-mirt-v1");
assert.equal(header.__metadata__.pack_id, "coding-agent-v1");
delete header.__metadata__;

const dataBytes = stBuf.length - (8 + headerLen);
const dtypeSize = { F64: 8, I8: 1 };
const entries = Object.entries(header).sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0]);
let expectedOff = 0;
for (const [name, spec] of entries) {
	const elemCount = spec.shape.reduce((a, b) => a * b, 1);
	const expectedBytes = elemCount * dtypeSize[spec.dtype];
	assert.equal(spec.data_offsets[0], expectedOff, `non-contiguous start offset for ${name}`);
	assert.equal(spec.data_offsets[1] - spec.data_offsets[0], expectedBytes, `size mismatch for ${name}`);
	expectedOff = spec.data_offsets[1];
}
assert.equal(expectedOff, dataBytes, "safetensors total data bytes must match file tail");

// ── 3. Cross-runtime parity: WASM vs Python(.safetensors) vs Python(.json) ───
const encoder = JSON.parse(readFileSync(join(packDir, "router-encoder.json"), "utf8"));
const armsDoc = JSON.parse(readFileSync(join(packDir, "router-arms.json"), "utf8"));
const brief = "Fix unsafe raw pointer aliasing bug in src/ring.rs";

function align16(n) { return (n + 15) & ~15; }
const { d, structuredCount, hashBuckets } = encoder.dimensions;
const base = wasm.router_scratch_ptr();
const mem = wasm.memory.buffer;
const textBytes = Buffer.from(brief, "utf8");
const textOff = align16(base);
const bucketsOff = align16(textOff + Math.max(16, textBytes.length));
const structOff = align16(bucketsOff + hashBuckets * 4);
const wStructOff = align16(structOff + structuredCount * 8);
const wTextOff = align16(wStructOff + d * structuredCount * 8);
const scalesOff = align16(wTextOff + d * hashBuckets);
const phiOff = align16(scalesOff + d * 8);

new Uint8Array(mem, textOff, textBytes.length).set(textBytes);
wasm.router_hash_brief(textOff, textBytes.length, bucketsOff, hashBuckets);
const stdVec = new Float64Array(structuredCount);
for (let i = 0; i < structuredCount; i++) {
	stdVec[i] = Math.min(5, Math.max(-5, (0 - encoder.structuredNorm.mean[i]) / encoder.structuredNorm.std[i]));
}
new Float64Array(mem, structOff, structuredCount).set(stdVec);
new Float64Array(mem, wStructOff, d * structuredCount).set(encoder.phiStructured.values);
const wTextRaw = Buffer.from(encoder.phiTextInt8.dataBase64, "base64");
new Int8Array(mem, wTextOff, d * hashBuckets).set(new Int8Array(wTextRaw.buffer, wTextRaw.byteOffset, wTextRaw.byteLength));
new Float64Array(mem, scalesOff, d).set(encoder.phiTextInt8.scales);
assert.equal(wasm.router_project_phi(structOff, structuredCount, wStructOff, bucketsOff, hashBuckets, wTextOff, scalesOff, d, phiOff), 0);
const wasmPhi = Array.from(new Float64Array(mem, phiOff, d));

let wasmDiff = encoder.difficulty.bias;
for (let j = 0; j < structuredCount; j++) wasmDiff += encoder.difficulty.wStruct[j] * stdVec[j];
const bRaw = Buffer.from(encoder.difficulty.textInt8.dataBase64, "base64");
const bI8 = new Int8Array(bRaw.buffer, bRaw.byteOffset, bRaw.byteLength);
const buckets = new Float32Array(mem, bucketsOff, hashBuckets);
let bAcc = 0;
for (let b = 0; b < hashBuckets; b++) if (buckets[b] !== 0) bAcc += buckets[b] * bI8[b];
wasmDiff += encoder.difficulty.textInt8.scale * bAcc;

const armKey = "openai/gpt-5.4:medium";
const arm = armsDoc.arms[armKey];
const d1 = d + 1;
const ulen = (d1 * (d1 + 1)) / 2;
const sPhiOff = align16(base);
const sMeanOff = align16(sPhiOff + d * 8);
const sCovOff = align16(sMeanOff + d1 * 8);
const sOutOff = align16(sCovOff + ulen * 8);
new Float64Array(mem, sPhiOff, d).set(wasmPhi);
new Float64Array(mem, sMeanOff, d1).set(arm.cleanMean);
new Float64Array(mem, sCovOff, ulen).set(arm.cleanCovUpper);
assert.equal(wasm.router_score_arm(sPhiOff, d, wasmDiff, sMeanOff, sCovOff, 1.75, 1.0, sOutOff), 0);
const wasmOut = Array.from(new Float64Array(mem, sOutOff, 5));

const pyCmd = process.platform === "win32" ? "python" : "python3";
const pyRes = spawnSync(
	pyCmd,
	[
		"-c",
		[
			"import json, sys",
			`sys.path.insert(0, ${JSON.stringify(packDir)})`,
			"from reference_loader import BayesianIrtRouter",
			`r_st = BayesianIrtRouter.from_safetensors(${JSON.stringify(packDir)})`,
			`r_js = BayesianIrtRouter.from_files(${JSON.stringify(join(packDir, "router-encoder.json"))}, ${JSON.stringify(join(packDir, "router-arms.json"))})`,
			`brief = ${JSON.stringify(brief)}`,
			"phi_st, diff_st = r_st.encode(brief)",
			"phi_js, diff_js = r_js.encode(brief)",
			`a_st = r_st.arms[${JSON.stringify(armKey)}]`,
			`a_js = r_js.arms[${JSON.stringify(armKey)}]`,
			"sc_st = r_st.score_arm(phi_st, diff_st, a_st['cleanMean'], a_st['cleanCovUpper'])",
			"sc_js = r_js.score_arm(phi_js, diff_js, a_js['cleanMean'], a_js['cleanCovUpper'])",
			"print(json.dumps({'st': {'diff': diff_st, 'phi0': phi_st[0], 'pPred': sc_st['pPred'], 'pLcb': sc_st['pLcb']}, 'js': {'diff': diff_js, 'phi0': phi_js[0], 'pPred': sc_js['pPred'], 'pLcb': sc_js['pLcb']}}))",
		].join("; "),
	],
	{ encoding: "utf8", windowsHide: true },
);
assert.equal(pyRes.status, 0, pyRes.stderr);
const py = JSON.parse(pyRes.stdout.trim());
for (const variant of [py.st, py.js]) {
	assert.ok(Math.abs(variant.diff - wasmDiff) < 1e-12, `diff mismatch: ${variant.diff} vs ${wasmDiff}`);
	assert.ok(Math.abs(variant.phi0 - wasmPhi[0]) < 1e-12, `phi0 mismatch`);
	assert.ok(Math.abs(variant.pPred - wasmOut[2]) < 1e-12, `pPred mismatch`);
	assert.ok(Math.abs(variant.pLcb - wasmOut[3]) < 1e-12, `pLcb mismatch`);
}

// ── 4. 20-task benchmark self-test ───────────────────────────────────────────
const bench = spawnSync(process.execPath, [join(root, "benchmarks", "coding-agent-v1", "verify.mjs"), "--self-test"], {
	encoding: "utf8",
	windowsHide: true,
});
assert.equal(bench.status, 0, bench.stderr || bench.stdout);

console.log("✓ CDEngine verified: WASM (0 imports) + model.safetensors (spec-valid) + Python parity (<1e-12) + 20-task benchmark suite");
