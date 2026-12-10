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

// Deterministic ~60 KB realistic brief (prose + code + paths + checklists), < MAX_BRIEF_BYTES.
function buildLargeBrief(targetBytes) {
	const parts = [];
	let size = 0;
	let i = 0;
	while (size < targetBytes) {
		const chunk = [
			`## Task ${i}: refactor the allocator in src/mem/pool_${i % 17}.rs and tests/pool_${i % 5}.test.ts`,
			`- [ ] Reproduce the SEGFAULT when thread ${i % 8} races on the Mutex<Vec<u8>> (lifetime 'a escapes)`,
			"```rust",
			`unsafe fn grab_${i}(p: *mut u8, n: usize) -> &'static mut [u8] { std::slice::from_raw_parts_mut(p.add(${i}), n) }`,
			"```",
			`Investigate why parse_header_${i}() returns Err(TypeError) on UTF-8 input like "naïve café ${i}" and add regression tests.`,
			"",
		].join("\n");
		parts.push(chunk);
		size += Buffer.byteLength(chunk) + 1;
		i++;
	}
	return parts.join("\n");
}
const largeBrief = buildLargeBrief(60000);
assert.ok(Buffer.byteLength(largeBrief) <= 65536 && Buffer.byteLength(largeBrief) > 59000);

/** Evaluate router-core.wasm (hash + phi + difficulty) for `text` with all-zero structured features. */
function wasmEncode(text) {
	const textBytes = Buffer.from(text, "utf8");
	const textOff = align16(base);
	const bucketsOff = align16(textOff + Math.max(16, textBytes.length));
	const structOff = align16(bucketsOff + hashBuckets * 4);
	const wStructOff = align16(structOff + structuredCount * 8);
	const wTextOff = align16(wStructOff + d * structuredCount * 8);
	const scalesOff = align16(wTextOff + d * hashBuckets);
	const phiOff = align16(scalesOff + d * 8);
	const m = wasm.memory.buffer;
	new Uint8Array(m, textOff, textBytes.length).set(textBytes);
	wasm.router_hash_brief(textOff, textBytes.length, bucketsOff, hashBuckets);
	const sv = new Float64Array(structuredCount);
	for (let i = 0; i < structuredCount; i++) {
		sv[i] = Math.min(5, Math.max(-5, (0 - encoder.structuredNorm.mean[i]) / encoder.structuredNorm.std[i]));
	}
	new Float64Array(m, structOff, structuredCount).set(sv);
	new Float64Array(m, wStructOff, d * structuredCount).set(encoder.phiStructured.values);
	const wt = Buffer.from(encoder.phiTextInt8.dataBase64, "base64");
	new Int8Array(m, wTextOff, d * hashBuckets).set(new Int8Array(wt.buffer, wt.byteOffset, wt.byteLength));
	new Float64Array(m, scalesOff, d).set(encoder.phiTextInt8.scales);
	assert.equal(wasm.router_project_phi(structOff, structuredCount, wStructOff, bucketsOff, hashBuckets, wTextOff, scalesOff, d, phiOff), 0);
	const phi = Array.from(new Float64Array(m, phiOff, d));
	let diff = encoder.difficulty.bias;
	for (let j = 0; j < structuredCount; j++) diff += encoder.difficulty.wStruct[j] * sv[j];
	const br = Buffer.from(encoder.difficulty.textInt8.dataBase64, "base64");
	const bi8 = new Int8Array(br.buffer, br.byteOffset, br.byteLength);
	const bk = new Float32Array(m, bucketsOff, hashBuckets);
	let acc = 0;
	for (let b = 0; b < hashBuckets; b++) if (bk[b] !== 0) acc += bk[b] * bi8[b];
	diff += encoder.difficulty.textInt8.scale * acc;
	return { phi, diff, buckets: Array.from(bk) };
}

function align16(n) { return (n + 15) & ~15; }
const { d, structuredCount, hashBuckets } = encoder.dimensions;
const base = wasm.router_scratch_ptr();
const { phi: wasmPhi, diff: wasmDiff } = wasmEncode(brief);

const armKey = "openai/gpt-5.4:medium";
const arm = armsDoc.arms[armKey];
const d1 = d + 1;
const ulen = (d1 * (d1 + 1)) / 2;
const mem = wasm.memory.buffer;
const sPhiOff = align16(base);
const sMeanOff = align16(sPhiOff + d * 8);
const sCovOff = align16(sMeanOff + d1 * 8);
const sOutOff = align16(sCovOff + ulen * 8);
new Float64Array(mem, sPhiOff, d).set(wasmPhi);
new Float64Array(mem, sMeanOff, d1).set(arm.cleanMean);
new Float64Array(mem, sCovOff, ulen).set(arm.cleanCovUpper);
assert.equal(wasm.router_score_arm(sPhiOff, d, wasmDiff, sMeanOff, sCovOff, 1.75, 1.0, sOutOff), 0);
const wasmOut = Array.from(new Float64Array(mem, sOutOff, 5));

// Also verify WASM silent-flaw scoring, catFisherGain, and laplaceOnlineUpdate parity!
const sfIndices = encoder.silentFlaw.axisIndices;
const ds = sfIndices.length;
const ds1 = ds + 1;
const sulen = (ds1 * (ds1 + 1)) / 2;
const sfPhi = sfIndices.map((idx) => wasmPhi[idx]);
const sfDiff =
	encoder.silentFlaw.bias +
	encoder.silentFlaw.kappaVerifier * 0.65 -
	sfPhi.reduce((acc, v, i) => acc + v * encoder.silentFlaw.wAxis[i], 0);
const sfPhiOff = align16(base);
const sfMeanOff = align16(sfPhiOff + ds * 8);
const sfCovOff = align16(sfMeanOff + ds1 * 8);
const sfOutOff = align16(sfCovOff + sulen * 8);
new Float64Array(mem, sfPhiOff, ds).set(sfPhi);
new Float64Array(mem, sfMeanOff, ds1).set(arm.silentMean);
new Float64Array(mem, sfCovOff, sulen).set(arm.silentCovUpper);
assert.equal(wasm.router_score_arm(sfPhiOff, ds, sfDiff, sfMeanOff, sfCovOff, 1.75, 1.0, sfOutOff), 0);
const wasmSfOut = Array.from(new Float64Array(mem, sfOutOff, 5));

new Float64Array(mem, sPhiOff, d).set(wasmPhi);
new Float64Array(mem, sMeanOff, d1).set(arm.cleanMean);
new Float64Array(mem, sCovOff, ulen).set(arm.cleanCovUpper);
const wasmCatGain = wasm.router_cat_fisher_gain(sPhiOff, d, wasmDiff, sMeanOff, sCovOff);
assert.equal(wasm.router_laplace_update(sPhiOff, d, wasmDiff, 1.0, sMeanOff, sCovOff, 0.001, 4.0), 0);
const wasmLapMean = Array.from(new Float64Array(mem, sMeanOff, d1));
const wasmLapCov = Array.from(new Float64Array(mem, sCovOff, ulen));

const wasmLarge = wasmEncode(largeBrief);
const padBrief = "Fix bug in app.py " + "x".repeat(60000);
const wasmPad = wasmEncode(padBrief);
const abPadBrief = "Fix bug in app.py " + "ab".repeat(30000);
const wasmAbPad = wasmEncode(abPadBrief);

const pyCmd = process.platform === "win32" ? "python" : "python3";
function runPy(script, input) {
	const res = spawnSync(pyCmd, ["-c", `import json, sys\nsys.path.insert(0, ${JSON.stringify(packDir)})\nfrom reference_loader import *\n${script}`], {
		encoding: "utf8",
		windowsHide: true,
		input: JSON.stringify(input),
		maxBuffer: 64 * 1024 * 1024,
		env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
	});
	assert.equal(res.status, 0, res.stderr);
	return JSON.parse(res.stdout.trim());
}

const PY_PRELUDE = [
	"inp = json.load(sys.stdin)",
	`r_st = BayesianIrtRouter.from_safetensors(${JSON.stringify(packDir)})`,
	`r_js = BayesianIrtRouter.from_files(${JSON.stringify(join(packDir, "router-encoder.json"))}, ${JSON.stringify(join(packDir, "router-arms.json"))})`,
].join("\n");

const parity = runPy(
	[
		PY_PRELUDE,
		"Z = [0.0] * 32",
		`ak = ${JSON.stringify(armKey)}`,
		"out = {}",
		"for name, r in (('st', r_st), ('js', r_js)):",
		"    res = {}",
		"    for key in ('short', 'large', 'pad', 'abpad'):",
		"        phi, diff = r.encode(inp[key], Z)",
		"        a = r.arms[ak]",
		"        sc = r.score_arm(phi, diff, a['cleanMean'], a['cleanCovUpper'])",
		"        sf = r.score_silent_flaw(phi, a, verifier_strength=0.65)",
		"        gain = r.cat_fisher_gain(phi, diff, a['cleanMean'], a['cleanCovUpper'])",
		"        lm, lc = r.laplace_update(phi, diff, 1.0, a['cleanMean'], a['cleanCovUpper'])",
		"        res[key] = {'diff': diff, 'phi': phi, 'pPred': sc['pPred'], 'pLcb': sc['pLcb'], 'sfPred': sf['pPred'], 'sfUcb': sf['pUcb'], 'catGain': gain, 'lapMean': lm, 'lapCov': lc}",
		"    out[name] = res",
		"print(json.dumps(out))",
	].join("\n"),
	{ short: brief, large: largeBrief, pad: padBrief, abpad: abPadBrief },
);
for (const variant of [parity.st, parity.js]) {
	const v = variant.short;
	assert.ok(Math.abs(v.diff - wasmDiff) < 1e-12, `diff mismatch: ${v.diff} vs ${wasmDiff}`);
	assert.ok(Math.abs(v.phi[0] - wasmPhi[0]) < 1e-12, `phi0 mismatch`);
	assert.ok(Math.abs(v.pPred - wasmOut[2]) < 1e-12, `pPred mismatch`);
	assert.ok(Math.abs(v.pLcb - wasmOut[3]) < 1e-12, `pLcb mismatch`);
	assert.ok(Math.abs(v.sfPred - wasmSfOut[2]) < 1e-12, `silentFlaw pPred mismatch: ${v.sfPred} vs ${wasmSfOut[2]}`);
	assert.ok(Math.abs(v.sfUcb - wasmSfOut[4]) < 1e-12, `silentFlaw pUcb mismatch: ${v.sfUcb} vs ${wasmSfOut[4]}`);
	assert.ok(Math.abs(v.catGain - wasmCatGain) < 1e-12, `catFisherGain mismatch: ${v.catGain} vs ${wasmCatGain}`);
	for (let i = 0; i < d1; i++) assert.ok(Math.abs(v.lapMean[i] - wasmLapMean[i]) < 1e-12, `laplace mean[${i}] mismatch`);
	for (let i = 0; i < ulen; i++) assert.ok(Math.abs(v.lapCov[i] - wasmLapCov[i]) < 1e-12, `laplace cov[${i}] mismatch`);
	const L = variant.large;
	assert.ok(Math.abs(L.diff - wasmLarge.diff) < 1e-12, `60KB diff mismatch: ${L.diff} vs ${wasmLarge.diff}`);
	for (let k = 0; k < d; k++) assert.ok(Math.abs(L.phi[k] - wasmLarge.phi[k]) < 1e-12, `60KB phi[${k}] mismatch`);
	const P = variant.pad;
	assert.ok(Math.abs(P.diff - wasmPad.diff) < 1e-12, `padding diff mismatch: ${P.diff} vs ${wasmPad.diff}`);
	for (let k = 0; k < d; k++) assert.ok(Math.abs(P.phi[k] - wasmPad.phi[k]) < 1e-12, `padding phi[${k}] mismatch`);
	const AB = variant.abpad;
	assert.ok(Math.abs(AB.diff - wasmAbPad.diff) < 1e-12, `ab-padding diff mismatch: ${AB.diff} vs ${wasmAbPad.diff}`);
	for (let k = 0; k < d; k++) assert.ok(Math.abs(AB.phi[k] - wasmAbPad.phi[k]) < 1e-12, `ab-padding phi[${k}] mismatch`);
}

// ── 3b. Feature extraction, validation, silent-flaw scoring, routing ─────────
const feat = runPy(
	[
		PY_PRELUDE,
		"_, meta = extract_structured_features(inp['b'])",
		"_, meta_fp = extract_structured_features('Trace author efficient fast sparse token escape handling in docs')",
		"clean = 'Fix bug in app.py '",
		"d_clean = r_st.encode(clean)[1]",
		"d_pad = r_st.encode(clean + 'x' * 60000)[1]",
		"d_abpad = r_st.encode(clean + 'ab' * 30000)[1]",
		"def raises(fn, exc):",
		"    try:",
		"        fn()",
		"    except exc as e:",
		"        return str(e)",
		"    return None",
		"nan = raises(lambda: r_st.encode('hello world', [float('nan')] + [0.0] * 31), ValueError)",
		"inf = raises(lambda: r_st.encode('hello world', [0.0] * 31 + [float('inf')]), ValueError)",
		"ninf = raises(lambda: r_st.encode('hello world', [float('-inf')] * 32), ValueError)",
		"nonnum = raises(lambda: r_st.encode('hello world', ['a'] * 32), ValueError)",
		"short_s = raises(lambda: r_st.encode('hello world', [0.0] * 10), ValueError)",
		"long_s = raises(lambda: r_st.encode('hello world', [0.0] * 40), ValueError)",
		"neg_huge = raises(lambda: r_st.encode('hello world', [-1e9] + [0.0] * 31), ValueError)",
		"pos_huge = raises(lambda: r_st.encode('hello world', [0.0] * 4 + [1e9] + [0.0] * 27), ValueError)",
		"unit_oob = raises(lambda: r_st.encode('hello world', [1.5] + [0.0] * 31), ValueError)",
		"neg_log = raises(lambda: r_st.encode('hello world', [0.0] * 4 + [-0.1] + [0.0] * 27), ValueError)",
		"f_base, _ = extract_structured_features('Fix bug in src/app.py')",
		"f_stressed = list(f_base)",
		"f_stressed[17], f_stressed[18], f_stressed[19], f_stressed[20], f_stressed[21] = 5.0, 10.0, 1.0, 5.0, 5.0",
		"f_stressed[29], f_stressed[30], f_stressed[31] = 1.0, 5.0, 5.0",
		"phi_base, d_base = r_st.encode('Fix bug in src/app.py', f_base)",
		"phi_str, d_str = r_st.encode('Fix bug in src/app.py', f_stressed)",
		"untrained_drift = max(abs(d_base - d_str), max(abs(a - b) for a, b in zip(phi_base, phi_str)))",
		"typ = raises(lambda: r_st.encode(123), TypeError)",
		"badlam = raises(lambda: r_st.route('Fix bug in app.py', lambda_cost=float('nan')), ValueError)",
		"neglam = raises(lambda: r_st.route('Fix bug in app.py', lambda_cost=-1.0), ValueError)",
		"negbeta = raises(lambda: r_st.route('Fix bug in app.py', beta_lcb=-1.0), ValueError)",
		"negcost = raises(lambda: r_st.route('Fix bug in app.py', costs={'openai/gpt-5-mini:medium': -0.5}), ValueError)",
		"badsil = raises(lambda: r_st.route('Fix bug in app.py', max_silent_ucb=float('inf')), ValueError)",
		"badbkt = raises(lambda: hash_brief_text('Fix bug', 0), ValueError)",
		"nan_route = raises(lambda: r_st.route('', structured=[float('nan')] * 32), ValueError)",
		"mono_ok = cond_cascade_pass_prob(0.1, 0.99, 0.66) <= 0.99",
		"empties = [r_st.route(x) for x in ('', '   \\n\\t ', '???!!!', '修复内存泄漏 🦀🔥', 'x' * 60000, 'ab' * 30000)]",
		"rank = r_st.rank_arms(inp['b'])",
		"rt = r_st.route(inp['b'])",
		"ARMS = ['openai/gpt-5-mini:medium', 'anthropic/claude-opus-4-8:medium']",
		"direct = r_st.route(inp['b'], allow_cascade=False)",
		"direct_nv = r_st.route(inp['b'], has_verifier=False)",
		"casc = r_st.route(inp['b'], has_verifier=True, candidate_arms=ARMS, costs={ARMS[0]: 0.01, ARMS[1]: 2.0})",
		"hv_vs = r_st.route(inp['b'], has_verifier=True)['verifier_strength']",
		"veto = r_st.route(inp['b'], max_silent_ucb=1e-9)",
		"veto_hv = r_st.route(inp['b'], has_verifier=True, verifier_strength=1.0, candidate_arms=ARMS, max_silent_ucb=0.05)",
		"minlcb = r_st.route(inp['b'], min_clean_lcb=0.9999999)",
		"js_rt = r_js.route(inp['b'], allow_cascade=False)",
		"import os, shutil, tempfile",
		`pack_dir = ${JSON.stringify(packDir)}`,
		"with tempfile.TemporaryDirectory() as td:",
		"    for fn in ('config.json', 'model.safetensors', 'router-core.wasm', 'router-encoder.json', 'router-arms.json'):",
		"        shutil.copy2(os.path.join(pack_dir, fn), os.path.join(td, fn))",
		"    p_st = os.path.join(td, 'model.safetensors')",
		"    orig_st = open(p_st, 'rb').read()",
		"    raw = bytearray(orig_st); raw[-1] ^= 0xFF; open(p_st, 'wb').write(raw)",
		"    tamper_err = raises(lambda: BayesianIrtRouter.from_safetensors(td), ValueError)",
		"    open(p_st, 'wb').write(orig_st)",
		"    p_wasm = os.path.join(td, 'router-core.wasm')",
		"    orig_w = open(p_wasm, 'rb').read()",
		"    raw_w = bytearray(orig_w); raw_w[-1] ^= 0xFF; open(p_wasm, 'wb').write(raw_w)",
		"    wasm_tamper_err = raises(lambda: BayesianIrtRouter.from_safetensors(td), ValueError)",
		"    open(p_wasm, 'wb').write(orig_w)",
		"    p_cfg = os.path.join(td, 'config.json')",
		"    cfg_no_h = json.loads(open(p_cfg, encoding='utf-8').read()); cfg_no_h.pop('contentHashes', None)",
		"    open(p_cfg, 'w', encoding='utf-8').write(json.dumps(cfg_no_h))",
		"    missing_hash_err = raises(lambda: BayesianIrtRouter.from_safetensors(td), ValueError)",
		"    os.remove(p_cfg)",
		"    missing_cfg_err = raises(lambda: BayesianIrtRouter.from_files(os.path.join(td, 'router-encoder.json'), os.path.join(td, 'router-arms.json')), ValueError)",
		"print(json.dumps({'meta': meta, 'metaFp': meta_fp, 'dClean': d_clean, 'dPad': d_pad, 'dAbPad': d_abpad, 'nan': nan, 'inf': inf, 'ninf': ninf, 'nonnum': nonnum, 'shortS': short_s, 'longS': long_s, 'negHuge': neg_huge, 'posHuge': pos_huge, 'unitOob': unit_oob, 'negLog': neg_log, 'untrainedDrift': untrained_drift, 'typ': typ,",
		" 'badlam': badlam, 'neglam': neglam, 'negbeta': negbeta, 'negcost': negcost, 'badsil': badsil, 'badbkt': badbkt, 'nanRoute': nan_route, 'monoOk': mono_ok, 'empties': empties, 'rank0': rank[0], 'rt': rt, 'direct': direct, 'directNv': direct_nv, 'casc': casc, 'hvVs': hv_vs,",
		" 'veto': veto, 'vetoHv': veto_hv, 'minlcb': minlcb, 'jsRt': js_rt['selected'], 'jsRtSel': direct['selected'], 'tamperErr': tamper_err, 'wasmTamperErr': wasm_tamper_err, 'missingHashErr': missing_hash_err, 'missingCfgErr': missing_cfg_err}))",
	].join("\n"),
	{ b: brief },
);
assert.equal(feat.meta.lang_rust_zig, 1.0);
assert.ok(feat.meta.systems_unsafe > 0.8, "systems_unsafe feature must fire");
for (const k of ["systems_unsafe", "concurrency", "gpu_algo", "security", "parser_type", "mechanical", "recon"]) {
	assert.equal(feat.metaFp[k], 0.0, `word-boundary false positive on ${k}`);
}
assert.equal(feat.nan, "structured features must be finite numbers");
assert.equal(feat.inf, "structured features must be finite numbers");
assert.equal(feat.ninf, "structured features must be finite numbers");
assert.equal(feat.nonnum, "structured features must be finite numbers");
assert.ok(feat.shortS !== null && feat.longS !== null, "wrong-length structured vectors must raise ValueError");
assert.ok(feat.negHuge !== null && feat.posHuge !== null && feat.unitOob !== null && feat.negLog !== null, "out-of-range structured values (-1e9, 1e9, 1.5, -0.1) must raise ValueError");
assert.equal(feat.untrainedDrift, 0, `untrained slots must have zero weight (got drift=${feat.untrainedDrift})`);
assert.ok(feat.typ !== null, "non-str brief must raise TypeError");
assert.ok(feat.badlam !== null && feat.neglam !== null && feat.negbeta !== null && feat.negcost !== null && feat.badsil !== null && feat.badbkt !== null, "invalid policy/cost/bucket params must raise ValueError");
assert.equal(feat.nanRoute, "structured features must be finite numbers");
assert.equal(feat.monoOk, true, "cond_cascade_pass_prob must be <= p2 for r >= 0");
for (const e of feat.empties) {
	assert.equal(e.decision, "abstain");
	assert.equal(e.reason, "empty_or_uninformative_brief");
	assert.equal(e.selected, null);
	assert.equal(e.cascade, null);
}
assert.ok(Math.abs(feat.dPad - feat.dClean) < 0.15, `x-padding swings difficulty: ${feat.dPad} vs ${feat.dClean}`);
assert.ok(Math.abs(feat.dAbPad - feat.dClean) < 0.15, `ab-padding swings difficulty: ${feat.dAbPad} vs ${feat.dClean}`);
for (const row of [feat.rank0, ...feat.rt.candidates.slice(0, 3)]) {
	for (const k of ["pSilentGivenFail", "pSilentPred", "pSilentUcb"]) {
		assert.ok(Number.isFinite(row[k]) && row[k] >= 0 && row[k] <= 1, `${k} must be a probability`);
	}
	assert.ok(row.pSilentPred <= row.pSilentGivenFail + 1e-12);
}
assert.equal(feat.rt.candidates.length, Object.keys(armsDoc.arms).length);
assert.equal(feat.rt.decision, "direct", "bare route() without explicit verifier must not cascade");
assert.equal(feat.direct.decision, "direct");
assert.equal(feat.direct.cascade, null);
assert.equal(feat.directNv.decision, "direct");
assert.ok(feat.direct.selected in armsDoc.arms);
assert.equal(feat.casc.decision, "cascade");
assert.equal(feat.casc.cascade.stage1, "openai/gpt-5-mini:medium");
assert.equal(feat.casc.cascade.stage2, "anthropic/claude-opus-4-8:medium");
assert.equal(feat.hvVs, 0.65, "has_verifier=True without explicit verifier_strength must preserve 0.65 default");
assert.equal(feat.veto.decision, "abstain");
assert.equal(feat.veto.selected, null);
assert.ok(feat.veto.safest_fallback in armsDoc.arms);
assert.ok(feat.veto.candidates.every((c) => c.vetoes.includes("max_silent_ucb")));
assert.equal(feat.vetoHv.decision, "abstain", "max_silent_ucb must apply directly to raw pSilentUcb with zero hidden verifier discount");
assert.match(feat.tamperErr ?? "", /SHA-256 mismatch/, "tampered model.safetensors must fail load-time SHA-256 check");
assert.match(feat.wasmTamperErr ?? "", /router-core\.wasm SHA-256 mismatch/, "tampered router-core.wasm must fail load-time SHA-256 check");
assert.match(feat.missingHashErr ?? "", /missing contentHashes/, "missing contentHashes must fail closed when verify_hashes=True");
assert.match(feat.missingCfgErr ?? "", /missing config\.json/, "missing config.json must fail closed in from_files when verify_hashes=True");
assert.equal(feat.minlcb.decision, "abstain");
assert.equal(feat.jsRt, feat.jsRtSel, "from_files and from_safetensors must route identically");
const cfgDoc = JSON.parse(readFileSync(join(packDir, "config.json"), "utf8"));
assert.ok(cfgDoc.referencePrices.asOf);
assert.match(cfgDoc.contentHashes.weightsSha256, /^[0-9a-f]{64}$/);
assert.match(cfgDoc.contentHashes.wasmSha256, /^[0-9a-f]{64}$/);

// ── 4. 20-task benchmark self-test ───────────────────────────────────────────
const bench = spawnSync(process.execPath, [join(root, "benchmarks", "coding-agent-v1", "verify.mjs"), "--self-test"], {
	encoding: "utf8",
	windowsHide: true,
});
assert.equal(bench.status, 0, bench.stderr || bench.stdout);

console.log("✓ CDEngine verified: WASM (0 imports) + model.safetensors (spec-valid) + Python parity (<1e-12) + 20-task benchmark suite");
console.log(`router-core.wasm: ${wasmBytes.length} bytes; model.safetensors: ${stBuf.length} bytes`);
