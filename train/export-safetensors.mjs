#!/usr/bin/env node
// Zero-dependency Hugging Face Safetensors v1 binary serializer + config.json
// generator for CDEngine packs.
//
// Reads `<packDir>/router-encoder.json` and `<packDir>/router-arms.json` and emits:
//   - `<packDir>/model.safetensors` (standard Hugging Face Safetensors v1 format)
//   - `<packDir>/config.json`       (non-tensor scalar/categorical pack config)
//
// Safetensors spec:
//   [0..8)      uint64 LE header byte length N
//   [8..8+N)    UTF-8 JSON header mapping tensor names -> { dtype, shape, data_offsets }
//               plus optional "__metadata__" with string-only values
//   [8+N..EOF)  contiguous little-endian packed raw tensor bytes

import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

// Approximate public API list prices (USD per 1M tokens) dated 2026-12-10,
// aligned with train/eval-baselines.mjs. `estCostPerTaskUsd` uses the exact
// measured per-trajectory medians across all 27,299 runs in
// .cache/swe-rebench-outcomes.jsonl: 96,986 uncached input + 1,215,488 cached
// input + 14,107 output tokens (76-arm catalog mean $0.73/task).
// Consumers match the longest prefix of an arm key (minus ":effort"), else "default".
const MEDIAN_UNCACHED_IN = 96_986;
const MEDIAN_CACHED_IN = 1_215_488;
const MEDIAN_OUTPUT = 14_107;
function p(input, output, cachedInput) {
	const est = (MEDIAN_UNCACHED_IN * input + MEDIAN_CACHED_IN * cachedInput + MEDIAN_OUTPUT * output) / 1_000_000;
	return { input, output, cachedInput, estCostPerTaskUsd: Number(est.toFixed(4)) };
}
const REFERENCE_PRICES = {
	asOf: "2026-12-10",
	unit: "usd_per_1m_tokens",
	tokenBundle: {
		uncachedInput: MEDIAN_UNCACHED_IN,
		cachedInput: MEDIAN_CACHED_IN,
		output: MEDIAN_OUTPUT,
		source: "exact medians across 27,299 trajectories in .cache/swe-rebench-outcomes.jsonl",
	},
	note: "Analyst estimates of public API list prices (aligned with train/eval-baselines.mjs); estCostPerTaskUsd = (96,986 uncached in + 1,215,488 cached in + 14,107 out) / 1M (exact SWE-rebench medians, 76-arm catalog mean $0.73/task). Pass live provider costs via route(..., costs=...) in production.",
	models: {
		"anthropic/claude-3-5-sonnet": p(3.0, 15.0, 0.3),
		"anthropic/claude-3.7-sonnet": p(3.0, 15.0, 0.3),
		"anthropic/claude-fable-5": p(15.0, 75.0, 1.5),
		"anthropic/claude-haiku-4-5": p(1.0, 5.0, 0.1),
		"anthropic/claude-opus-4-5": p(5.0, 25.0, 0.5),
		"anthropic/claude-opus-4-6": p(5.0, 25.0, 0.5),
		"anthropic/claude-opus-4-7": p(5.0, 25.0, 0.5),
		"anthropic/claude-opus-4-8": p(5.0, 25.0, 0.5),
		"anthropic/claude-opus-5": p(5.0, 25.0, 0.5),
		"anthropic/claude-opus-5-5": p(5.0, 25.0, 0.5),
		"anthropic/claude-sonnet-4-5": p(3.0, 15.0, 0.3),
		"anthropic/claude-sonnet-4-6": p(3.0, 15.0, 0.3),
		"anthropic/claude-sonnet-5": p(3.0, 15.0, 0.3),
		"bytedance/doubao-1.5-pro": p(0.8, 2.0, 0.16),
		"bytedance/doubao-1.5-thinking": p(1.0, 3.0, 0.2),
		"bytedance/doubao-seed-2.1-pro": p(1.0, 3.5, 0.2),
		"cursor/composer-2.5": p(1.5, 6.0, 0.15),
		"deepseek/deepseek-r1": p(0.55, 2.19, 0.14),
		"deepseek/deepseek-v3": p(0.28, 0.42, 0.028),
		"deepseek/deepseek-v3.2": p(0.28, 0.42, 0.028),
		"deepseek/deepseek-v4-flash": p(0.14, 0.28, 0.014),
		"deepseek/deepseek-v4-pro": p(0.55, 2.2, 0.055),
		"deepseek/deepseek-v4.1-flash": p(0.14, 0.28, 0.014),
		"google/gemini-2.5-pro": p(1.25, 10.0, 0.125),
		"google/gemini-3-flash": p(0.5, 3.0, 0.05),
		"google/gemini-3-pro": p(2.0, 12.0, 0.2),
		"google/gemini-3.1-pro": p(2.0, 12.0, 0.2),
		"google/gemini-3.5-flash": p(0.5, 3.0, 0.05),
		"google/gemini-3.8-flash": p(0.5, 3.0, 0.05),
		"google/gemma-4-31b-it": p(0.1, 0.3, 0.01),
		"meta/llama-4-maverick": p(0.2, 0.6, 0.05),
		"minimax/minimax-m2.5": p(0.3, 1.2, 0.03),
		"minimax/minimax-m3": p(0.3, 1.2, 0.03),
		"moonshot/kimi-k2.5": p(0.6, 2.5, 0.15),
		"moonshot/kimi-k2.6": p(0.6, 2.5, 0.15),
		"moonshot/kimi-k3": p(0.6, 2.5, 0.15),
		"moonshot/kimi-k3.1-pro": p(1.0, 4.0, 0.2),
		"openai/gpt-4o-1120": p(2.5, 10.0, 1.25),
		"openai/gpt-5-mini": p(0.25, 2.0, 0.025),
		"openai/gpt-5.2": p(1.75, 14.0, 0.175),
		"openai/gpt-5.2-codex": p(1.75, 14.0, 0.175),
		"openai/gpt-5.3-codex": p(1.75, 14.0, 0.175),
		"openai/gpt-5.4": p(2.5, 15.0, 0.25),
		"openai/gpt-5.5": p(3.0, 20.0, 0.3),
		"openai/gpt-5.6-luna": p(0.25, 2.0, 0.025),
		"openai/gpt-5.6-sol": p(1.75, 14.0, 0.175),
		"openai/gpt-6-astra": p(3.0, 24.0, 0.3),
		"openai/gpt-6.1-sol": p(2.5, 20.0, 0.25),
		"openai/o1": p(15.0, 60.0, 7.5),
		"openai/o3-mini": p(1.1, 4.4, 0.55),
		"poolside/laguna-m.1": p(1.5, 6.0, 0.15),
		"qwen/qwen2.5-72b-instruct": p(0.3, 1.2, 0.03),
		"qwen/qwen3.5-35b-a3b": p(0.2, 0.8, 0.04),
		"qwen/qwen3.5-397b-a17b": p(0.6, 2.4, 0.06),
		"qwen/qwen3.6-27b": p(0.3, 1.2, 0.06),
		"qwen/qwen3.6-35b-a3b": p(0.25, 1.0, 0.05),
		"qwen/qwen3.8-27b": p(0.3, 1.2, 0.06),
		"qwen/qwen3.8-max": p(0.8, 3.2, 0.08),
		"tencent/hunyuan-hy4": p(0.8, 2.4, 0.16),
		"xai/grok-4.5": p(2.0, 10.0, 0.5),
		"xai/grok-4.6": p(2.5, 12.0, 0.6),
		"xiaomi/mimo-v2.5-pro": p(0.4, 1.6, 0.08),
		"zhipu/glm-4.7": p(0.6, 2.2, 0.11),
		"zhipu/glm-5": p(0.8, 2.6, 0.15),
		"zhipu/glm-5.1": p(0.8, 2.6, 0.15),
		"zhipu/glm-5.2": p(1.0, 3.2, 0.2),
		"zhipu/glm-5.3": p(1.0, 3.2, 0.2),
		"zhipu/glm-5.3-flash": p(0.3, 1.2, 0.06),
		default: p(1.0, 5.0, 0.1),
	},
};

function packF64(values) {
	const buf = Buffer.allocUnsafe(values.length * 8);
	for (let i = 0; i < values.length; i++) {
		buf.writeDoubleLE(Number(values[i]), i * 8);
	}
	return buf;
}

function packI8FromBase64(b64, expectedLen) {
	const raw = b64 ? Buffer.from(b64, "base64") : Buffer.alloc(expectedLen);
	if (raw.length !== expectedLen) {
		throw new Error(`Expected ${expectedLen} int8 bytes, got ${raw.length}`);
	}
	return raw;
}

function serializeSafetensors(tensors, metadata) {
	const header = {};
	if (metadata && Object.keys(metadata).length > 0) {
		header.__metadata__ = metadata;
	}
	const chunks = [];
	let offset = 0;
	for (const t of tensors) {
		const begin = offset;
		const end = offset + t.bytes.length;
		header[t.name] = {
			dtype: t.dtype,
			shape: t.shape,
			data_offsets: [begin, end],
		};
		chunks.push(t.bytes);
		offset = end;
	}
	const headerBytes = Buffer.from(JSON.stringify(header), "utf8");
	const lenPrefix = Buffer.allocUnsafe(8);
	lenPrefix.writeBigUInt64LE(BigInt(headerBytes.length), 0);
	return Buffer.concat([lenPrefix, headerBytes, ...chunks]);
}

export function exportPackSafetensors(packDir) {
	const dir = resolve(packDir);
	const encoder = JSON.parse(readFileSync(join(dir, "router-encoder.json"), "utf8"));
	const armsDoc = JSON.parse(readFileSync(join(dir, "router-arms.json"), "utf8"));

	const { d, dSilent, structuredCount, hashBuckets } = encoder.dimensions;
	const d1 = d + 1;
	const ds1 = dSilent + 1;
	const ulen = (d1 * (d1 + 1)) / 2;
	const sulen = (ds1 * (ds1 + 1)) / 2;

	const armKeys = Object.keys(armsDoc.arms || {}).sort();
	const nArms = armKeys.length;
	const armsMeta = [];
	const armsCleanMean = [];
	const armsCleanCov = [];
	const armsSilentMean = [];
	const armsSilentCov = [];

	for (const key of armKeys) {
		const arm = armsDoc.arms[key];
		armsMeta.push({
			key,
			provider: arm.provider,
			model: arm.model,
			thinking: arm.thinking,
			source: arm.source || "public_benchmark",
			verifiedCount: Number(arm.verifiedCount || 0),
		});
		armsCleanMean.push(...arm.cleanMean);
		armsCleanCov.push(...arm.cleanCovUpper);
		armsSilentMean.push(...arm.silentMean);
		armsSilentCov.push(...arm.silentCovUpper);
	}

	const tensors = [
		{ name: "structured_norm.mean", dtype: "F64", shape: [structuredCount], bytes: packF64(encoder.structuredNorm.mean) },
		{ name: "structured_norm.std", dtype: "F64", shape: [structuredCount], bytes: packF64(encoder.structuredNorm.std) },
		{ name: "phi.w_struct", dtype: "F64", shape: [d, structuredCount], bytes: packF64(encoder.phiStructured.values) },
		{ name: "phi.w_text", dtype: "I8", shape: [d, hashBuckets], bytes: packI8FromBase64(encoder.phiTextInt8.dataBase64, d * hashBuckets) },
		{ name: "phi.text_scales", dtype: "F64", shape: [d], bytes: packF64(encoder.phiTextInt8.scales) },
		{ name: "difficulty.w_phi", dtype: "F64", shape: [d], bytes: packF64(encoder.difficulty.wPhi) },
		{ name: "difficulty.w_struct", dtype: "F64", shape: [structuredCount], bytes: packF64(encoder.difficulty.wStruct) },
		{ name: "difficulty.w_text", dtype: "I8", shape: [hashBuckets], bytes: packI8FromBase64(encoder.difficulty.textInt8.dataBase64, hashBuckets) },
		{ name: "silent_flaw.w_axis", dtype: "F64", shape: [dSilent], bytes: packF64(encoder.silentFlaw.wAxis) },
		{ name: "neutral_prior.clean_mean", dtype: "F64", shape: [d1], bytes: packF64(encoder.neutralPrior.cleanMean) },
		{ name: "neutral_prior.clean_cov_upper", dtype: "F64", shape: [ulen], bytes: packF64(encoder.neutralPrior.cleanCovUpper) },
		{ name: "neutral_prior.silent_mean", dtype: "F64", shape: [ds1], bytes: packF64(encoder.neutralPrior.silentMean) },
		{ name: "neutral_prior.silent_cov_upper", dtype: "F64", shape: [sulen], bytes: packF64(encoder.neutralPrior.silentCovUpper) },
		{ name: "arms.clean_mean", dtype: "F64", shape: [nArms, d1], bytes: packF64(armsCleanMean) },
		{ name: "arms.clean_cov_upper", dtype: "F64", shape: [nArms, ulen], bytes: packF64(armsCleanCov) },
		{ name: "arms.silent_mean", dtype: "F64", shape: [nArms, ds1], bytes: packF64(armsSilentMean) },
		{ name: "arms.silent_cov_upper", dtype: "F64", shape: [nArms, sulen], bytes: packF64(armsSilentCov) },
	];

	const metadata = {
		format: "cdengine-mirt-v1",
		pack_id: String(encoder.packId || "coding-agent-v1"),
		encoder_id: String(encoder.encoderId),
		arm_count: String(nArms),
		provenance: String(encoder.provenance || "100% public benchmarks"),
	};

	const stBytes = serializeSafetensors(tensors, metadata);
	const stPath = join(dir, "model.safetensors");
	writeFileSync(stPath, stBytes);

	const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");
	const wasmPath = join(dir, "router-core.wasm");
	const contentHashes = {
		weightsSha256: sha256(stBytes),
		wasmSha256: existsSync(wasmPath) ? sha256(readFileSync(wasmPath)) : null,
		encoderSha256: sha256(readFileSync(join(dir, "router-encoder.json"))),
		armsSha256: sha256(readFileSync(join(dir, "router-arms.json"))),
	};

	const config = {
		model_type: "cdengine_bayesian_mirt",
		schemaVersion: encoder.schemaVersion,
		packId: encoder.packId,
		encoderId: encoder.encoderId,
		contentHashes,
		provenance: encoder.provenance,
		axes: encoder.axes,
		dimensions: encoder.dimensions,
		difficulty: {
			bias: encoder.difficulty.bias,
			textScale: encoder.difficulty.textInt8.scale,
		},
		silentFlaw: {
			axisIndices: encoder.silentFlaw.axisIndices,
			bias: encoder.silentFlaw.bias,
			kappaVerifier: encoder.silentFlaw.kappaVerifier,
		},
		resourceBase: encoder.resourceBase,
		effortShifts: encoder.neutralPrior.effortShifts,
		resourceOffsets: encoder.neutralPrior.resourceOffsets,
		policyDefaults: encoder.policyDefaults,
		referencePrices: REFERENCE_PRICES,
		arms: armsMeta,
	};
	const cfgPath = join(dir, "config.json");
	writeFileSync(cfgPath, `${JSON.stringify(config, null, 2)}\n`, "utf8");

	const totalParams = tensors.reduce((acc, t) => acc + t.shape.reduce((a, b) => a * b, 1), 0);
	return { stPath, cfgPath, stBytes: stBytes.length, tensorCount: tensors.length, totalParams, nArms };
}

if (import.meta.url === `file://${process.argv[1]?.replace(/\\/g, "/")}` || process.argv[1]?.endsWith("export-safetensors.mjs")) {
	const targetDir = process.argv[2] || "./packs/coding-agent-v1";
	const res = exportPackSafetensors(targetDir);
	console.log(
		`Exported ${res.stPath} (${res.stBytes} bytes, ${res.tensorCount} tensors, ${res.totalParams} params, ${res.nArms} arms) + ${res.cfgPath}`,
	);
}
