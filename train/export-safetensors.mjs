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

import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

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

	const config = {
		model_type: "cdengine_bayesian_mirt",
		schemaVersion: encoder.schemaVersion,
		packId: encoder.packId,
		encoderId: encoder.encoderId,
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
