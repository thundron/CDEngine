#!/usr/bin/env python3
"""Zero-dependency Python reference loader for CDEngine (Calibrated Decision Engine).

Supports BOTH:
  - `BayesianIrtRouter.from_safetensors(pack_dir)` reading `model.safetensors` + `config.json`
  - `BayesianIrtRouter.from_files(encoder_json, arms_json)` reading portable JSON artifacts

Uses only the Python standard library and matches `router-core.wasm` outputs within 1e-12.
"""

from __future__ import annotations

import base64
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

FNV_OFFSET_32 = 2166136261
FNV_PRIME_32 = 16777619
MAX_BRIEF_BYTES = 65_536
MAX_TOKENS = 4_096
MAX_TOKEN_LEN = 48


def fnv1a32(data: bytes, h: int = FNV_OFFSET_32) -> int:
    for b in data:
        h ^= b
        h = (h * FNV_PRIME_32) & 0xFFFFFFFF
    return h


def _is_token_char(c: int) -> bool:
    return (
        (97 <= c <= 122)
        or (65 <= c <= 90)
        or (48 <= c <= 57)
        or c == 95
        or c == 45
    )


def hash_brief_text(text: str, n_buckets: int = 2048) -> list[float]:
    raw = text.encode("utf-8")[:MAX_BRIEF_BYTES]
    buckets = [0.0] * n_buckets
    mask = n_buckets - 1
    pow2 = (n_buckets & mask) == 0

    def accum(h: int, weight: float) -> None:
        idx = (h & mask) if pow2 else (h % n_buckets)
        sign = -1.0 if (h & 0x80000000) else 1.0
        buckets[idx] += sign * weight

    prev: bytes = b""
    emitted = 0
    pos = 0
    n = len(raw)

    while pos < n and emitted < MAX_TOKENS:
        while pos < n and not _is_token_char(raw[pos]):
            pos += 1
        if pos >= n:
            break
        buf = bytearray()
        while pos < n and _is_token_char(raw[pos]):
            c = raw[pos]
            if len(buf) < MAX_TOKEN_LEN:
                buf.append(c + 32 if 65 <= c <= 90 else c)
            pos += 1
        if len(buf) < 2:
            prev = b""
            continue
        word = bytes(buf)
        accum(fnv1a32(word, fnv1a32(b"w:")), 1.0)
        emitted += 1
        if prev and emitted < MAX_TOKENS:
            h_bi = fnv1a32(prev, fnv1a32(b"b:"))
            h_bi = fnv1a32(b" ", h_bi)
            h_bi = fnv1a32(word, h_bi)
            accum(h_bi, 0.75)
            emitted += 1
        if len(word) >= 4:
            for s in range(min(len(word) - 3, 12)):
                if emitted >= MAX_TOKENS:
                    break
                accum(fnv1a32(word[s : s + 4], fnv1a32(b"c:")), 0.35)
                emitted += 1
        prev = word

    f32_buckets = [struct.unpack("<f", struct.pack("<f", v))[0] for v in buckets]
    norm_sq = sum(v * v for v in f32_buckets)
    if norm_sq > 1e-12:
        inv_norm = struct.unpack("<f", struct.pack("<f", 1.0 / math.sqrt(norm_sq)))[0]
        return [struct.unpack("<f", struct.pack("<f", v * inv_norm))[0] for v in f32_buckets]
    return f32_buckets


def sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


def load_safetensors_stdlib(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Minimal pure-stdlib Safetensors v1 reader."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("safetensors file truncated")
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError("safetensors header length exceeds file size")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    metadata = dict(header.pop("__metadata__", {}))
    data_buf = memoryview(raw)[header_end:]
    tensors: dict[str, dict[str, Any]] = {}
    for name, spec in header.items():
        dtype = spec["dtype"]
        shape = spec["shape"]
        begin, end = spec["data_offsets"]
        chunk = data_buf[begin:end]
        if dtype == "F64":
            count = len(chunk) // 8
            values: Any = list(struct.unpack(f"<{count}d", chunk))
        elif dtype == "I8":
            values = memoryview(chunk).cast("b")
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype!r}")
        tensors[name] = {"dtype": dtype, "shape": shape, "values": values}
    return tensors, metadata


def _decode_i8_b64(b64: str, expected_len: int) -> memoryview:
    raw = base64.b64decode(b64) if b64 else bytes(expected_len)
    if len(raw) != expected_len:
        raw = bytes(expected_len)
    return memoryview(raw).cast("b")


class BayesianIrtRouter:
    """Pure-Python evaluator for CDEngine packs (safetensors or JSON)."""

    def __init__(
        self,
        *,
        dims: dict[str, int],
        axes: list[str],
        struct_mean: list[float],
        struct_std: list[float],
        w_struct: list[float],
        w_text_i8: memoryview,
        phi_scales: list[float],
        diff_bias: float,
        diff_w_phi: list[float],
        diff_w_struct: list[float],
        diff_text_scale: float,
        diff_text_i8: memoryview,
        arms: dict[str, dict[str, Any]],
    ) -> None:
        self.d = dims["d"]
        self.d_silent = dims["dSilent"]
        self.n_struct = dims["structuredCount"]
        self.n_buckets = dims["hashBuckets"]
        self.axes = axes
        self._struct_mean = struct_mean
        self._struct_std = struct_std
        self._w_struct = w_struct
        self._w_text = w_text_i8
        self._phi_scales = phi_scales
        self._diff_bias = diff_bias
        self._diff_w_phi = diff_w_phi
        self._diff_w_struct = diff_w_struct
        self._diff_text_scale = diff_text_scale
        self._b_text = diff_text_i8
        self.arms = arms

    @classmethod
    def from_safetensors(cls, pack_dir: str | Path) -> "BayesianIrtRouter":
        p = Path(pack_dir)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        tensors, _ = load_safetensors_stdlib(p / "model.safetensors")
        dims = cfg["dimensions"]
        d1 = dims["d"] + 1
        ds1 = dims["dSilent"] + 1
        ulen = (d1 * (d1 + 1)) // 2
        sulen = (ds1 * (ds1 + 1)) // 2

        cm = tensors["arms.clean_mean"]["values"]
        cc = tensors["arms.clean_cov_upper"]["values"]
        sm = tensors["arms.silent_mean"]["values"]
        sc = tensors["arms.silent_cov_upper"]["values"]
        arms: dict[str, dict[str, Any]] = {}
        for i, meta in enumerate(cfg.get("arms", [])):
            arms[meta["key"]] = {
                **meta,
                "cleanMean": cm[i * d1 : (i + 1) * d1],
                "cleanCovUpper": cc[i * ulen : (i + 1) * ulen],
                "silentMean": sm[i * ds1 : (i + 1) * ds1],
                "silentCovUpper": sc[i * sulen : (i + 1) * sulen],
            }

        return cls(
            dims=dims,
            axes=cfg["axes"],
            struct_mean=tensors["structured_norm.mean"]["values"],
            struct_std=tensors["structured_norm.std"]["values"],
            w_struct=tensors["phi.w_struct"]["values"],
            w_text_i8=tensors["phi.w_text"]["values"],
            phi_scales=tensors["phi.text_scales"]["values"],
            diff_bias=float(cfg["difficulty"]["bias"]),
            diff_w_phi=tensors["difficulty.w_phi"]["values"],
            diff_w_struct=tensors["difficulty.w_struct"]["values"],
            diff_text_scale=float(cfg["difficulty"]["textScale"]),
            diff_text_i8=tensors["difficulty.w_text"]["values"],
            arms=arms,
        )

    @classmethod
    def from_files(cls, encoder_path: str | Path, arms_path: str | Path | None = None) -> "BayesianIrtRouter":
        enc = json.loads(Path(encoder_path).read_text(encoding="utf-8"))
        arms_doc = json.loads(Path(arms_path).read_text(encoding="utf-8")) if arms_path else {}
        dims = enc["dimensions"]
        return cls(
            dims=dims,
            axes=enc["axes"],
            struct_mean=enc["structuredNorm"]["mean"],
            struct_std=enc["structuredNorm"]["std"],
            w_struct=enc["phiStructured"]["values"],
            w_text_i8=_decode_i8_b64(enc["phiTextInt8"]["dataBase64"], dims["d"] * dims["hashBuckets"]),
            phi_scales=enc["phiTextInt8"]["scales"],
            diff_bias=float(enc["difficulty"].get("bias", 0.0)),
            diff_w_phi=enc["difficulty"]["wPhi"],
            diff_w_struct=enc["difficulty"]["wStruct"],
            diff_text_scale=float(enc["difficulty"]["textInt8"].get("scale", 0.0)),
            diff_text_i8=_decode_i8_b64(enc["difficulty"]["textInt8"]["dataBase64"], dims["hashBuckets"]),
            arms=dict(arms_doc.get("arms", {})),
        )

    def encode(self, brief: str, structured: list[float] | None = None) -> tuple[list[float], float]:
        raw_s = structured if structured is not None else [0.0] * self.n_struct
        std_vec = [
            max(-5.0, min(5.0, ((raw_s[i] if i < len(raw_s) else 0.0) - self._struct_mean[i]) / self._struct_std[i]))
            for i in range(self.n_struct)
        ]
        buckets = hash_brief_text(brief, self.n_buckets)
        phi: list[float] = []
        for axis in range(self.d):
            s_off = axis * self.n_struct
            acc = sum(std_vec[j] * self._w_struct[s_off + j] for j in range(self.n_struct))
            sc = self._phi_scales[axis]
            if sc != 0.0:
                t_off = axis * self.n_buckets
                acc += sc * sum(buckets[b] * self._w_text[t_off + b] for b in range(self.n_buckets) if buckets[b] != 0.0)
            phi.append(max(-4.0, min(4.0, acc)))

        b_val = self._diff_bias
        b_val += sum(self._diff_w_phi[k] * phi[k] for k in range(self.d))
        b_val += sum(self._diff_w_struct[j] * std_vec[j] for j in range(self.n_struct))
        if self._diff_text_scale != 0.0:
            b_val += self._diff_text_scale * sum(
                buckets[b] * self._b_text[b] for b in range(self.n_buckets) if buckets[b] != 0.0
            )
        return phi, max(-6.0, min(6.0, b_val))

    @staticmethod
    def score_arm(
        phi: list[float],
        difficulty: float,
        mean: list[float],
        cov_upper: list[float],
        beta_lcb: float = 1.75,
        gamma_ucb: float = 1.0,
    ) -> dict[str, float]:
        x = [1.0, *phi]
        d1 = len(x)
        z_mean = sum(x[i] * mean[i] for i in range(d1)) - difficulty
        quad = 0.0
        idx = 0
        for r in range(d1):
            quad += x[r] * x[r] * cov_upper[idx]
            idx += 1
            for c in range(r + 1, d1):
                quad += 2.0 * x[r] * x[c] * cov_upper[idx]
                idx += 1
        var = max(0.0, quad)
        sigma = math.sqrt(var)
        denom = math.sqrt(1.0 + (math.pi / 8.0) * var)
        return {
            "zMean": z_mean,
            "sigma": sigma,
            "pPred": sigmoid(z_mean / denom),
            "pLcb": sigmoid(z_mean - beta_lcb * sigma),
            "pUcb": sigmoid(z_mean + gamma_ucb * sigma),
        }

    def rank_arms(self, brief: str, structured: list[float] | None = None, beta_lcb: float = 1.75) -> list[dict[str, Any]]:
        phi, diff = self.encode(brief, structured)
        rows = []
        for arm_key, arm in self.arms.items():
            sc = self.score_arm(phi, diff, arm["cleanMean"], arm["cleanCovUpper"], beta_lcb=beta_lcb)
            rows.append({"arm": arm_key, "verifiedCount": arm.get("verifiedCount", 0), **sc})
        rows.sort(key=lambda r: r["pLcb"], reverse=True)
        return rows


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: reference_loader.py <pack_dir> [brief]")
        sys.exit(2)
    r = BayesianIrtRouter.from_safetensors(sys.argv[1])
    brief = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "Fix unsafe raw pointer aliasing bug in src/ring.rs"
    print(f"CDEngine top arms for brief: {brief!r}")
    for row in r.rank_arms(brief)[:8]:
        print(
            f"  {row['arm']:<36} pPred={100*row['pPred']:5.1f}%  pLCB={100*row['pLcb']:5.1f}%  sigma={row['sigma']:.3f}  n={row['verifiedCount']}"
        )
