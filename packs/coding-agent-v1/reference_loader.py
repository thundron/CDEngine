#!/usr/bin/env python3
"""Zero-dependency Python reference loader for CDEngine (Calibrated Decision Engine).

Supports BOTH:
  - `BayesianIrtRouter.from_safetensors(pack_dir)` reading `model.safetensors` + `config.json`
  - `BayesianIrtRouter.from_files(encoder_json, arms_json, config_path=None)` reading portable JSON artifacts

Uses only the Python standard library and matches `router-core.wasm` outputs within 1e-12.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any

FNV_OFFSET_32 = 2166136261
FNV_PRIME_32 = 16777619
MAX_BRIEF_BYTES = 65_536
MAX_TOKENS = 4_096
MAX_TOKEN_LEN = 48
MAX_BUCKETS = 4_096
_NORMAL = NormalDist()
_EFFORT_COST_MULT = {"off": 0.5, "minimal": 0.5, "low": 0.7, "medium": 1.0, "high": 1.5, "xhigh": 2.0, "max": 2.5}

_STOPWORDS = frozenset(
    w.encode("ascii")
    for w in (
        "about", "after", "all", "also", "an", "and", "any", "are",
        "as", "at", "be", "been", "before", "being", "between", "both",
        "but", "by", "can", "could", "did", "do", "does", "each",
        "for", "from", "had", "has", "have", "here", "how", "if",
        "in", "into", "is", "it", "its", "just", "like", "may",
        "might", "more", "must", "no", "not", "of", "on", "one",
        "only", "or", "other", "our", "out", "over", "same", "should",
        "so", "some", "such", "than", "that", "the", "their", "them",
        "then", "there", "they", "this", "to", "two", "under", "up",
        "use", "used", "using", "very", "was", "we", "were", "what",
        "when", "where", "which", "while", "who", "why", "will", "with",
        "would", "you", "your",
    )
)


def fnv1a32(data: bytes, h: int = FNV_OFFSET_32) -> int:
    for b in data:
        h ^= b
        h = (h * FNV_PRIME_32) & 0xFFFFFFFF
    return h


_W_SEED = fnv1a32(b"w:")
_B_SEED = fnv1a32(b"b:")


def _is_token_char(c: int) -> bool:
    return (
        (97 <= c <= 122)
        or (65 <= c <= 90)
        or (48 <= c <= 57)
        or c == 95
        or c == 45
    )


def _is_word_char(c: int) -> bool:
    return (97 <= c <= 122) or (65 <= c <= 90) or (48 <= c <= 57) or c == 95


def _f32(v: float) -> float:
    """Round a Python float to IEEE-754 single precision (matches Zig f32 arithmetic)."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def hash_brief_text(text: str, n_buckets: int = 2048) -> list[float]:
    """Bit-exact port of `src/hash.zig` hashBriefText (binary-TF bitset + stopwords + f32 norm)."""
    if not isinstance(text, str):
        raise TypeError("brief must be a str")
    if isinstance(n_buckets, bool) or not isinstance(n_buckets, int) or n_buckets < 1 or n_buckets > MAX_BUCKETS:
        raise ValueError(f"n_buckets must be an integer in [1, {MAX_BUCKETS}]")
    raw = text.encode("utf-8")[:MAX_BRIEF_BYTES]
    buckets = [0.0] * n_buckets
    mask = n_buckets - 1
    pow2 = (n_buckets & mask) == 0
    seen = bytearray(512)

    def mark_bit_new(h: int) -> bool:
        bit_idx = (h ^ (h >> 16)) & 4095
        byte_i = bit_idx >> 3
        bit_m = 1 << (bit_idx & 7)
        if seen[byte_i] & bit_m:
            return False
        seen[byte_i] |= bit_m
        return True

    def accum(h: int, weight: float) -> None:
        idx = (h & mask) if pow2 else (h % n_buckets)
        sign = -1.0 if (h & 0x80000000) else 1.0
        buckets[idx] = _f32(buckets[idx] + sign * _f32(weight))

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
        raw_tok_len = 0
        first_char = 0
        all_same = True
        while pos < n and _is_token_char(raw[pos]):
            c = raw[pos]
            lc = c + 32 if 65 <= c <= 90 else c
            if raw_tok_len == 0:
                first_char = lc
            elif lc != first_char:
                all_same = False
            raw_tok_len += 1
            if len(buf) < MAX_TOKEN_LEN:
                buf.append(lc)
            pos += 1
        if (all_same and raw_tok_len > 16) or raw_tok_len > 128 or len(buf) < 2:
            prev = b""
            continue
        word = bytes(buf)
        if word in _STOPWORDS:
            prev = b""
            continue
        h_uni = fnv1a32(word, _W_SEED)
        if mark_bit_new(h_uni):
            accum(h_uni, 1.0)
            emitted += 1
        if prev and emitted < MAX_TOKENS:
            h_bi = fnv1a32(prev, _B_SEED)
            h_bi = fnv1a32(b" ", h_bi)
            h_bi = fnv1a32(word, h_bi)
            if mark_bit_new(h_bi):
                accum(h_bi, 0.75)
                emitted += 1
        prev = word

    norm_sq = 0.0
    for v in buckets:
        norm_sq += v * v
    if norm_sq > 1e-12:
        inv_norm = _f32(1.0 / math.sqrt(norm_sq))
        return [_f32(v * inv_norm) for v in buckets]
    return buckets


# ── Canonical 32-feature extractor (identical across Zig, Python, and JS) ─────
N_STRUCT = 32
_KW_UNSAFE = (
    b"unsafe", b"ffi", b'extern "c"', b"raw pointer", b"transmute", b"allocator",
    b"mmap", b"lifetime", b"lifetimes", b"borrow checker", b"segfault",
    b"use-after-free", b"buffer", b"overflow", b"memory", b"pointer", b"pointers",
)
_KW_CONC = (
    b"mutex", b"atomic", b"atomics", b"lock-free", b"deadlock", b"deadlocks",
    b"race", b"race condition", b"data race", b"async", b"await", b"concurrent",
    b"concurrency", b"semaphore", b"thread", b"threads", b"signal", b"timeout",
    b"timeouts", b"parallel",
)
_KW_GPU = (
    b"wgsl", b"cuda", b"spir-v", b"shader", b"shaders", b"kernel", b"kernels",
    b"simd", b"avx", b"fft", b"matrix", b"tensor", b"tensors", b"algorithm",
    b"algorithms", b"complexity", b"optimize", b"optimization",
)
_KW_SEC = (
    b"auth", b"oauth", b"jwt", b"authentication", b"authorize", b"authorization",
    b"crypto", b"cipher", b"sandbox", b"permission", b"permissions", b"privilege",
    b"injection", b"sandbox escape", b"shell escape", b"vulnerability",
    b"vulnerabilities", b"sanitize", b"certificate", b"credential", b"credentials",
    b"csrf", b"xss",
)
_KW_PARSE = (
    b"parser", b"parsers", b"parse", b"parsing", b"ast", b"lexer", b"grammar",
    b"generic", b"generics", b"template", b"templates", b"compiler", b"macro",
    b"macros", b"schema", b"typecheck", b"typeerror",
)
_KW_MECH = (
    b"ci status", b"tail log", b"wait for ci", b"poll status", b"boilerplate",
    b"normalize csv", b".env.example", b"run formatter", b"auto-format",
)
_KW_RECON = (
    b"find all callers", b"call graph", b"read-only", b"summarize", b"inspect",
    b"explain", b"where is", b"audit",
)
_KW_AMB = (
    b"redesign", b"architect", b"architecture", b"improve", b"refactor the",
    b"best approach", b"strategy",
)

_ACTION_MODES = ("read_only", "reversible_write", "irreversible_or_shell")

_LANG_CLUSTER = {
    "rust": 23, "rs": 23, "zig": 23,
    "c": 24, "cpp": 24, "c++": 24, "cc": 24, "cxx": 24, "h": 24, "hpp": 24,
    "typescript": 25, "javascript": 25, "ts": 25, "tsx": 25, "js": 25, "jsx": 25, "mjs": 25, "cjs": 25,
    "python": 26, "py": 26,
    "go": 27, "golang": 27, "shell": 27, "sh": 27, "bash": 27, "ps1": 27,
    "java": 28, "kotlin": 28, "kt": 28, "scala": 28, "jvm": 28, "gpu_shader": 28, "wgsl": 28, "cu": 28, "glsl": 28, "hlsl": 28,
}
_CLUSTER_NAMES = {
    23: "lang_rust_zig", 24: "lang_c_cpp", 25: "lang_ts_js", 26: "lang_python", 27: "lang_go_shell", 28: "lang_jvm",
}
_EXT_RE = re.compile(
    r"(?<=[A-Za-z0-9_\-/])\.(rs|zig|cpp|cxx|hpp|cc|c|h|tsx|ts|jsx|js|mjs|cjs|py|go|sh|bash|ps1|java|kt|scala|wgsl|cu|glsl|hlsl)(?![A-Za-z0-9_])",
    re.I,
)
_WORD_LANG_RE = re.compile(
    r"(?<![A-Za-z0-9_+])(rust|zig|python|typescript|javascript|golang|java|kotlin|scala|c\+\+)(?![A-Za-z0-9_+])",
    re.I,
)


def is_empty_brief(brief: str) -> bool:
    """True when the brief produces zero usable ASCII tokens (empty, punctuation, non-ASCII-only, or pure padding)."""
    if not isinstance(brief, str):
        raise TypeError("brief must be a str")
    raw = brief.encode("utf-8")[:MAX_BRIEF_BYTES]
    pos = 0
    n = len(raw)
    while pos < n:
        while pos < n and not _is_token_char(raw[pos]):
            pos += 1
        if pos >= n:
            break
        buf = bytearray()
        raw_tok_len = 0
        first_char = 0
        all_same = True
        while pos < n and _is_token_char(raw[pos]):
            c = raw[pos]
            lc = c + 32 if 65 <= c <= 90 else c
            if raw_tok_len == 0:
                first_char = lc
            elif lc != first_char:
                all_same = False
            raw_tok_len += 1
            if len(buf) < MAX_TOKEN_LEN:
                buf.append(lc)
            pos += 1
        if (all_same and raw_tok_len > 16) or raw_tok_len > 128 or len(buf) < 2:
            continue
        if bytes(buf) not in _STOPWORDS:
            return False
    return True


def infer_language(brief: str) -> str | None:
    """Infer a language token from file extensions (primary) or explicit names (fallback)."""
    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for m in _EXT_RE.finditer(brief):
        ext = m.group(1).lower()
        counts[ext] = counts.get(ext, 0) + 1
        first.setdefault(ext, m.start())
    if counts:
        return max(counts, key=lambda k: (counts[k], -first[k]))
    m = _WORD_LANG_RE.search(brief)
    return m.group(1).lower() if m else None


def _effective_len(raw: bytes, max_run: int = 16) -> int:
    """Byte length ignoring tails of identical 1-byte or alternating 2-byte runs longer than `max_run`."""
    total = 0
    run1 = 0
    run2 = 0
    for idx, c in enumerate(raw):
        run1 = run1 + 1 if (idx >= 1 and c == raw[idx - 1]) else 1
        run2 = run2 + 1 if (idx >= 2 and c == raw[idx - 2]) else 1
        if run1 <= max_run and run2 <= max_run:
            total += 1
    return total


def _any_kw(hay: bytes, needles: tuple[bytes, ...]) -> float:
    """ASCII word-boundary keyword match (matches `src/export.zig` containsAnyWordCi)."""
    hlen = len(hay)
    for nd in needles:
        nlen = len(nd)
        if nlen == 0 or nlen > hlen:
            continue
        left_w = _is_word_char(nd[0])
        right_w = _is_word_char(nd[-1])
        start = 0
        while True:
            idx = hay.find(nd, start)
            if idx < 0:
                break
            ok_l = (not left_w) or idx == 0 or (not _is_word_char(hay[idx - 1]))
            ok_r = (not right_w) or (idx + nlen == hlen) or (not _is_word_char(hay[idx + nlen]))
            if ok_l and ok_r:
                return 1.0
            start = idx + 1
    return 0.0


def extract_structured_features(
    brief: str,
    *,
    language: str | None = None,
    action_mode: str = "reversible_write",
    verifier_strength: float = 0.65,
    has_tests: bool = True,
) -> tuple[list[float], dict[str, Any]]:
    """Build the canonical 32-feature structured vector plus a named-feature dict."""
    if not isinstance(brief, str):
        raise TypeError("brief must be a str")
    if action_mode not in _ACTION_MODES:
        raise ValueError(f"action_mode must be one of {_ACTION_MODES}")
    if isinstance(verifier_strength, bool) or not isinstance(verifier_strength, (int, float)) or not math.isfinite(verifier_strength):
        raise ValueError("verifier_strength must be a finite number")
    capped = brief.encode("utf-8")[:MAX_BRIEF_BYTES]
    n = len(capped)
    lines = 1
    backticks = 0
    path_tokens = 0
    checklist = 0
    line_start = True
    i = 0
    while i < n:
        ch = capped[i]
        if ch == 10:
            lines += 1
            line_start = True
            i += 1
            continue
        if line_start and ch in (45, 42) and i + 1 < n and capped[i + 1] == 32:
            checklist += 1
            line_start = False
        elif ch != 32 and ch != 9:
            line_start = False
        if i + 2 < n and ch == 96 and capped[i + 1] == 96 and capped[i + 2] == 96:
            backticks += 1
            i += 2
        if ch == 47 and i > 0 and i + 1 < n:
            p = capped[i - 1]
            q = capped[i + 1]
            if (97 <= p <= 122 or 65 <= p <= 90 or p == 46 or p == 95) and (97 <= q <= 122 or 65 <= q <= 90 or q == 95):
                path_tokens += 1
        i += 1

    code_blocks = backticks // 2
    paths_capped = min(path_tokens, 64)
    low = capped.lower()
    eff = _effective_len(capped)

    f = [0.0] * N_STRUCT
    f[_ACTION_MODES.index(action_mode)] = 1.0
    f[3] = max(0.0, min(1.0, float(verifier_strength)))
    f[4] = math.log1p(eff)
    f[5] = math.log1p(lines)
    f[6] = math.log1p(code_blocks)
    f[7] = math.log1p(paths_capped)
    f[8] = math.log1p(min(checklist, 64))
    f[9] = _any_kw(low, _KW_UNSAFE)
    f[10] = _any_kw(low, _KW_CONC)
    f[11] = _any_kw(low, _KW_GPU)
    f[12] = _any_kw(low, _KW_SEC)
    f[13] = _any_kw(low, _KW_PARSE)
    f[14] = _any_kw(low, _KW_MECH)
    f[15] = _any_kw(low, _KW_RECON)
    amb_kw = _any_kw(low, _KW_AMB)
    raw_amb = 0.5 * amb_kw + (0.35 if paths_capped == 0 else 0.0) + (0.25 if (checklist == 0 and code_blocks == 0 and eff < 180) else 0.0)
    f[16] = min(1.0, raw_amb)
    f[17] = 0.0
    f[22] = 1.0 if has_tests else 0.0

    lang_used = language if language is not None else infer_language(brief)
    cluster = _LANG_CLUSTER.get(lang_used.strip().lower()) if isinstance(lang_used, str) else None
    if cluster is not None:
        f[cluster] = 1.0

    meta: dict[str, Any] = {
        "action_mode": action_mode,
        "verifier_strength": f[3],
        "effective_len": eff,
        "lines": lines,
        "code_blocks": code_blocks,
        "path_tokens": path_tokens,
        "checklist": checklist,
        "language": lang_used,
        "systems_unsafe": f[9],
        "concurrency": f[10],
        "gpu_algo": f[11],
        "security": f[12],
        "parser_type": f[13],
        "mechanical": f[14],
        "recon": f[15],
        "spec_ambiguity": f[16],
        "has_tests": f[22],
    }
    for idx, name in _CLUSTER_NAMES.items():
        meta[name] = f[idx]
    return f, meta


def _check_finite(name: str, v: Any, *, non_negative: bool = False, unit_interval: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number")
    fv = float(v)
    if non_negative and fv < 0.0:
        raise ValueError(f"{name} must be >= 0")
    if unit_interval and (fv < 0.0 or fv > 1.0):
        raise ValueError(f"{name} must be in [0, 1]")
    return fv


def cond_cascade_pass_prob(p1: float, p2: float, r: float) -> float:
    """P(stage-2 passes | stage-1 failed) under a latent-Gaussian copula with correlation r.

    Monotone for r >= 0: guaranteed <= p2.
    """
    eps = 1e-9
    p1 = min(1.0 - eps, max(eps, p1))
    p2 = min(1.0 - eps, max(eps, p2))
    r = max(-0.999, min(0.999, r))
    nd = _NORMAL
    t1 = nd.inv_cdf(1.0 - p1)
    t2 = nd.inv_cdf(1.0 - p2)
    lam = nd.pdf(t1) / max(nd.cdf(t1), 1e-300)
    mean1 = -lam
    var1 = max(1e-12, 1.0 - t1 * lam - lam * lam)
    mu2 = r * mean1
    var2 = (1.0 - r * r) + r * r * var1
    res = 1.0 - nd.cdf((t2 - mu2) / math.sqrt(var2))
    if r >= 0.0:
        res = min(p2, res)
    return res


def sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


def _sym_mat_vec(d1: int, cov_upper: list[float], x: list[float]) -> list[float]:
    out = [0.0] * d1
    idx = 0
    for r in range(d1):
        out[r] += cov_upper[idx] * x[r]
        idx += 1
        for c in range(r + 1, d1):
            v = cov_upper[idx]
            out[r] += v * x[c]
            out[c] += v * x[r]
            idx += 1
    return out


def _sanitize_cov(d1: int, cov_upper: list[float], min_var: float, max_var: float) -> list[float]:
    out = list(cov_upper)
    diag = [0.0] * d1
    idx = 0
    for r in range(d1):
        v = out[idx]
        if not math.isfinite(v):
            v = min_var
        v = min(max_var, max(min_var, v))
        out[idx] = v
        diag[r] = v
        idx += d1 - r
    idx = 0
    for r in range(d1):
        idx += 1
        for c in range(r + 1, d1):
            lim = 0.999 * math.sqrt(diag[r] * diag[c])
            v = out[idx]
            if not math.isfinite(v):
                v = 0.0
            out[idx] = max(-lim, min(lim, v))
            idx += 1
    return out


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


def _verify_sha256_strict(file_bytes: bytes, hashes: Any, field: str, label: str) -> None:
    if not isinstance(hashes, dict):
        raise ValueError(f"missing contentHashes in config.json while verifying {label} (pass verify_hashes=False to bypass)")
    expected = hashes.get(field)
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"missing or malformed contentHashes.{field} while verifying {label} (pass verify_hashes=False to bypass)")
    actual = hashlib.sha256(file_bytes).hexdigest()
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")


class BayesianIrtRouter:
    """Pure-Python evaluator and online updater for CDEngine packs (safetensors or JSON)."""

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
        sf_w_axis: list[float] | None = None,
        sf_axis_indices: list[int] | None = None,
        sf_bias: float = 0.0,
        sf_kappa_verifier: float = 0.0,
        policy_defaults: dict[str, Any] | None = None,
        reference_prices: dict[str, Any] | None = None,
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
        self._sf_w_axis = [float(v) for v in (sf_w_axis or [])]
        self._sf_axis_indices = [int(i) for i in (sf_axis_indices or [])]
        self._sf_bias = float(sf_bias)
        self._sf_kappa_verifier = float(sf_kappa_verifier)
        self.policy_defaults = dict(policy_defaults or {})
        self.reference_prices = dict(reference_prices or {})

    @classmethod
    def from_safetensors(cls, pack_dir: str | Path, *, verify_hashes: bool = True) -> "BayesianIrtRouter":
        p = Path(pack_dir)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        st_path = p / "model.safetensors"
        if verify_hashes:
            hashes = cfg.get("contentHashes")
            _verify_sha256_strict(st_path.read_bytes(), hashes, "weightsSha256", "model.safetensors")
            wasm_path = p / "router-core.wasm"
            if wasm_path.exists():
                _verify_sha256_strict(wasm_path.read_bytes(), hashes, "wasmSha256", "router-core.wasm")
        tensors, _ = load_safetensors_stdlib(st_path)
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
            sf_w_axis=list(tensors["silent_flaw.w_axis"]["values"]),
            sf_axis_indices=cfg["silentFlaw"]["axisIndices"],
            sf_bias=cfg["silentFlaw"]["bias"],
            sf_kappa_verifier=cfg["silentFlaw"]["kappaVerifier"],
            policy_defaults=cfg.get("policyDefaults"),
            reference_prices=cfg.get("referencePrices"),
        )

    @classmethod
    def from_files(
        cls,
        encoder_path: str | Path,
        arms_path: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        verify_hashes: bool = True,
    ) -> "BayesianIrtRouter":
        enc_p = Path(encoder_path)
        arms_p = Path(arms_path) if arms_path else None
        enc_bytes = enc_p.read_bytes()
        arms_bytes = arms_p.read_bytes() if arms_p else None
        cfg_p = Path(config_path) if config_path is not None else enc_p.with_name("config.json")
        if verify_hashes and not cfg_p.exists():
            raise ValueError(f"missing {cfg_p.name} for hash verification (pass verify_hashes=False for standalone JSON files)")
        cfg_doc = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else None
        if verify_hashes:
            hashes = cfg_doc.get("contentHashes") if isinstance(cfg_doc, dict) else None
            if enc_p.parent.resolve() == cfg_p.parent.resolve():
                _verify_sha256_strict(enc_bytes, hashes, "encoderSha256", "router-encoder.json")
            if arms_p and arms_bytes is not None and arms_p.parent.resolve() == cfg_p.parent.resolve():
                _verify_sha256_strict(arms_bytes, hashes, "armsSha256", "router-arms.json")
            wasm_p = cfg_p.with_name("router-core.wasm")
            if wasm_p.exists():
                _verify_sha256_strict(wasm_p.read_bytes(), hashes, "wasmSha256", "router-core.wasm")
        enc = json.loads(enc_bytes.decode("utf-8"))
        arms_doc = json.loads(arms_bytes.decode("utf-8")) if arms_bytes is not None else {}
        dims = enc["dimensions"]
        sf = enc["silentFlaw"]
        prices = enc.get("referencePrices")
        if prices is None and isinstance(cfg_doc, dict):
            prices = cfg_doc.get("referencePrices")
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
            sf_w_axis=sf["wAxis"],
            sf_axis_indices=sf["axisIndices"],
            sf_bias=sf["bias"],
            sf_kappa_verifier=sf["kappaVerifier"],
            policy_defaults=enc.get("policyDefaults"),
            reference_prices=prices,
        )

    _UNIT_SLOTS = frozenset((0, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16, 22, 23, 24, 25, 26, 27, 28, 29))

    def _validate_structured(self, structured: Any) -> list[float]:
        if isinstance(structured, (str, bytes)) or not hasattr(structured, "__iter__"):
            raise ValueError(f"structured must be a sequence of {self.n_struct} finite numbers")
        raw_s = list(structured)
        if len(raw_s) != self.n_struct:
            raise ValueError(f"structured features must have length {self.n_struct}, got {len(raw_s)}")
        out: list[float] = []
        for idx, v in enumerate(raw_s):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("structured features must be finite numbers")
            fv = float(v)
            hi = 1.0 if idx in self._UNIT_SLOTS else 20.0
            if fv < 0.0 or fv > hi:
                raise ValueError(f"structured[{idx}]={fv} out of valid range [0.0, {hi}]")
            out.append(fv)
        return out

    def encode(
        self,
        brief: str,
        structured: list[float] | None = None,
        *,
        language: str | None = None,
        action_mode: str = "reversible_write",
        verifier_strength: float = 0.65,
        has_tests: bool = True,
    ) -> tuple[list[float], float]:
        """Encode a brief into (phi, difficulty). Features are auto-extracted when `structured` is None."""
        if not isinstance(brief, str):
            raise TypeError("brief must be a str")
        if structured is None:
            structured, _ = extract_structured_features(
                brief, language=language, action_mode=action_mode, verifier_strength=verifier_strength, has_tests=has_tests
            )
        return self.encode_raw(brief, structured)

    def encode_raw(self, brief: str, structured: list[float]) -> tuple[list[float], float]:
        """Encode with an explicit 32-element structured vector (exact WASM parity path)."""
        if not isinstance(brief, str):
            raise TypeError("brief must be a str")
        raw_s = self._validate_structured(structured)
        std_vec = [
            max(-5.0, min(5.0, (raw_s[i] - self._struct_mean[i]) / self._struct_std[i]))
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
        _check_finite("difficulty", difficulty)
        beta = _check_finite("beta_lcb", beta_lcb, non_negative=True)
        gamma = _check_finite("gamma_ucb", gamma_ucb, non_negative=True)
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
            "pLcb": sigmoid(z_mean - beta * sigma),
            "pUcb": sigmoid(z_mean + gamma * sigma),
        }

    @staticmethod
    def cat_fisher_gain(
        phi: list[float],
        difficulty: float,
        mean: list[float],
        cov_upper: list[float],
    ) -> float:
        """Expected Var(alpha) reduction from probing a task (bit-exact port of `src/irt.zig` catFisherGain)."""
        s = BayesianIrtRouter.score_arm(phi, difficulty, mean, cov_upper, 0.0, 0.0)
        x = [1.0, *phi]
        s_phi = _sym_mat_vec(len(x), cov_upper, x)
        w = s["pPred"] * (1.0 - s["pPred"])
        denom = 1.0 + w * s["sigma"] * s["sigma"]
        gain = (w * s_phi[0] * s_phi[0]) / max(1e-12, denom)
        return gain if math.isfinite(gain) else 0.0

    @staticmethod
    def laplace_update(
        phi: list[float],
        difficulty: float,
        outcome_y: float,
        mean: list[float],
        cov_upper: list[float],
        min_var: float = 0.001,
        max_var: float = 4.0,
    ) -> tuple[list[float], list[float]]:
        """1-step online Bayesian Laplace/EKF posterior update (matches `src/irt.zig` laplaceOnlineUpdate)."""
        _check_finite("difficulty", difficulty)
        y = _check_finite("outcome_y", outcome_y, unit_interval=True)
        x = [1.0, *phi]
        d1 = len(x)
        z = sum(x[i] * mean[i] for i in range(d1)) - difficulty
        p = sigmoid(z)
        w = max(1e-6, p * (1.0 - p))
        s_phi = _sym_mat_vec(d1, cov_upper, x)
        q = max(0.0, sum(x[i] * s_phi[i] for i in range(d1)))
        denom = 1.0 + w * q
        mean_step = (y - p) / denom
        next_mean = [max(-12.0, min(12.0, mean[i] + mean_step * s_phi[i])) for i in range(d1)]
        cov_step = w / denom
        next_cov = list(cov_upper)
        idx = 0
        for r in range(d1):
            for c in range(r, d1):
                next_cov[idx] -= cov_step * s_phi[r] * s_phi[c]
                idx += 1
        return next_mean, _sanitize_cov(d1, next_cov, min_var, max_var)

    def score_silent_flaw(
        self,
        phi: list[float],
        arm: dict[str, Any],
        verifier_strength: float = 0.65,
        beta_lcb: float = 1.75,
        gamma_ucb: float = 1.0,
    ) -> dict[str, float]:
        """P(silent flaw | failure) head; difficulty-form bias matches `src/export.zig` & `pi-router.cjs`."""
        vs = _check_finite("verifier_strength", verifier_strength, unit_interval=True)
        sf_phi = [phi[idx] for idx in self._sf_axis_indices]
        sf_diff = (
            self._sf_bias
            + self._sf_kappa_verifier * vs
            - sum(w * v for w, v in zip(self._sf_w_axis, sf_phi))
        )
        return self.score_arm(sf_phi, sf_diff, arm["silentMean"], arm["silentCovUpper"], beta_lcb=beta_lcb, gamma_ucb=gamma_ucb)

    def _score_full(self, phi: list[float], diff: float, arm_key: str, vs: float, beta_lcb: float) -> dict[str, Any]:
        arm = self.arms[arm_key]
        sc = self.score_arm(phi, diff, arm["cleanMean"], arm["cleanCovUpper"], beta_lcb=beta_lcb)
        sf = self.score_silent_flaw(phi, arm, verifier_strength=vs, beta_lcb=beta_lcb, gamma_ucb=beta_lcb)
        return {
            "arm": arm_key,
            "verifiedCount": arm.get("verifiedCount", 0),
            **sc,
            "pSilentGivenFail": sf["pPred"],
            "pSilentPred": (1.0 - sc["pPred"]) * sf["pPred"],
            "pSilentUcb": (1.0 - sc["pLcb"]) * sf["pUcb"],
        }

    def rank_arms(
        self,
        brief: str,
        structured: list[float] | None = None,
        beta_lcb: float = 1.75,
        *,
        language: str | None = None,
        verifier_strength: float = 0.65,
    ) -> list[dict[str, Any]]:
        _check_finite("beta_lcb", beta_lcb, non_negative=True)
        vs = _check_finite("verifier_strength", verifier_strength, unit_interval=True)
        phi, diff = self.encode(brief, structured, language=language, verifier_strength=vs)
        rows = [self._score_full(phi, diff, k, vs, beta_lcb) for k in self.arms]
        rows.sort(key=lambda r: r["pLcb"], reverse=True)
        return rows

    def estimate_cost(self, arm_key: str, costs: dict[str, float] | None = None) -> float:
        """Explicit `costs[arm_key]` -> reference price table -> neutral 1.0."""
        if costs is not None and arm_key in costs:
            return _check_finite("costs[%s]" % arm_key, costs[arm_key], non_negative=True)
        models = (self.reference_prices or {}).get("models", {})
        base, _, effort = arm_key.partition(":")
        entry = models.get(base)
        if entry is None:
            best = ""
            for k in models:
                if k != "default" and base.startswith(k) and len(k) > len(best):
                    best = k
            entry = models.get(best) if best else models.get("default")
        if entry is None or "estCostPerTaskUsd" not in entry:
            return 1.0
        return float(entry["estCostPerTaskUsd"]) * _EFFORT_COST_MULT.get(effort, 1.0)

    def route(
        self,
        brief: str,
        *,
        structured: list[float] | None = None,
        language: str | None = None,
        action_mode: str = "reversible_write",
        has_tests: bool | None = None,
        candidate_arms: list[str] | None = None,
        costs: dict[str, float] | None = None,
        lambda_cost: float | None = None,
        max_silent_ucb: float | None = None,
        min_clean_lcb: float | None = None,
        allow_cascade: bool = True,
        has_verifier: bool = False,
        verifier_strength: float | None = None,
        beta_lcb: float = 1.75,
    ) -> dict[str, Any]:
        """Unified cost/risk-aware routing shared with Pi: direct arm, verified cascade (has_verifier=True), or fail-closed abstain."""
        if not isinstance(brief, str):
            raise TypeError("brief must be a str")
        lam_c = float(self.policy_defaults.get("lambdaCost", 0.10)) if lambda_cost is None else lambda_cost
        lam_c = _check_finite("lambda_cost", lam_c, non_negative=True)
        beta = _check_finite("beta_lcb", beta_lcb, non_negative=True)
        if max_silent_ucb is not None:
            max_silent_ucb = _check_finite("max_silent_ucb", max_silent_ucb, unit_interval=True)
        if min_clean_lcb is not None:
            min_clean_lcb = _check_finite("min_clean_lcb", min_clean_lcb, unit_interval=True)
        vs_in = 0.65 if verifier_strength is None else verifier_strength
        vs = _check_finite("verifier_strength", vs_in, unit_interval=True)
        ht = (vs >= 0.5) if has_tests is None else bool(has_tests)

        def result(decision: str, reason: str, **kw: Any) -> dict[str, Any]:
            out = {
                "decision": decision, "reason": reason, "selected": None, "cascade": None,
                "safest_fallback": None, "difficulty": None, "phi": None, "axes_dict": None,
                "verifier_strength": vs, "candidates": [],
            }
            out.update(kw)
            return out

        validated_s: list[float] | None = None
        if structured is not None:
            validated_s = self._validate_structured(structured)
        if is_empty_brief(brief) and (validated_s is None or not any(v != 0.0 for v in validated_s)):
            return result("abstain", "empty_or_uninformative_brief")
        if validated_s is None:
            validated_s, _ = extract_structured_features(
                brief, language=language, action_mode=action_mode, verifier_strength=vs, has_tests=ht
            )
        phi, diff = self.encode_raw(brief, validated_s)
        axes_dict = {name: phi[i] for i, name in enumerate(self.axes)}
        raw_keys = list(candidate_arms) if candidate_arms is not None else list(self.arms)
        keys: list[str] = []
        seen_k: set[str] = set()
        for k in raw_keys:
            if k not in self.arms:
                raise ValueError(f"unknown candidate arm {k!r}")
            if k not in seen_k:
                seen_k.add(k)
                keys.append(k)
        if not keys:
            return result("abstain", "no_candidate_arms", difficulty=diff, phi=phi, axes_dict=axes_dict)

        cands = []
        for k in keys:
            row = self._score_full(phi, diff, k, vs, beta)
            row["estCost"] = self.estimate_cost(k, costs)
            row["utility"] = row["pPred"] - lam_c * row["estCost"]
            vetoes = []
            if max_silent_ucb is not None and row["pSilentUcb"] > max_silent_ucb:
                vetoes.append("max_silent_ucb")
            if min_clean_lcb is not None and row["pLcb"] < min_clean_lcb:
                vetoes.append("min_clean_lcb")
            row["vetoes"] = vetoes
            cands.append(row)
        base = dict(difficulty=diff, phi=phi, axes_dict=axes_dict, candidates=cands)
        ok = [c for c in cands if not c["vetoes"]]
        if not ok:
            safest = min(cands, key=lambda c: (-c["pLcb"], c["arm"]))
            return result("abstain", "all_candidates_vetoed", safest_fallback=safest["arm"], **base)

        def _better_order(key_a: str, val_a: float, key_b: str, val_b: float) -> bool:
            if abs(val_a - val_b) > 1e-12:
                return val_a > val_b
            return key_a < key_b

        best = ok[0]
        for c in ok[1:]:
            if _better_order(c["arm"], c["utility"], best["arm"], best["utility"]):
                best = c
        decision, reason, cascade = "direct", "best_direct_utility", None
        if allow_cascade and has_verifier:
            r_same = float(self.policy_defaults.get("cascadeLatentCorrSameLab", 0.72))
            r_cross = float(self.policy_defaults.get("cascadeLatentCorrCrossLab", 0.66))
            fail_mult = float(self.policy_defaults.get("cascadeFailCostMult", 1.20))
            best_u = best["utility"]
            best_pair_key = ""
            for c1 in cands:
                for c2 in ok:
                    if c1 is c2 or c1["estCost"] >= c2["estCost"] * 0.85 or c2["pPred"] < c1["pPred"]:
                        continue
                    same = c1["arm"].split("/")[0] == c2["arm"].split("/")[0]
                    cond = cond_cascade_pass_prob(c1["pPred"], c2["pPred"], r_same if same else r_cross)
                    p_both = c1["pPred"] + (1.0 - c1["pPred"]) * cond
                    exp_cost = c1["estCost"] + (1.0 - c1["pPred"]) * c2["estCost"] * fail_mult
                    u = p_both - lam_c * exp_cost
                    pair_key = f"{c1['arm']}->{c2['arm']}"
                    if u > best["utility"] and (cascade is None or _better_order(pair_key, u, best_pair_key, best_u)):
                        best_u = u
                        best_pair_key = pair_key
                        cascade = {
                            "stage1": c1["arm"], "stage2": c2["arm"], "pBoth": p_both,
                            "expectedCost": exp_cost, "utility": u, "latentCorr": r_same if same else r_cross,
                        }
            if cascade is not None:
                decision, reason = "cascade", "cascade_beats_best_direct"
        selected = cascade["stage1"] if cascade else best["arm"]
        safest = min(ok, key=lambda c: (-c["pLcb"], c["arm"]))["arm"]
        return result(decision, reason, selected=selected, cascade=cascade, safest_fallback=safest, **base)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: reference_loader.py <pack_dir> [brief]")
        sys.exit(2)
    r = BayesianIrtRouter.from_safetensors(sys.argv[1])
    brief = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "Fix unsafe raw pointer aliasing bug in src/ring.rs"
    print(f"CDEngine route for brief: {brief!r}")
    out = r.route(brief)
    print(f"  decision={out['decision']} reason={out['reason']}")
    print(f"  selected={out['selected']} cascade={out['cascade']}")
    if out["difficulty"] is not None:
        print(f"  difficulty={out['difficulty']:.3f}")
        top = sorted(out["axes_dict"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        print("  top axes: " + ", ".join(f"{k}={v:+.2f}" for k, v in top))
        row = next((c for c in out["candidates"] if c["arm"] == out["selected"]), None)
        if row:
            print(
                f"  pPred={100*row['pPred']:.1f}% pLCB={100*row['pLcb']:.1f}% "
                f"pSilentUcb={100*row['pSilentUcb']:.2f}% estCost=${row['estCost']:.3f}"
            )
