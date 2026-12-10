//! Public-only v1 artifact exporter (`r3.4`) for the universal Bayesian IRT router.
//! Zero runtime or framework-specific dependencies: reads ONLY public benchmark
//! caches (`./.cache/{swebench,tb2,msb,swe-rebench,longtail,lhtb}-{tasks,outcomes}.jsonl`),
//! trains the 16-axis interpretable + binary-TF sparse-hashed MIRT encoder with
//! task-equalized Adam optimization, learned 3-class silent-flaw head, and equated
//! 15-provider frontier arm posteriors, and emits:
//!   - `<out_dir>/router-encoder.json`
//!   - `<out_dir>/router-arms.json`

const std = @import("std");
const Io = std.Io;
const core = @import("router_core");
const math = core.math;
const hash = core.hash;
const irt = core.irt;

const N_STRUCT: usize = 32;
const N_BUCKETS: usize = 2048;
const D: usize = 16;
const D1: usize = D + 1;
const ULEN: usize = math.upperLen(D1);
const D_SILENT: usize = 8;
const DS1: usize = D_SILENT + 1;
const SULEN: usize = math.upperLen(DS1);
const ACTIVE_TEXT_AXES: usize = 8;
const N_FAMILIES: usize = 8;

const PRIOR_ALPHA_VAR: f64 = 1.50;
const PRIOR_AXIS_VARS = [D]f64{
    0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004,
    0.03,  0.03,  0.03,  0.03,  0.03,  0.03,  0.004, 0.004,
};
const SILENT_ALPHA_VAR: f64 = 0.85;
const SILENT_AXIS_VAR: f64 = 0.03;

const AXIS_NAMES = [D][]const u8{
    "reasoning_depth",
    "systems_unsafe",
    "concurrency_state",
    "multi_file_coupling",
    "repo_nav_scale",
    "tool_discipline",
    "spec_ambiguity",
    "algo_math_gpu",
    "lang_rust_zig",
    "lang_c_cpp_asm",
    "lang_ts_js",
    "lang_python",
    "lang_go_shell",
    "lang_jvm",
    "verifier_weakness",
    "retry_hardness",
};

const SILENT_AXIS_INDICES = [D_SILENT]usize{ 0, 1, 2, 3, 5, 6, 7, 14 };

const TaskRow = struct {
    instance_id: []const u8,
    split: []const u8,
    repo: []const u8,
    language: []const u8,
    problem_statement: []const u8,
};

const OutcomeRow = struct {
    instance_id: []const u8,
    split: []const u8,
    scaffold: []const u8 = "mini-swe-agent",
    lab: []const u8,
    model_id: []const u8,
    resolved: bool,
    outcome: []const u8 = "",
    api_calls: f64 = 0,
    cost_usd: f64 = 0,
};

const SparseEntry = struct {
    idx: u16,
    val: f32,
};

const Task = struct {
    id: []const u8,
    family_idx: usize,
    raw_struct: [N_STRUCT]f64,
    buckets: [N_BUCKETS]f32,
    sparse: []const SparseEntry,
};

const ArmMeta = struct {
    key: []const u8,
    provider: []const u8,
    model: []const u8,
    thinking: []const u8,
};

const OutcomeKind = enum {
    clean_pass,
    honest_fail,
    silent_flaw,
    unknown_fail,
};

const Obs = struct {
    task_idx: usize,
    arm_idx: usize,
    scaffold_idx: usize,
    resolved: f64,
    inv_runs: f64,
    kind: OutcomeKind,
    cost_usd: f64,
};

inline fn isWordChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

/// ASCII case-insensitive word-boundary keyword matcher (canonical across Zig, Python, JS).
fn containsAnyWordCi(haystack: []const u8, needles: []const []const u8) f64 {
    for (needles) |needle| {
        if (needle.len == 0 or needle.len > haystack.len) continue;
        const left_word = isWordChar(needle[0]);
        const right_word = isWordChar(needle[needle.len - 1]);
        var i: usize = 0;
        const limit = haystack.len - needle.len + 1;
        while (i < limit) : (i += 1) {
            if (left_word and i > 0 and isWordChar(haystack[i - 1])) continue;
            if (right_word and i + needle.len < haystack.len and isWordChar(haystack[i + needle.len])) continue;
            var matched = true;
            for (0..needle.len) |j| {
                const c = haystack[i + j];
                const lc = if (c >= 'A' and c <= 'Z') c + 32 else c;
                if (lc != needle[j]) {
                    matched = false;
                    break;
                }
            }
            if (matched) return 1.0;
        }
    }
    return 0.0;
}

fn eqlIgnoreCaseAscii(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        const la = if (ca >= 'A' and ca <= 'Z') ca + 32 else ca;
        const lb = if (cb >= 'A' and cb <= 'Z') cb + 32 else cb;
        if (la != lb) return false;
    }
    return true;
}

/// Byte count ignoring tails of identical 1-byte or alternating 2-byte runs longer than 16.
fn effectiveLen(raw: []const u8) usize {
    var total: usize = 0;
    var run1: usize = 0;
    var run2: usize = 0;
    for (raw, 0..) |c, idx| {
        run1 = if (idx >= 1 and c == raw[idx - 1]) run1 + 1 else 1;
        run2 = if (idx >= 2 and c == raw[idx - 2]) run2 + 1 else 1;
        if (run1 <= 16 and run2 <= 16) total += 1;
    }
    return total;
}

/// Canonical 32-feature structured extractor (shared across Zig, Python, JS).
fn extractStructured32(text: []const u8, lang: []const u8) [N_STRUCT]f64 {
    var f: [N_STRUCT]f64 = @splat(0.0);
    const capped = if (text.len > hash.MAX_BRIEF_BYTES) text[0..hash.MAX_BRIEF_BYTES] else text;

    var lines: usize = 1;
    var backticks: usize = 0;
    var path_tokens: usize = 0;
    var checklist: usize = 0;
    var line_start = true;
    var i: usize = 0;
    while (i < capped.len) : (i += 1) {
        const ch = capped[i];
        if (ch == '\n') {
            lines += 1;
            line_start = true;
            continue;
        }
        if (line_start and (ch == '-' or ch == '*') and i + 1 < capped.len and capped[i + 1] == ' ') {
            checklist += 1;
            line_start = false;
        } else if (ch != ' ' and ch != '\t') {
            line_start = false;
        }
        if (i + 2 < capped.len and ch == '`' and capped[i + 1] == '`' and capped[i + 2] == '`') {
            backticks += 1;
            i += 2;
        }
        if (ch == '/' and i > 0 and i + 1 < capped.len) {
            const prev = capped[i - 1];
            const next = capped[i + 1];
            if (((prev >= 'a' and prev <= 'z') or (prev >= 'A' and prev <= 'Z') or prev == '.' or prev == '_') and
                ((next >= 'a' and next <= 'z') or (next >= 'A' and next <= 'Z') or next == '_'))
            {
                path_tokens += 1;
            }
        }
    }

    const code_blocks = backticks / 2;
    const paths_capped = @min(path_tokens, 64);

    // Channel 1: Action / Risk / Brief Structure (0..17)
    f[0] = 0.0; // read_only
    f[1] = 1.0; // reversible_write
    f[2] = 0.0; // irreversible_or_shell
    f[3] = 0.65; // verifierStrength
    const eff_len = effectiveLen(capped);
    f[4] = @log(1.0 + @as(f64, @floatFromInt(eff_len)));
    f[5] = @log(1.0 + @as(f64, @floatFromInt(lines)));
    f[6] = @log(1.0 + @as(f64, @floatFromInt(code_blocks)));
    f[7] = @log(1.0 + @as(f64, @floatFromInt(paths_capped)));
    f[8] = @log(1.0 + @as(f64, @floatFromInt(@min(checklist, 64))));
    f[9] = containsAnyWordCi(capped, &.{ "unsafe", "ffi", "extern \"c\"", "raw pointer", "transmute", "allocator", "mmap", "lifetime", "lifetimes", "borrow checker", "segfault", "use-after-free", "buffer", "overflow", "memory", "pointer", "pointers" });
    f[10] = containsAnyWordCi(capped, &.{ "mutex", "atomic", "atomics", "lock-free", "deadlock", "deadlocks", "race", "race condition", "data race", "async", "await", "concurrent", "concurrency", "semaphore", "thread", "threads", "signal", "timeout", "timeouts", "parallel" });
    f[11] = containsAnyWordCi(capped, &.{ "wgsl", "cuda", "spir-v", "shader", "shaders", "kernel", "kernels", "simd", "avx", "fft", "matrix", "tensor", "tensors", "algorithm", "algorithms", "complexity", "optimize", "optimization" });
    f[12] = containsAnyWordCi(capped, &.{ "auth", "oauth", "jwt", "authentication", "authorize", "authorization", "crypto", "cipher", "sandbox", "permission", "permissions", "privilege", "injection", "sandbox escape", "shell escape", "vulnerability", "vulnerabilities", "sanitize", "certificate", "credential", "credentials", "csrf", "xss" });
    f[13] = containsAnyWordCi(capped, &.{ "parser", "parsers", "parse", "parsing", "ast", "lexer", "grammar", "generic", "generics", "template", "templates", "compiler", "macro", "macros", "schema", "typecheck", "typeerror" });
    f[14] = containsAnyWordCi(capped, &.{ "ci status", "tail log", "wait for ci", "poll status", "boilerplate", "normalize csv", ".env.example", "run formatter", "auto-format" });
    f[15] = containsAnyWordCi(capped, &.{ "find all callers", "call graph", "read-only", "summarize", "inspect", "explain", "where is", "audit" });
    const amb_kw = containsAnyWordCi(capped, &.{ "redesign", "architect", "architecture", "improve", "refactor the", "best approach", "strategy" });
    const raw_amb = 0.5 * amb_kw + (if (paths_capped == 0) @as(f64, 0.35) else 0.0) + (if (checklist == 0 and code_blocks == 0 and eff_len < 180) @as(f64, 0.25) else 0.0);
    f[16] = @min(1.0, raw_amb);
    f[17] = 0.0; // priorFailedCount

    // Channel 2 (18..22)
    f[22] = 1.0; // hasTests

    // Language one-hot (23..28): 6 major language clusters
    if (eqlIgnoreCaseAscii(lang, "rust") or eqlIgnoreCaseAscii(lang, "zig")) {
        f[23] = 1.0;
    } else if (eqlIgnoreCaseAscii(lang, "c") or eqlIgnoreCaseAscii(lang, "cpp")) {
        f[24] = 1.0;
    } else if (eqlIgnoreCaseAscii(lang, "typescript") or eqlIgnoreCaseAscii(lang, "javascript")) {
        f[25] = 1.0;
    } else if (eqlIgnoreCaseAscii(lang, "python")) {
        f[26] = 1.0;
    } else if (eqlIgnoreCaseAscii(lang, "go") or eqlIgnoreCaseAscii(lang, "shell")) {
        f[27] = 1.0;
    } else if (eqlIgnoreCaseAscii(lang, "java") or eqlIgnoreCaseAscii(lang, "kotlin") or eqlIgnoreCaseAscii(lang, "scala") or eqlIgnoreCaseAscii(lang, "gpu_shader")) {
        f[28] = 1.0;
    }

    // Channel 3 (29..31): streaming session digest -> 0 during pre-launch benchmark tasks
    return f;
}

fn splitToFamilyIdx(split: []const u8) usize {
    if (std.mem.eql(u8, split, "verified")) return 0;
    if (std.mem.eql(u8, split, "multilingual")) return 1;
    if (std.mem.eql(u8, split, "terminal_bench_2")) return 2;
    if (std.mem.eql(u8, split, "multi_swebench")) return 3;
    if (std.mem.eql(u8, split, "rebench_py_2026_spring")) return 4;
    if (std.mem.eql(u8, split, "rebench_multi_2026_07")) return 5;
    if (std.mem.eql(u8, split, "longtail_swe_2026")) return 6;
    return 7; // lhtb_2_2026 / other
}

const CanonArm = struct {
    provider: []const u8,
    model: []const u8,
    thinking: []const u8,
};

/// Normalizes cross-benchmark model IDs and splits explicit `@effort` tags.
fn canonicalizePublicArm(lab: []const u8, raw_model_id: []const u8) CanonArm {
    var base = raw_model_id;
    var effort: []const u8 = "medium";
    if (std.mem.indexOfScalar(u8, raw_model_id, '@')) |at| {
        base = raw_model_id[0..at];
        const e = raw_model_id[at + 1 ..];
        if (std.mem.eql(u8, e, "off") or std.mem.eql(u8, e, "minimal") or std.mem.eql(u8, e, "low") or
            std.mem.eql(u8, e, "medium") or std.mem.eql(u8, e, "high") or std.mem.eql(u8, e, "xhigh") or std.mem.eql(u8, e, "max"))
        {
            effort = e;
        }
    }

    if (std.mem.eql(u8, base, "opus-4.6") or std.mem.eql(u8, base, "claude-4-6-opus") or std.mem.eql(u8, base, "claude-opus-4.6")) {
        return .{ .provider = "anthropic", .model = "claude-opus-4-6", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-4-5-opus") or std.mem.eql(u8, base, "claude-opus-4.5")) {
        return .{ .provider = "anthropic", .model = "claude-opus-4-5", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-4-5-sonnet")) {
        return .{ .provider = "anthropic", .model = "claude-sonnet-4-5", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-4-5-haiku")) {
        return .{ .provider = "anthropic", .model = "claude-haiku-4-5", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-3.5-sonnet-oct-")) {
        return .{ .provider = "anthropic", .model = "claude-3-5-sonnet", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-opus-4.7")) {
        return .{ .provider = "anthropic", .model = "claude-opus-4-7", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-opus-4.8")) {
        return .{ .provider = "anthropic", .model = "claude-opus-4-8", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-sonnet-4.6")) {
        return .{ .provider = "anthropic", .model = "claude-sonnet-4-6", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "claude-opus-5.5")) {
        return .{ .provider = "anthropic", .model = "claude-opus-5-5", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "deepseek-3-2") or std.mem.eql(u8, base, "deepseek-v3.2")) {
        return .{ .provider = "deepseek", .model = "deepseek-v3.2", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "minimax-2-5") or std.mem.eql(u8, base, "minimax-m2.5")) {
        return .{ .provider = "minimax", .model = "minimax-m2.5", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "kimi-k2-5") or std.mem.eql(u8, base, "kimi-k2.5")) {
        return .{ .provider = "moonshot", .model = "kimi-k2.5", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "gemini-3.1-pro") or std.mem.eql(u8, base, "gemini-3.1-pro-preview")) {
        return .{ .provider = "google", .model = "gemini-3.1-pro", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "doubao-seed-2-1-pro")) {
        return .{ .provider = "bytedance", .model = "doubao-seed-2.1-pro", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "gpt-5-2") or std.mem.eql(u8, base, "gpt-5.2")) {
        return .{ .provider = "openai", .model = "gpt-5.2", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "gpt-5-2-codex")) {
        return .{ .provider = "openai", .model = "gpt-5.2-codex", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "openai-o1")) {
        return .{ .provider = "openai", .model = "o1", .thinking = effort };
    }
    if (std.mem.eql(u8, base, "openai-o3-mini-high")) {
        return .{ .provider = "openai", .model = "o3-mini", .thinking = "high" };
    }
    return .{ .provider = lab, .model = base, .thinking = effort };
}

fn adamUpdateSlice(arr: []f64, grad: []const f64, m: []f64, v: []f64, lr: f64, lam: f64, step: usize, start: usize, end: usize) void {
    const b1: f64 = 0.9;
    const b2: f64 = 0.999;
    const eps: f64 = 1e-8;
    const sf: f64 = @floatFromInt(step);
    const c1 = 1.0 - std.math.pow(f64, b1, sf);
    const c2 = 1.0 - std.math.pow(f64, b2, sf);
    for (start..end) |i| {
        const g = grad[i] + lam * arr[i];
        m[i] = b1 * m[i] + (1.0 - b1) * g;
        v[i] = b2 * v[i] + (1.0 - b2) * g * g;
        arr[i] -= lr * (m[i] / c1) / (@sqrt(v[i] / c2) + eps);
    }
}

fn fitArmMapDim(
    comptime dim1: usize,
    obs: []const Obs,
    arm_idx: usize,
    phis: []const [dim1 - 1]f64,
    diffs: []const f64,
    family_offsets: ?*const [N_FAMILIES]f64,
    scaf_offsets: ?[]const f64,
    tasks: []const Task,
    prior_mean: *const [dim1]f64,
    prior_cov: *const [math.upperLen(dim1)]f64,
    use_silent_label: bool,
    mean_out: *[dim1]f64,
    cov_out: *[math.upperLen(dim1)]f64,
) !usize {
    const ulen = math.upperLen(dim1);
    var p0: [ulen]f64 = undefined;
    try math.choleskyInvert(dim1, prior_cov, &p0);

    var eff_count: f64 = 0.0;
    for (obs) |o| {
        if (o.arm_idx != arm_idx) continue;
        if (use_silent_label and o.kind != .honest_fail and o.kind != .silent_flaw) continue;
        eff_count += o.inv_runs;
    }
    const count_int: usize = @intFromFloat(@round(eff_count));
    if (count_int == 0) {
        mean_out.* = prior_mean.*;
        cov_out.* = prior_cov.*;
        return 0;
    }

    var theta: [dim1]f64 = prior_mean.*;
    var grad: [dim1]f64 = undefined;
    var diff_vec: [dim1]f64 = undefined;
    var p0_diff: [dim1]f64 = undefined;
    var step: [dim1]f64 = undefined;
    var hess: [ulen]f64 = undefined;
    var chol: [dim1 * dim1]f64 = undefined;

    for (0..irt.MAX_NEWTON_ITERS) |_| {
        for (0..dim1) |i| diff_vec[i] = theta[i] - prior_mean[i];
        try math.symMatVec(dim1, &p0, &diff_vec, &p0_diff);
        grad = p0_diff;
        hess = p0;

        for (obs) |o| {
            if (o.arm_idx != arm_idx) continue;
            if (use_silent_label and o.kind != .honest_fail and o.kind != .silent_flaw) continue;
            var phi1: [dim1]f64 = undefined;
            phi1[0] = 1.0;
            @memcpy(phi1[1..dim1], &phis[o.task_idx]);
            const fam = if (family_offsets) |fo| fo[tasks[o.task_idx].family_idx] else 0.0;
            const scaf = if (scaf_offsets) |so| so[o.scaffold_idx] else 0.0;
            const y: f64 = if (use_silent_label)
                (if (o.kind == .silent_flaw) 1.0 else 0.0)
            else
                o.resolved;
            const p = math.sigmoid(math.dot(&phi1, &theta) + fam + scaf - diffs[o.task_idx]);
            const r = o.inv_runs * (p - y);
            const w = o.inv_runs * @max(1e-6, p * (1.0 - p));
            for (0..dim1) |i| grad[i] += r * phi1[i];
            var idx: usize = 0;
            for (0..dim1) |row| {
                const wr = w * phi1[row];
                for (row..dim1) |col| {
                    hess[idx] += wr * phi1[col];
                    idx += 1;
                }
            }
        }

        try math.choleskyDecompose(dim1, &hess, &chol);
        try math.choleskySolve(dim1, &chol, &grad, &step);
        var max_step: f64 = 0.0;
        for (0..dim1) |i| max_step = @max(max_step, @abs(step[i]));
        const damp: f64 = if (max_step > 2.0) 2.0 / max_step else 1.0;
        for (0..dim1) |i| theta[i] = math.clampFinite(theta[i] - damp * step[i], -10.0, 10.0);
        if (max_step < 1e-7) break;
    }

    hess = p0;
    for (obs) |o| {
        if (o.arm_idx != arm_idx) continue;
        if (use_silent_label and o.kind != .honest_fail and o.kind != .silent_flaw) continue;
        var phi1: [dim1]f64 = undefined;
        phi1[0] = 1.0;
        @memcpy(phi1[1..dim1], &phis[o.task_idx]);
        const fam = if (family_offsets) |fo| fo[tasks[o.task_idx].family_idx] else 0.0;
        const scaf = if (scaf_offsets) |so| so[o.scaffold_idx] else 0.0;
        const p = math.sigmoid(math.dot(&phi1, &theta) + fam + scaf - diffs[o.task_idx]);
        const w = o.inv_runs * @max(1e-6, p * (1.0 - p));
        var idx: usize = 0;
        for (0..dim1) |row| {
            const wr = w * phi1[row];
            for (row..dim1) |col| {
                hess[idx] += wr * phi1[col];
                idx += 1;
            }
        }
    }
    mean_out.* = theta;
    try math.choleskyInvert(dim1, &hess, cov_out);
    try math.sanitizeCovariance(dim1, cov_out, 0.001, 4.0);
    return count_int;
}

fn writeJsonFloatSlice(buf: *std.ArrayList(u8), gpa: std.mem.Allocator, vals: []const f64) !void {
    try buf.append(gpa, '[');
    for (vals, 0..) |v, i| {
        if (i > 0) try buf.append(gpa, ',');
        const clean = if (std.math.isFinite(v)) (@round(v * 100000.0) / 100000.0) else 0.0;
        const s = try std.fmt.allocPrint(gpa, "{d}", .{clean});
        try buf.appendSlice(gpa, s);
    }
    try buf.append(gpa, ']');
}

fn encodeBase64(gpa: std.mem.Allocator, raw: []const i8) ![]const u8 {
    const u8_slice: []const u8 = @ptrCast(raw);
    const out_len = std.base64.standard.Encoder.calcSize(u8_slice.len);
    const dst = try gpa.alloc(u8, out_len);
    _ = std.base64.standard.Encoder.encode(dst, u8_slice);
    return dst;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;

    var out_dir: []const u8 = "./packs/coding-agent-v1";
    var args_it = try init.minimal.args.iterateAllocator(arena);
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--out-dir")) {
            if (args_it.next()) |v| out_dir = v;
        }
    }

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    // 1. Load ALL 6 strictly public benchmarks (zero private or personal data)
    const task_files = [_][]const u8{
        "./.cache/swebench-tasks.jsonl",
        "./.cache/tb2-tasks.jsonl",
        "./.cache/msb-tasks.jsonl",
        "./.cache/swe-rebench-tasks.jsonl",
        "./.cache/longtail-tasks.jsonl",
        "./.cache/lhtb-tasks.jsonl",
    };
    const outcome_files = [_][]const u8{
        "./.cache/swebench-outcomes.jsonl",
        "./.cache/tb2-outcomes.jsonl",
        "./.cache/msb-outcomes.jsonl",
        "./.cache/swe-rebench-outcomes.jsonl",
        "./.cache/longtail-outcomes.jsonl",
        "./.cache/lhtb-outcomes.jsonl",
    };

    var tasks_list: std.ArrayList(Task) = .empty;
    var task_id_to_idx: std.StringHashMapUnmanaged(usize) = .empty;

    for (task_files) |tf| {
        const bytes = try Io.Dir.cwd().readFileAlloc(io, tf, arena, .limited(128 * 1024 * 1024));
        var it = std.mem.splitScalar(u8, bytes, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0) continue;
            const parsed = try std.json.parseFromSlice(TaskRow, arena, line, .{ .ignore_unknown_fields = true });
            const row = parsed.value;
            if (task_id_to_idx.contains(row.instance_id)) continue;

            var buckets: [N_BUCKETS]f32 = undefined;
            _ = hash.hashBriefText(row.problem_statement, &buckets);
            var sp_list: std.ArrayList(SparseEntry) = .empty;
            for (buckets, 0..) |bv, bi| {
                if (bv != 0.0) try sp_list.append(arena, .{ .idx = @intCast(bi), .val = bv });
            }
            const idx = tasks_list.items.len;
            try tasks_list.append(arena, .{
                .id = row.instance_id,
                .family_idx = splitToFamilyIdx(row.split),
                .raw_struct = extractStructured32(row.problem_statement, row.language),
                .buckets = buckets,
                .sparse = sp_list.items,
            });
            try task_id_to_idx.put(arena, row.instance_id, idx);
        }
    }

    var arms_list: std.ArrayList(ArmMeta) = .empty;
    var arm_map: std.StringHashMapUnmanaged(usize) = .empty;
    var scaf_map: std.StringHashMapUnmanaged(usize) = .empty;
    var obs_list: std.ArrayList(Obs) = .empty;

    for (outcome_files) |of| {
        const bytes = try Io.Dir.cwd().readFileAlloc(io, of, arena, .limited(128 * 1024 * 1024));
        var it = std.mem.splitScalar(u8, bytes, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0) continue;
            const parsed = try std.json.parseFromSlice(OutcomeRow, arena, line, .{ .ignore_unknown_fields = true });
            const row = parsed.value;
            const task_idx = task_id_to_idx.get(row.instance_id) orelse continue;

            const canon = canonicalizePublicArm(row.lab, row.model_id);
            const arm_key = try std.fmt.allocPrint(arena, "{s}/{s}:{s}", .{ canon.provider, canon.model, canon.thinking });
            const arm_idx = arm_map.get(arm_key) orelse blk: {
                const ni = arms_list.items.len;
                try arms_list.append(arena, .{
                    .key = arm_key,
                    .provider = canon.provider,
                    .model = canon.model,
                    .thinking = canon.thinking,
                });
                try arm_map.put(arena, arm_key, ni);
                break :blk ni;
            };
            const scaf_idx = scaf_map.get(row.scaffold) orelse blk: {
                const ns = scaf_map.count();
                try scaf_map.put(arena, row.scaffold, ns);
                break :blk ns;
            };

            const kind: OutcomeKind = if (std.mem.eql(u8, row.outcome, "clean_pass") or row.resolved)
                .clean_pass
            else if (std.mem.eql(u8, row.outcome, "honest_fail"))
                .honest_fail
            else if (std.mem.eql(u8, row.outcome, "silent_flaw"))
                .silent_flaw
            else
                .unknown_fail;

            try obs_list.append(arena, .{
                .task_idx = task_idx,
                .arm_idx = arm_idx,
                .scaffold_idx = scaf_idx,
                .resolved = if (row.resolved) 1.0 else 0.0,
                .inv_runs = 1.0,
                .kind = kind,
                .cost_usd = row.cost_usd,
            });
        }
    }

    const tasks = tasks_list.items;
    const arms = arms_list.items;
    const obs = obs_list.items;
    const n_scaffolds = @max(1, scaf_map.count());

    // Compute per-(task, arm) run multiplicity so multi-run benchmarks (5x SWE-rebench, 3x Longtail)
    // contribute 1.0 effective sample per (task, arm) pair (zero pseudo-replication!).
    var pair_counts: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    for (obs) |o| {
        const key = (@as(u64, @intCast(o.task_idx)) << 20) | @as(u64, @intCast(o.arm_idx));
        const gop = try pair_counts.getOrPut(arena, key);
        if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
    }
    const task_unique_w = try arena.alloc(f64, tasks.len);
    @memset(task_unique_w, 0.0);
    for (obs) |*o| {
        const key = (@as(u64, @intCast(o.task_idx)) << 20) | @as(u64, @intCast(o.arm_idx));
        const cnt = pair_counts.get(key) orelse 1;
        o.inv_runs = 1.0 / @as(f64, @floatFromInt(cnt));
        task_unique_w[o.task_idx] += o.inv_runs;
    }

    var lab_set: std.StringHashMapUnmanaged(void) = .empty;
    for (arms) |a| try lab_set.put(arena, a.provider, {});

    try out.print("Public-only r3.4 exporter loaded: {d} tasks, {d} canonical arms ({d} providers), {d} outcomes across 6 benchmark families\n", .{
        tasks.len, arms.len, lab_set.count(), obs.len,
    });

    // 2. Standardize continuous log-count features (4..8) with gentle scale floor (>=1.5);
    // keep [0,1] indicators & domain-invariant channels (0..3, 9..31) at mean=0, std=1.
    var struct_mean: [N_STRUCT]f64 = @splat(0.0);
    var struct_std: [N_STRUCT]f64 = @splat(1.0);
    const nf: f64 = @max(1.0, @as(f64, @floatFromInt(tasks.len)));
    for (4..9) |j| {
        var sum: f64 = 0.0;
        for (tasks) |*t| sum += t.raw_struct[j];
        struct_mean[j] = sum / nf;
        var vacc: f64 = 0.0;
        for (tasks) |*t| {
            const dv = t.raw_struct[j] - struct_mean[j];
            vacc += dv * dv;
        }
        struct_std[j] = @max(1.5, @sqrt(vacc / nf));
    }

    const x_std = try arena.alloc([N_STRUCT]f64, tasks.len);
    for (tasks, 0..) |*t, ti| {
        for (0..N_STRUCT) |j| {
            x_std[ti][j] = math.clampFinite((t.raw_struct[j] - struct_mean[j]) / struct_std[j], -5.0, 5.0);
        }
    }

    // 3. Fit task-equalized difficulty model b(x) via Adam with Fisher-matched L2
    //    (language one-hots f[23..28] are kept OUT of global b(x) so benchmark curation
    //    never biases cross-language difficulty; they live purely in phi(x)!).
    var b_bias: f64 = 0.0;
    var m_bias: f64 = 0.0;
    var v_bias: f64 = 0.0;
    var w_b_struct: [N_STRUCT]f64 = @splat(0.0);
    var m_bs: [N_STRUCT]f64 = @splat(0.0);
    var v_bs: [N_STRUCT]f64 = @splat(0.0);
    var w_b_text: [N_BUCKETS]f64 = @splat(0.0);
    var m_bt: [N_BUCKETS]f64 = @splat(0.0);
    var v_bt: [N_BUCKETS]f64 = @splat(0.0);

    const alphas = try arena.alloc(f64, arms.len);
    @memset(alphas, 0.0);
    const m_a = try arena.alloc(f64, arms.len);
    @memset(m_a, 0.0);
    const v_a = try arena.alloc(f64, arms.len);
    @memset(v_a, 0.0);

    const scaf_off = try arena.alloc(f64, n_scaffolds);
    @memset(scaf_off, 0.0);
    const m_s = try arena.alloc(f64, n_scaffolds);
    @memset(m_s, 0.0);
    const v_s = try arena.alloc(f64, n_scaffolds);
    @memset(v_s, 0.0);

    var fam_off: [N_FAMILIES]f64 = @splat(0.0);
    var m_f: [N_FAMILIES]f64 = @splat(0.0);
    var v_f: [N_FAMILIES]f64 = @splat(0.0);

    const b_task = try arena.alloc(f64, tasks.len);
    const g_b_task = try arena.alloc(f64, tasks.len);
    const g_alpha = try arena.alloc(f64, arms.len);
    const g_scaf = try arena.alloc(f64, n_scaffolds);
    var g_fam: [N_FAMILIES]f64 = undefined;
    var g_b_struct: [N_STRUCT]f64 = undefined;
    var g_b_text: [N_BUCKETS]f64 = undefined;

    for (1..161) |ep| {
        const lr: f64 = 0.04 / (1.0 + 0.005 * @as(f64, @floatFromInt(ep)));
        var g_bias: f64 = 0.0;
        @memset(&g_b_struct, 0.0);
        @memset(&g_b_text, 0.0);
        @memset(g_alpha, 0.0);
        @memset(g_scaf, 0.0);
        @memset(&g_fam, 0.0);
        @memset(g_b_task, 0.0);

        for (tasks, 0..) |*t, ti| {
            var b = b_bias;
            for (4..17) |j| b += w_b_struct[j] * x_std[ti][j];
            for (t.sparse) |sp| b += w_b_text[sp.idx] * @as(f64, @floatCast(sp.val));
            b_task[ti] = b;
        }
        for (obs) |o| {
            const fi = tasks[o.task_idx].family_idx;
            const p = math.sigmoid(alphas[o.arm_idx] + scaf_off[o.scaffold_idx] + fam_off[fi] - b_task[o.task_idx]);
            const r_arm = o.inv_runs * (p - o.resolved);
            const r_task = (o.inv_runs / @max(1e-6, task_unique_w[o.task_idx])) * (p - o.resolved);
            g_alpha[o.arm_idx] += r_arm;
            g_scaf[o.scaffold_idx] += r_arm;
            g_fam[fi] += r_task;
            g_b_task[o.task_idx] -= r_task;
        }
        for (tasks, 0..) |*t, ti| {
            const gb = g_b_task[ti];
            if (gb == 0.0) continue;
            g_bias += gb;
            for (4..17) |j| g_b_struct[j] += gb * x_std[ti][j];
            for (t.sparse) |sp| g_b_text[sp.idx] += gb * @as(f64, @floatCast(sp.val));
        }

        const ef: f64 = @floatFromInt(ep);
        const c1 = 1.0 - std.math.pow(f64, 0.9, ef);
        const c2 = 1.0 - std.math.pow(f64, 0.999, ef);
        m_bias = 0.9 * m_bias + 0.1 * g_bias;
        v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias;
        b_bias -= lr * (m_bias / c1) / (@sqrt(v_bias / c2) + 1e-8);

        adamUpdateSlice(&w_b_struct, &g_b_struct, &m_bs, &v_bs, lr, 8.0, ep, 4, 17);
        adamUpdateSlice(&w_b_text, &g_b_text, &m_bt, &v_bt, lr, 2.5, ep, 0, N_BUCKETS);
        adamUpdateSlice(alphas, g_alpha, m_a, v_a, lr * 1.5, 0.5, ep, 0, arms.len);
        adamUpdateSlice(scaf_off, g_scaf, m_s, v_s, lr * 1.2, 1.0, ep, 0, n_scaffolds);
        adamUpdateSlice(&fam_off, &g_fam, &m_f, &v_f, lr * 1.2, 0.25, ep, 0, N_FAMILIES);

        var a_sum: f64 = 0.0;
        for (0..arms.len) |a| a_sum += alphas[a];
        const mean_a = a_sum / @max(1.0, @as(f64, @floatFromInt(arms.len)));
        for (0..arms.len) |a| alphas[a] -= mean_a;
        b_bias -= mean_a;

        if (n_scaffolds > 1) {
            var s_sum: f64 = 0.0;
            for (0..n_scaffolds) |s| s_sum += scaf_off[s];
            const mean_s = s_sum / @as(f64, @floatFromInt(n_scaffolds));
            for (0..n_scaffolds) |s| scaf_off[s] -= mean_s;
        }
        var f_sum: f64 = 0.0;
        for (0..N_FAMILIES) |fi| f_sum += fam_off[fi];
        const mean_f = f_sum / @as(f64, @floatFromInt(N_FAMILIES));
        for (0..N_FAMILIES) |fi| fam_off[fi] -= mean_f;
    }

    // Center benchmark baseline on modern 2026 coding splits
    // (SWE-bench Verified/Multilingual + SWE-rebench Py/Multi 2026 + Longtail-SWE Nov 2026)
    const modern_fam_mean = (fam_off[0] + fam_off[1] + fam_off[4] + fam_off[5] + fam_off[6]) / 5.0;
    for (0..N_FAMILIES) |fi| fam_off[fi] -= modern_fam_mean;
    b_bias -= modern_fam_mean;

    // 4. Interpretable 16-axis structured anchors + Adam-learned sparse text residuals on axes 0..7.
    // Only slots observed in public training data receive non-zero weights; runtime-only slots
    // (0, 2, 17..21, 29..31) stay 0.0 until trained on real local telemetry (no invented constants!).
    var w_phi_struct: [D * N_STRUCT]f64 = @splat(0.0);
    // Axis 0: reasoning_depth
    w_phi_struct[0 * N_STRUCT + 4] = 0.25;
    w_phi_struct[0 * N_STRUCT + 6] = 0.25;
    w_phi_struct[0 * N_STRUCT + 11] = 0.45;
    w_phi_struct[0 * N_STRUCT + 13] = 0.45;
    // Axis 1: systems_unsafe
    w_phi_struct[1 * N_STRUCT + 9] = 0.90;
    w_phi_struct[1 * N_STRUCT + 12] = 0.45;
    // Axis 2: concurrency_state
    w_phi_struct[2 * N_STRUCT + 10] = 0.95;
    // Axis 3: multi_file_coupling
    w_phi_struct[3 * N_STRUCT + 7] = 0.45;
    // Axis 4: repo_nav_scale
    w_phi_struct[4 * N_STRUCT + 7] = 0.35;
    w_phi_struct[4 * N_STRUCT + 15] = 0.55;
    // Axis 5: tool_discipline
    w_phi_struct[5 * N_STRUCT + 5] = 0.20;
    w_phi_struct[5 * N_STRUCT + 8] = 0.35;
    // Axis 6: spec_ambiguity
    w_phi_struct[6 * N_STRUCT + 16] = 0.95;
    // Axis 7: algo_math_gpu
    w_phi_struct[7 * N_STRUCT + 11] = 0.95;
    // Axes 8..13: full 6-cluster language specialization
    w_phi_struct[8 * N_STRUCT + 23] = 1.0; // lang_rust_zig
    w_phi_struct[9 * N_STRUCT + 24] = 1.0; // lang_c_cpp_asm
    w_phi_struct[10 * N_STRUCT + 25] = 1.0; // lang_ts_js
    w_phi_struct[11 * N_STRUCT + 26] = 1.0; // lang_python
    w_phi_struct[12 * N_STRUCT + 27] = 1.0; // lang_go_shell
    w_phi_struct[13 * N_STRUCT + 28] = 1.0; // lang_jvm (java/kotlin/scala/gpu_shader)
    // Axis 14: verifier_weakness (-verifierStrength, feeds silent-flaw monotonicity)
    w_phi_struct[14 * N_STRUCT + 3] = -1.0;
    // Axis 15: retry_hardness (all zero until trained on retry/session-trajectory data)

    var w_phi_text: [D * N_BUCKETS]f64 = @splat(0.0);
    var m_pt: [ACTIVE_TEXT_AXES * N_BUCKETS]f64 = @splat(0.0);
    var v_pt: [ACTIVE_TEXT_AXES * N_BUCKETS]f64 = @splat(0.0);

    const theta = try arena.alloc([ACTIVE_TEXT_AXES]f64, arms.len);
    const m_th = try arena.alloc([ACTIVE_TEXT_AXES]f64, arms.len);
    const v_th = try arena.alloc([ACTIVE_TEXT_AXES]f64, arms.len);
    for (0..arms.len) |a| {
        m_th[a] = @splat(0.0);
        v_th[a] = @splat(0.0);
        for (0..ACTIVE_TEXT_AXES) |k| {
            const h = hash.fnv1a32(&.{ @intCast((a + 7) & 0xFF), @intCast((k + 31) & 0xFF), 0x5C });
            theta[a][k] = ((@as(f64, @floatFromInt(h & 0xFFFF)) / 65535.0) - 0.5) * 0.25;
        }
    }

    const phi_cache = try arena.alloc([ACTIVE_TEXT_AXES]f64, tasks.len);
    const g_phi_task = try arena.alloc([ACTIVE_TEXT_AXES]f64, tasks.len);
    var g_phi_t: [ACTIVE_TEXT_AXES * N_BUCKETS]f64 = undefined;
    const g_theta = try arena.alloc([ACTIVE_TEXT_AXES]f64, arms.len);

    for (1..81) |ep| {
        const lr: f64 = 0.025 / (1.0 + 0.01 * @as(f64, @floatFromInt(ep)));
        @memset(&g_phi_t, 0.0);
        for (0..arms.len) |a| g_theta[a] = @splat(0.0);
        for (0..tasks.len) |ti| g_phi_task[ti] = @splat(0.0);

        for (tasks, 0..) |*t, ti| {
            for (0..ACTIVE_TEXT_AXES) |k| {
                var acc: f64 = 0.0;
                for (0..N_STRUCT) |j| acc += w_phi_struct[k * N_STRUCT + j] * x_std[ti][j];
                const t_off = k * N_BUCKETS;
                for (t.sparse) |sp| acc += w_phi_text[t_off + sp.idx] * @as(f64, @floatCast(sp.val));
                phi_cache[ti][k] = @min(4.0, @max(-4.0, acc));
            }
        }
        for (obs) |o| {
            var z = alphas[o.arm_idx] + scaf_off[o.scaffold_idx] + fam_off[tasks[o.task_idx].family_idx] - b_task[o.task_idx];
            for (0..ACTIVE_TEXT_AXES) |k| z += phi_cache[o.task_idx][k] * theta[o.arm_idx][k];
            const r_arm = o.inv_runs * (math.sigmoid(z) - o.resolved);
            for (0..ACTIVE_TEXT_AXES) |k| {
                g_theta[o.arm_idx][k] += r_arm * phi_cache[o.task_idx][k];
                g_phi_task[o.task_idx][k] += r_arm * theta[o.arm_idx][k];
            }
        }
        for (tasks, 0..) |*t, ti| {
            for (0..ACTIVE_TEXT_AXES) |k| {
                const gk = g_phi_task[ti][k];
                if (gk == 0.0) continue;
                const t_off = k * N_BUCKETS;
                for (t.sparse) |sp| g_phi_t[t_off + sp.idx] += gk * @as(f64, @floatCast(sp.val));
            }
        }
        adamUpdateSlice(w_phi_text[0 .. ACTIVE_TEXT_AXES * N_BUCKETS], &g_phi_t, &m_pt, &v_pt, lr, 30.0, ep, 0, ACTIVE_TEXT_AXES * N_BUCKETS);
        for (0..arms.len) |a| {
            adamUpdateSlice(&theta[a], &g_theta[a], &m_th[a], &v_th[a], lr * 1.5, 10.0, ep, 0, ACTIVE_TEXT_AXES);
        }
    }

    // Untrained runtime-only slots (0, 2, 17..21, 29..31) remain strictly 0.0 in w_b_struct
    // so shipped difficulty b(x) contains ZERO uncalibrated hand-set weights.

    // 5. Quantize text weights to int8 (exact parity with wasm router_project_phi)
    var w_b_text_i8: [N_BUCKETS]i8 = @splat(0);
    var b_text_scale: f64 = 0.0;
    {
        var max_b: f64 = 0.0;
        for (w_b_text) |v| max_b = @max(max_b, @abs(v));
        if (max_b > 1e-9) {
            b_text_scale = max_b / 127.0;
            for (0..N_BUCKETS) |bi| {
                const q = @round(w_b_text[bi] / b_text_scale);
                w_b_text_i8[bi] = @intFromFloat(@min(127.0, @max(-127.0, q)));
            }
        }
    }

    var w_phi_text_i8: [D * N_BUCKETS]i8 = @splat(0);
    var phi_text_scales: [D]f64 = @splat(0.0);
    for (0..D) |k| {
        const off = k * N_BUCKETS;
        var max_v: f64 = 0.0;
        for (0..N_BUCKETS) |bi| max_v = @max(max_v, @abs(w_phi_text[off + bi]));
        if (max_v > 1e-9) {
            phi_text_scales[k] = max_v / 127.0;
            for (0..N_BUCKETS) |bi| {
                const q = @round(w_phi_text[off + bi] / phi_text_scales[k]);
                w_phi_text_i8[off + bi] = @intFromFloat(@min(127.0, @max(-127.0, q)));
            }
        }
    }

    // 6. Compute quantized phi(x) and difficulty b(x) for every public task
    const task_phis = try arena.alloc([D]f64, tasks.len);
    const task_sf_phis = try arena.alloc([D_SILENT]f64, tasks.len);
    const task_diffs = try arena.alloc(f64, tasks.len);
    const task_sf_diffs = try arena.alloc(f64, tasks.len);

    for (tasks, 0..) |*t, ti| {
        var phi: [D]f64 = undefined;
        const ok = hash.projectPhi(&x_std[ti], &w_phi_struct, &t.buckets, &w_phi_text_i8, &phi_text_scales, &phi);
        std.debug.assert(ok);
        task_phis[ti] = phi;

        var b = b_bias;
        for (0..N_STRUCT) |j| b += w_b_struct[j] * x_std[ti][j];
        if (b_text_scale != 0.0) {
            var acc: f64 = 0.0;
            for (t.sparse) |sp| acc += @as(f64, @floatCast(sp.val)) * @as(f64, @floatFromInt(w_b_text_i8[sp.idx]));
            b += b_text_scale * acc;
        }
        task_diffs[ti] = math.clampFinite(b, -6.0, 6.0);
        for (0..D_SILENT) |k| task_sf_phis[ti][k] = phi[SILENT_AXIS_INDICES[k]];
    }

    // 6b. Fit real 3-class silent-flaw head (sf_bias, sf_w_axis, sf_fam_off, sf_scaf_off)
    //     on explicit honest_fail vs silent_flaw rows, stripping benchmark-harness & scaffold
    //     artifacts identically to the clean-pass head so hidden-test SWE-bench harnesses
    //     (87-93% silent|fail) do not poison per-arm silent-flaw posteriors!
    var sf_bias: f64 = 0.0;
    // Verifier strength is already carried monotonically via phi[14] (-verifier_strength)
    // and sf_w_axis[7] >= 0.35; keep kappaVerifier = 0.0 so shipped scores are never shifted
    // by an unfitted constant offset relative to training calibration.
    const sf_kappa_verifier: f64 = 0.0;
    var sf_w_axis: [D_SILENT]f64 = @splat(0.0);
    var sf_fam_off: [N_FAMILIES]f64 = @splat(0.0);
    const sf_scaf_off = try arena.alloc(f64, n_scaffolds);
    @memset(sf_scaf_off, 0.0);
    {
        const sf_arm_a = try arena.alloc(f64, arms.len);
        @memset(sf_arm_a, 0.0);
        const m_sfa = try arena.alloc(f64, arms.len);
        @memset(m_sfa, 0.0);
        const v_sfa = try arena.alloc(f64, arms.len);
        @memset(v_sfa, 0.0);
        const m_sfs = try arena.alloc(f64, n_scaffolds);
        @memset(m_sfs, 0.0);
        const v_sfs = try arena.alloc(f64, n_scaffolds);
        @memset(v_sfs, 0.0);
        var m_sff: [N_FAMILIES]f64 = @splat(0.0);
        var v_sff: [N_FAMILIES]f64 = @splat(0.0);
        var m_sfw: [D_SILENT]f64 = @splat(0.0);
        var v_sfw: [D_SILENT]f64 = @splat(0.0);
        var m_sfb: f64 = 0.0;
        var v_sfb: f64 = 0.0;

        const g_sfa = try arena.alloc(f64, arms.len);
        const g_sfs = try arena.alloc(f64, n_scaffolds);
        var g_sff: [N_FAMILIES]f64 = undefined;
        var g_sfw: [D_SILENT]f64 = undefined;

        for (1..141) |ep| {
            const lr: f64 = 0.04 / (1.0 + 0.008 * @as(f64, @floatFromInt(ep)));
            var g_sfb: f64 = 0.0;
            @memset(g_sfa, 0.0);
            @memset(g_sfs, 0.0);
            @memset(&g_sff, 0.0);
            @memset(&g_sfw, 0.0);

            for (obs) |o| {
                if (o.kind != .honest_fail and o.kind != .silent_flaw) continue;
                const fi = tasks[o.task_idx].family_idx;
                var z = sf_arm_a[o.arm_idx] + sf_scaf_off[o.scaffold_idx] + sf_fam_off[fi] + sf_bias;
                for (0..D_SILENT) |k| z += sf_w_axis[k] * task_sf_phis[o.task_idx][k];
                const y: f64 = if (o.kind == .silent_flaw) 1.0 else 0.0;
                const r = o.inv_runs * (math.sigmoid(z) - y);
                g_sfb += r;
                g_sfa[o.arm_idx] += r;
                g_sfs[o.scaffold_idx] += r;
                g_sff[fi] += r;
                for (0..D_SILENT) |k| g_sfw[k] += r * task_sf_phis[o.task_idx][k];
            }
            const ef: f64 = @floatFromInt(ep);
            const c1 = 1.0 - std.math.pow(f64, 0.9, ef);
            const c2 = 1.0 - std.math.pow(f64, 0.999, ef);
            m_sfb = 0.9 * m_sfb + 0.1 * g_sfb;
            v_sfb = 0.999 * v_sfb + 0.001 * g_sfb * g_sfb;
            sf_bias -= lr * (m_sfb / c1) / (@sqrt(v_sfb / c2) + 1e-8);
            adamUpdateSlice(&sf_w_axis, &g_sfw, &m_sfw, &v_sfw, lr, 6.0, ep, 0, D_SILENT);
            adamUpdateSlice(sf_arm_a, g_sfa, m_sfa, v_sfa, lr * 1.2, 1.0, ep, 0, arms.len);
            adamUpdateSlice(sf_scaf_off, g_sfs, m_sfs, v_sfs, lr * 1.2, 1.0, ep, 0, n_scaffolds);
            adamUpdateSlice(&sf_fam_off, &g_sff, &m_sff, &v_sff, lr * 1.2, 0.25, ep, 0, N_FAMILIES);

            var sa: f64 = 0.0;
            for (0..arms.len) |a| sa += sf_arm_a[a];
            const msa = sa / @max(1.0, @as(f64, @floatFromInt(arms.len)));
            for (0..arms.len) |a| sf_arm_a[a] -= msa;
            sf_bias += msa;

            if (n_scaffolds > 1) {
                var ss: f64 = 0.0;
                for (0..n_scaffolds) |s| ss += sf_scaf_off[s];
                const mss = ss / @as(f64, @floatFromInt(n_scaffolds));
                for (0..n_scaffolds) |s| sf_scaf_off[s] -= mss;
                sf_bias += mss;
            }
            var sf: f64 = 0.0;
            for (0..N_FAMILIES) |fi| sf += sf_fam_off[fi];
            const msf = sf / @as(f64, @floatFromInt(N_FAMILIES));
            for (0..N_FAMILIES) |fi| sf_fam_off[fi] -= msf;
            sf_bias += msf;
        }
        // Center silent-flaw baseline on real interactive terminal-agent benchmarks
        // (Terminal-Bench 2.0 [2] + LHTB 2.0 [7]) including their scaffold offsets,
        // instead of hidden-test single-patch SWE harnesses.
        var tb2_scaf_sum: f64 = 0.0;
        var tb2_scaf_w: f64 = 0.0;
        var lhtb_scaf_sum: f64 = 0.0;
        var lhtb_scaf_w: f64 = 0.0;
        for (obs) |o| {
            if (o.kind != .honest_fail and o.kind != .silent_flaw) continue;
            const fi = tasks[o.task_idx].family_idx;
            if (fi == 2) {
                tb2_scaf_sum += o.inv_runs * sf_scaf_off[o.scaffold_idx];
                tb2_scaf_w += o.inv_runs;
            } else if (fi == 7) {
                lhtb_scaf_sum += o.inv_runs * sf_scaf_off[o.scaffold_idx];
                lhtb_scaf_w += o.inv_runs;
            }
        }
        const tb2_eff = sf_fam_off[2] + (if (tb2_scaf_w > 0.0) tb2_scaf_sum / tb2_scaf_w else 0.0);
        const lhtb_eff = sf_fam_off[7] + (if (lhtb_scaf_w > 0.0) lhtb_scaf_sum / lhtb_scaf_w else 0.0);
        const interactive_sf_mean = 0.5 * (tb2_eff + lhtb_eff);
        for (0..N_FAMILIES) |fi| sf_fam_off[fi] -= interactive_sf_mean;
        sf_bias += interactive_sf_mean;

        // Keep runtime verifier_weakness axis (index 7 -> phi[14]) gently positive since benchmarks hide verifiers
        sf_w_axis[7] = @max(sf_w_axis[7], 0.35);
    }

    for (0..tasks.len) |ti| {
        var sf_d: f64 = -sf_bias;
        for (0..D_SILENT) |k| sf_d -= sf_w_axis[k] * task_sf_phis[ti][k];
        task_sf_diffs[ti] = sf_d;
    }

    try out.print("Learned encoder stats: b_bias={d:.4} max|w_b_text|={d:.4} phi_text_max0={d:.4} sf_bias={d:.4} sf_fam=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}]\n", .{
        b_bias, b_text_scale * 127.0, phi_text_scales[0] * 127.0, sf_bias,
        sf_fam_off[0], sf_fam_off[1], sf_fam_off[2], sf_fam_off[3], sf_fam_off[4], sf_fam_off[5], sf_fam_off[6], sf_fam_off[7],
    });

    // 7. Fit full 17-dim clean & 9-dim silent_flaw Laplace MAP posteriors for every public arm
    var prior_clean_mean: [D1]f64 = @splat(0.0);
    var prior_clean_cov: [ULEN]f64 = @splat(0.0);
    prior_clean_cov[math.upperIndex(D1, 0, 0)] = PRIOR_ALPHA_VAR;
    for (0..D) |k| prior_clean_cov[math.upperIndex(D1, k + 1, k + 1)] = PRIOR_AXIS_VARS[k];

    var prior_sf_mean: [DS1]f64 = @splat(0.0);
    var prior_sf_cov: [SULEN]f64 = @splat(0.0);
    prior_sf_cov[math.upperIndex(DS1, 0, 0)] = SILENT_ALPHA_VAR;
    for (1..DS1) |i| prior_sf_cov[math.upperIndex(DS1, i, i)] = SILENT_AXIS_VAR;

    // 8. Serialize `<out_dir>/router-encoder.json`
    const encoder_id = "coding-agent-v1-public-2026-r3.4";
    var enc_buf: std.ArrayList(u8) = .empty;
    try enc_buf.appendSlice(arena, "{\n");
    try enc_buf.appendSlice(arena, "  \"schemaVersion\": 1,\n");
    try enc_buf.appendSlice(arena, "  \"packId\": \"coding-agent-v1\",\n");
    try enc_buf.appendSlice(arena, try std.fmt.allocPrint(arena, "  \"encoderId\": \"{s}\",\n", .{encoder_id}));
    try enc_buf.appendSlice(arena, "  \"provenance\": \"100% public benchmarks (SWE-bench, Terminal-Bench 2.0, Multi-SWE-bench, SWE-rebench 2026, Longtail-SWE Nov 2026, LHTB 2.0 Dec 2026); zero private or personal data\",\n");
    try enc_buf.appendSlice(arena, "  \"axes\": [");
    for (AXIS_NAMES, 0..) |name, idx| {
        if (idx > 0) try enc_buf.appendSlice(arena, ", ");
        try enc_buf.appendSlice(arena, try std.fmt.allocPrint(arena, "\"{s}\"", .{name}));
    }
    try enc_buf.appendSlice(arena, "],\n");
    try enc_buf.appendSlice(arena, try std.fmt.allocPrint(
        arena,
        "  \"dimensions\": {{ \"d\": {d}, \"dSilent\": {d}, \"structuredCount\": {d}, \"hashBuckets\": {d} }},\n",
        .{ D, D_SILENT, N_STRUCT, N_BUCKETS },
    ));
    try enc_buf.appendSlice(arena, "  \"structuredNorm\": {\n    \"mean\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &struct_mean);
    try enc_buf.appendSlice(arena, ",\n    \"std\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &struct_std);
    try enc_buf.appendSlice(arena, "\n  },\n");
    try enc_buf.appendSlice(arena, "  \"phiStructured\": {\n    \"values\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &w_phi_struct);
    try enc_buf.appendSlice(arena, "\n  },\n");
    try enc_buf.appendSlice(arena, "  \"phiTextInt8\": {\n    \"scales\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &phi_text_scales);
    const phi_b64 = try encodeBase64(arena, &w_phi_text_i8);
    try enc_buf.appendSlice(arena, try std.fmt.allocPrint(arena, ",\n    \"dataBase64\": \"{s}\"\n  }},\n", .{phi_b64}));

    const zero_w_phi = [D]f64{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const b_b64 = try encodeBase64(arena, &w_b_text_i8);
    try enc_buf.appendSlice(arena, try std.fmt.allocPrint(arena, "  \"difficulty\": {{\n    \"bias\": {d},\n    \"wPhi\": ", .{@round(b_bias * 100000.0) / 100000.0}));
    try writeJsonFloatSlice(&enc_buf, arena, &zero_w_phi);
    try enc_buf.appendSlice(arena, ",\n    \"wStruct\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &w_b_struct);
    try enc_buf.appendSlice(arena, try std.fmt.allocPrint(arena, ",\n    \"textInt8\": {{ \"scale\": {d}, \"dataBase64\": \"{s}\" }}\n  }},\n", .{
        @round(b_text_scale * 1000000.0) / 1000000.0, b_b64,
    }));

    try enc_buf.appendSlice(arena, "  \"silentFlaw\": {\n    \"axisIndices\": [0, 1, 2, 3, 5, 6, 7, 14],\n");
    try enc_buf.appendSlice(arena, try std.fmt.allocPrint(arena, "    \"bias\": {d},\n    \"kappaVerifier\": {d},\n    \"wAxis\": ", .{
        @round((-sf_bias) * 100000.0) / 100000.0, sf_kappa_verifier,
    }));
    try writeJsonFloatSlice(&enc_buf, arena, &sf_w_axis);
    try enc_buf.appendSlice(arena, "\n  },\n");

    try enc_buf.appendSlice(arena, "  \"resourceBase\": {\n");
    try enc_buf.appendSlice(arena, "    \"baseLogInTokens\": 11.48232,\n");
    try enc_buf.appendSlice(arena, "    \"baseLogOutTokens\": 9.55443,\n");
    try enc_buf.appendSlice(arena, "    \"baseLogCacheTokens\": 14.01066,\n");
    try enc_buf.appendSlice(arena, "    \"baseLogWallMs\": 10.71442\n");
    try enc_buf.appendSlice(arena, "  },\n");

    try enc_buf.appendSlice(arena, "  \"neutralPrior\": {\n    \"cleanMean\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &prior_clean_mean);
    try enc_buf.appendSlice(arena, ",\n    \"cleanCovUpper\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &prior_clean_cov);
    try enc_buf.appendSlice(arena, ",\n    \"silentMean\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &prior_sf_mean);
    try enc_buf.appendSlice(arena, ",\n    \"silentCovUpper\": ");
    try writeJsonFloatSlice(&enc_buf, arena, &prior_sf_cov);
    try enc_buf.appendSlice(arena, ",\n    \"effortShifts\": {\n");
    try enc_buf.appendSlice(arena, "      \"off\": { \"delta\": -0.35, \"varAdd\": 0.35 },\n");
    try enc_buf.appendSlice(arena, "      \"minimal\": { \"delta\": -0.25, \"varAdd\": 0.30 },\n");
    try enc_buf.appendSlice(arena, "      \"low\": { \"delta\": -0.18, \"varAdd\": 0.22 },\n");
    try enc_buf.appendSlice(arena, "      \"medium\": { \"delta\": 0.0, \"varAdd\": 0.18 },\n");
    try enc_buf.appendSlice(arena, "      \"high\": { \"delta\": 0.22, \"varAdd\": 0.22 },\n");
    try enc_buf.appendSlice(arena, "      \"xhigh\": { \"delta\": 0.32, \"varAdd\": 0.30 },\n");
    try enc_buf.appendSlice(arena, "      \"max\": { \"delta\": 0.35, \"varAdd\": 0.35 }\n");
    try enc_buf.appendSlice(arena, "    },\n");
    try enc_buf.appendSlice(arena, "    \"resourceOffsets\": { \"in\": 0, \"out\": 0, \"cache\": 0, \"wall\": 0 }\n");
    try enc_buf.appendSlice(arena, "  },\n");

    try enc_buf.appendSlice(arena, "  \"policyDefaults\": {\n");
    try enc_buf.appendSlice(arena, "    \"lambdaCost\": 0.10,\n");
    try enc_buf.appendSlice(arena, "    \"lambdaTimePerMin\": 0.0,\n");
    try enc_buf.appendSlice(arena, "    \"verifierEscapeRate\": 0.03,\n");
    try enc_buf.appendSlice(arena, "    \"cascadeLatentCorrSameLab\": 0.72,\n");
    try enc_buf.appendSlice(arena, "    \"cascadeLatentCorrCrossLab\": 0.66,\n");
    try enc_buf.appendSlice(arena, "    \"cascadeFailCostMult\": 1.20,\n");
    try enc_buf.appendSlice(arena, "    \"driftStaleDays\": 30,\n");
    try enc_buf.appendSlice(arena, "    \"driftVarPer30d\": 0.15\n");
    try enc_buf.appendSlice(arena, "  }\n}\n");

    // 9. Serialize `<out_dir>/router-arms.json`
    var arms_buf: std.ArrayList(u8) = .empty;
    try arms_buf.appendSlice(arena, "{\n");
    try arms_buf.appendSlice(arena, "  \"schemaVersion\": 1,\n");
    try arms_buf.appendSlice(arena, try std.fmt.allocPrint(arena, "  \"encoderId\": \"{s}\",\n", .{encoder_id}));
    try arms_buf.appendSlice(arena, "  \"provenance\": \"100% public benchmarks across 15 providers (through Dec 2026); zero private or personal data\",\n");
    try arms_buf.appendSlice(arena, "  \"arms\": {\n");

    var exported_count: usize = 0;
    for (arms, 0..) |arm, a| {
        var c_mean: [D1]f64 = undefined;
        var c_cov: [ULEN]f64 = undefined;
        const n_clean = try fitArmMapDim(
            D1,
            obs,
            a,
            task_phis,
            task_diffs,
            &fam_off,
            scaf_off,
            tasks,
            &prior_clean_mean,
            &prior_clean_cov,
            false,
            &c_mean,
            &c_cov,
        );
        if (n_clean < 20) continue;

        var s_mean: [DS1]f64 = undefined;
        var s_cov: [SULEN]f64 = undefined;
        _ = try fitArmMapDim(
            DS1,
            obs,
            a,
            task_sf_phis,
            task_sf_diffs,
            &sf_fam_off,
            sf_scaf_off,
            tasks,
            &prior_sf_mean,
            &prior_sf_cov,
            true,
            &s_mean,
            &s_cov,
        );

        if (exported_count > 0) try arms_buf.appendSlice(arena, ",\n");
        try arms_buf.appendSlice(arena, try std.fmt.allocPrint(arena, "    \"{s}\": {{\n", .{arm.key}));
        try arms_buf.appendSlice(arena, try std.fmt.allocPrint(
            arena,
            "      \"provider\": \"{s}\",\n      \"model\": \"{s}\",\n      \"thinking\": \"{s}\",\n      \"source\": \"public_benchmark\",\n      \"verifiedCount\": {d},\n      \"cleanMean\": ",
            .{ arm.provider, arm.model, arm.thinking, n_clean },
        ));
        try writeJsonFloatSlice(&arms_buf, arena, &c_mean);
        try arms_buf.appendSlice(arena, ",\n      \"cleanCovUpper\": ");
        try writeJsonFloatSlice(&arms_buf, arena, &c_cov);
        try arms_buf.appendSlice(arena, ",\n      \"silentMean\": ");
        try writeJsonFloatSlice(&arms_buf, arena, &s_mean);
        try arms_buf.appendSlice(arena, ",\n      \"silentCovUpper\": ");
        try writeJsonFloatSlice(&arms_buf, arena, &s_cov);
        try arms_buf.appendSlice(arena, "\n    }");
        exported_count += 1;

        try out.print("  arm {s:<42} n={d:<4} alpha={d:6.3} sf0={d:6.3}\n", .{
            arm.key, n_clean, c_mean[0], s_mean[0],
        });
    }
    try arms_buf.appendSlice(arena, "\n  }\n}\n");

    const enc_path = try std.fmt.allocPrint(arena, "{s}/router-encoder.json", .{out_dir});
    const arms_path = try std.fmt.allocPrint(arena, "{s}/router-arms.json", .{out_dir});
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = enc_path, .data = enc_buf.items });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = arms_path, .data = arms_buf.items });

    try out.print("\nExported:\n  {s} ({d} bytes)\n  {s} ({d} bytes, {d} public arms across {d} labs)\n", .{
        enc_path, enc_buf.items.len, arms_path, arms_buf.items.len, exported_count, lab_set.count(),
    });
    try out.flush();
}
