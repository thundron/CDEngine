//! Native Zig 0.17.1 zero-leakage evaluator for the exact production `r3.5`
//! 16-axis Bayesian MIRT router across ALL 6 public multi-lab coding benchmarks
//! (2,130 tasks, 58,040 outcomes across 15 providers through Dec 2026):
//!   1. SWE-bench (Verified + Multilingual, mini-SWE-agent v2)
//!   2. Terminal-Bench 2.0 (Terminus2/Mux/Forge, 3-class outcomes)
//!   3. Multi-SWE-bench (Rust/C/C++/TS/JS/Go/Java, MopenHands, 3-class outcomes)
//!   4. SWE-rebench 2026 (Python Spring 2026 + Multilingual July 2026, 5 runs/task)
//!   5. Longtail-SWE Nov 2026 (13 hard languages, 3 runs/task, Opus 5.5 / GPT-6.1 Sol)
//!   6. LHTB 2.0 Dec 2026 (long-horizon terminal tasks, GPT-6-astra / Gemini 3.8 / Grok 4.6)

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
const N_FOLDS: usize = 5;

const PRIOR_ALPHA_VAR: f64 = 1.50;
const PRIOR_AXIS_VARS = [D]f64{
    0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004,
    0.03,  0.03,  0.03,  0.03,  0.03,  0.03,  0.004, 0.004,
};
const SILENT_ALPHA_VAR: f64 = 0.85;
const SILENT_AXIS_VAR: f64 = 0.03;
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
    cost_usd: f64 = 0,
};

const SparseEntry = struct {
    idx: u16,
    val: f32,
};

const Task = struct {
    id: []const u8,
    family: []const u8,
    family_idx: usize,
    repo: []const u8,
    fold: usize,
    raw_struct: [N_STRUCT]f64,
    buckets: [N_BUCKETS]f32,
    sparse: []const SparseEntry,
};

const ArmMeta = struct {
    key: []const u8,
    lab: []const u8,
    model_id: []const u8,
    scaffold: []const u8,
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

fn splitToFamilyIdx(split: []const u8) usize {
    if (std.mem.eql(u8, split, "verified")) return 0;
    if (std.mem.eql(u8, split, "multilingual")) return 1;
    if (std.mem.eql(u8, split, "terminal_bench_2")) return 2;
    if (std.mem.eql(u8, split, "multi_swebench")) return 3;
    if (std.mem.eql(u8, split, "rebench_py_2026_spring")) return 4;
    if (std.mem.eql(u8, split, "rebench_multi_2026_07")) return 5;
    if (std.mem.eql(u8, split, "longtail_swe_2026")) return 6;
    return 7;
}

/// Exact production `r3.5` 32-feature schema (bit-identical to src/export.zig).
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

    f[1] = 1.0;
    f[3] = 0.65;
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
    f[22] = 1.0;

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
    return f;
}

fn buildWPhiStruct() [D * N_STRUCT]f64 {
    var w: [D * N_STRUCT]f64 = @splat(0.0);
    w[0 * N_STRUCT + 4] = 0.25;
    w[0 * N_STRUCT + 6] = 0.25;
    w[0 * N_STRUCT + 11] = 0.45;
    w[0 * N_STRUCT + 13] = 0.45;
    w[1 * N_STRUCT + 9] = 0.90;
    w[1 * N_STRUCT + 12] = 0.45;
    w[2 * N_STRUCT + 10] = 0.95;
    w[3 * N_STRUCT + 7] = 0.45;
    w[4 * N_STRUCT + 7] = 0.35;
    w[4 * N_STRUCT + 15] = 0.55;
    w[5 * N_STRUCT + 5] = 0.20;
    w[5 * N_STRUCT + 8] = 0.35;
    w[6 * N_STRUCT + 16] = 0.95;
    w[7 * N_STRUCT + 11] = 0.95;
    w[8 * N_STRUCT + 23] = 1.0;
    w[9 * N_STRUCT + 24] = 1.0;
    w[10 * N_STRUCT + 25] = 1.0;
    w[11 * N_STRUCT + 26] = 1.0;
    w[12 * N_STRUCT + 27] = 1.0;
    w[13 * N_STRUCT + 28] = 1.0;
    w[14 * N_STRUCT + 3] = -1.0;
    return w;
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

const Encoder = struct {
    struct_mean: [N_STRUCT]f64,
    struct_std: [N_STRUCT]f64,
    b_bias: f64,
    w_b_struct: [N_STRUCT]f64,
    w_b_text_i8: [N_BUCKETS]i8,
    b_text_scale: f64,
    w_phi_struct: [D * N_STRUCT]f64,
    w_phi_text_i8: [D * N_BUCKETS]i8,
    phi_text_scales: [D]f64,
    sf_bias: f64,
    sf_w_axis: [D_SILENT]f64,
    sf_fam_off: [N_FAMILIES]f64,

    fn standardize(self: *const Encoder, raw: *const [N_STRUCT]f64) [N_STRUCT]f64 {
        var out: [N_STRUCT]f64 = undefined;
        for (0..N_STRUCT) |j| {
            out[j] = math.clampFinite((raw[j] - self.struct_mean[j]) / self.struct_std[j], -5.0, 5.0);
        }
        return out;
    }

    fn difficultyInt8(self: *const Encoder, task: *const Task) f64 {
        const xs = self.standardize(&task.raw_struct);
        var b = self.b_bias;
        for (0..N_STRUCT) |j| b += self.w_b_struct[j] * xs[j];
        if (self.b_text_scale != 0.0) {
            var acc: f64 = 0.0;
            for (task.sparse) |sp| acc += @as(f64, @floatCast(sp.val)) * @as(f64, @floatFromInt(self.w_b_text_i8[sp.idx]));
            b += self.b_text_scale * acc;
        }
        return math.clampFinite(b, -6.0, 6.0);
    }

    fn phiInt8(self: *const Encoder, task: *const Task) [D]f64 {
        const xs = self.standardize(&task.raw_struct);
        var phi: [D]f64 = undefined;
        const ok = hash.projectPhi(&xs, &self.w_phi_struct, &task.buckets, &self.w_phi_text_i8, &self.phi_text_scales, &phi);
        std.debug.assert(ok);
        return phi;
    }
};

fn makeCleanPriorCov() [ULEN]f64 {
    var cov: [ULEN]f64 = @splat(0.0);
    cov[math.upperIndex(D1, 0, 0)] = PRIOR_ALPHA_VAR;
    for (0..D) |k| cov[math.upperIndex(D1, k + 1, k + 1)] = PRIOR_AXIS_VARS[k];
    return cov;
}

fn makeSilentPriorCov() [SULEN]f64 {
    var cov: [SULEN]f64 = @splat(0.0);
    cov[math.upperIndex(DS1, 0, 0)] = SILENT_ALPHA_VAR;
    for (1..DS1) |i| cov[math.upperIndex(DS1, i, i)] = SILENT_AXIS_VAR;
    return cov;
}

fn fitArmMapDim(
    comptime dim1: usize,
    obs: []const Obs,
    arm_idx: usize,
    phis: []const [dim1 - 1]f64,
    diffs: []const f64,
    prior_mean: *const [dim1]f64,
    prior_cov: *const [math.upperLen(dim1)]f64,
    use_silent_label: bool,
    mean_out: *[dim1]f64,
    cov_out: *[math.upperLen(dim1)]f64,
) !void {
    const ulen = math.upperLen(dim1);
    var p0: [ulen]f64 = undefined;
    try math.choleskyInvert(dim1, prior_cov, &p0);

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
            const y: f64 = if (use_silent_label)
                (if (o.kind == .silent_flaw) 1.0 else 0.0)
            else
                o.resolved;
            const p = math.sigmoid(math.dot(&phi1, &theta) - diffs[o.task_idx]);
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
        const p = math.sigmoid(math.dot(&phi1, &theta) - diffs[o.task_idx]);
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
}

fn trainR3Encoder(
    allocator: std.mem.Allocator,
    tasks: []const Task,
    train_mask: []const bool,
    train_obs: []const Obs,
    n_arms: usize,
    n_scaffolds: usize,
    arm_only: bool,
) !Encoder {
    var enc = Encoder{
        .struct_mean = @splat(0.0),
        .struct_std = @splat(1.0),
        .b_bias = 0.0,
        .w_b_struct = @splat(0.0),
        .w_b_text_i8 = @splat(0),
        .b_text_scale = 0.0,
        .w_phi_struct = if (arm_only) @splat(0.0) else buildWPhiStruct(),
        .w_phi_text_i8 = @splat(0),
        .phi_text_scales = @splat(0.0),
        .sf_bias = 0.0,
        .sf_w_axis = @splat(0.0),
        .sf_fam_off = @splat(0.0),
    };
    if (arm_only) return enc;

    var nt: f64 = 0.0;
    for (tasks, 0..) |*t, ti| {
        if (!train_mask[ti]) continue;
        nt += 1.0;
        for (4..9) |j| enc.struct_mean[j] += t.raw_struct[j];
    }
    for (4..9) |j| {
        enc.struct_mean[j] /= @max(1.0, nt);
        var v: f64 = 0.0;
        for (tasks, 0..) |*t, ti| {
            if (!train_mask[ti]) continue;
            const d = t.raw_struct[j] - enc.struct_mean[j];
            v += d * d;
        }
        enc.struct_std[j] = @max(1.5, @sqrt(v / @max(1.0, nt)));
    }

    const x_std = try allocator.alloc([N_STRUCT]f64, tasks.len);
    defer allocator.free(x_std);
    for (tasks, 0..) |*t, ti| x_std[ti] = enc.standardize(&t.raw_struct);

    const tr_task_w = try allocator.alloc(f64, tasks.len);
    defer allocator.free(tr_task_w);
    @memset(tr_task_w, 0.0);
    for (train_obs) |o| tr_task_w[o.task_idx] += o.inv_runs;

    var w_b_text: [N_BUCKETS]f64 = @splat(0.0);
    var m_bs: [N_STRUCT]f64 = @splat(0.0);
    var v_bs: [N_STRUCT]f64 = @splat(0.0);
    var m_bt: [N_BUCKETS]f64 = @splat(0.0);
    var v_bt: [N_BUCKETS]f64 = @splat(0.0);
    var m_bias: f64 = 0.0;
    var v_bias: f64 = 0.0;

    const alphas = try allocator.alloc(f64, n_arms);
    defer allocator.free(alphas);
    @memset(alphas, 0.0);
    const m_a = try allocator.alloc(f64, n_arms);
    defer allocator.free(m_a);
    @memset(m_a, 0.0);
    const v_a = try allocator.alloc(f64, n_arms);
    defer allocator.free(v_a);
    @memset(v_a, 0.0);

    const scaf_off = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(scaf_off);
    @memset(scaf_off, 0.0);
    const m_s = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(m_s);
    @memset(m_s, 0.0);
    const v_s = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(v_s);
    @memset(v_s, 0.0);

    var fam_off: [N_FAMILIES]f64 = @splat(0.0);
    var m_f: [N_FAMILIES]f64 = @splat(0.0);
    var v_f: [N_FAMILIES]f64 = @splat(0.0);

    const b_task = try allocator.alloc(f64, tasks.len);
    defer allocator.free(b_task);
    const g_b_task = try allocator.alloc(f64, tasks.len);
    defer allocator.free(g_b_task);
    const g_a = try allocator.alloc(f64, n_arms);
    defer allocator.free(g_a);
    const g_s = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(g_s);
    var g_f: [N_FAMILIES]f64 = undefined;
    var g_bs: [N_STRUCT]f64 = undefined;
    var g_bt: [N_BUCKETS]f64 = undefined;

    for (1..161) |ep| {
        const lr: f64 = 0.04 / (1.0 + 0.005 * @as(f64, @floatFromInt(ep)));
        var g_bias: f64 = 0.0;
        @memset(&g_bs, 0.0);
        @memset(&g_bt, 0.0);
        @memset(g_a, 0.0);
        @memset(g_s, 0.0);
        @memset(&g_f, 0.0);
        @memset(g_b_task, 0.0);

        for (tasks, 0..) |*t, ti| {
            if (!train_mask[ti]) continue;
            var b = enc.b_bias;
            for (4..17) |j| b += enc.w_b_struct[j] * x_std[ti][j];
            for (t.sparse) |sp| b += w_b_text[sp.idx] * @as(f64, @floatCast(sp.val));
            b_task[ti] = b;
        }
        for (train_obs) |o| {
            const fi = tasks[o.task_idx].family_idx;
            const p = math.sigmoid(alphas[o.arm_idx] + scaf_off[o.scaffold_idx] + fam_off[fi] - b_task[o.task_idx]);
            const r_arm = o.inv_runs * (p - o.resolved);
            const r_task = (o.inv_runs / @max(1e-6, tr_task_w[o.task_idx])) * (p - o.resolved);
            g_a[o.arm_idx] += r_arm;
            g_s[o.scaffold_idx] += r_arm;
            g_f[fi] += r_task;
            g_b_task[o.task_idx] -= r_task;
        }
        for (tasks, 0..) |*t, ti| {
            const gb = g_b_task[ti];
            if (gb == 0.0) continue;
            g_bias += gb;
            for (4..17) |j| g_bs[j] += gb * x_std[ti][j];
            for (t.sparse) |sp| g_bt[sp.idx] += gb * @as(f64, @floatCast(sp.val));
        }

        const ef: f64 = @floatFromInt(ep);
        const c1 = 1.0 - std.math.pow(f64, 0.9, ef);
        const c2 = 1.0 - std.math.pow(f64, 0.999, ef);
        m_bias = 0.9 * m_bias + 0.1 * g_bias;
        v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias;
        enc.b_bias -= lr * (m_bias / c1) / (@sqrt(v_bias / c2) + 1e-8);

        adamUpdateSlice(&enc.w_b_struct, &g_bs, &m_bs, &v_bs, lr, 8.0, ep, 4, 17);
        adamUpdateSlice(&w_b_text, &g_bt, &m_bt, &v_bt, lr, 2.5, ep, 0, N_BUCKETS);
        adamUpdateSlice(alphas, g_a, m_a, v_a, lr * 1.5, 0.5, ep, 0, n_arms);
        adamUpdateSlice(scaf_off, g_s, m_s, v_s, lr * 1.2, 1.0, ep, 0, n_scaffolds);
        adamUpdateSlice(&fam_off, &g_f, &m_f, &v_f, lr * 1.2, 0.25, ep, 0, N_FAMILIES);

        var as: f64 = 0.0;
        for (0..n_arms) |a| as += alphas[a];
        const ma = as / @max(1.0, @as(f64, @floatFromInt(n_arms)));
        for (0..n_arms) |a| alphas[a] -= ma;
        enc.b_bias -= ma;
        if (n_scaffolds > 1) {
            var ss: f64 = 0.0;
            for (0..n_scaffolds) |s| ss += scaf_off[s];
            const ms = ss / @as(f64, @floatFromInt(n_scaffolds));
            for (0..n_scaffolds) |s| scaf_off[s] -= ms;
        }
        var fs: f64 = 0.0;
        for (0..N_FAMILIES) |fi| fs += fam_off[fi];
        const mf = fs / @as(f64, @floatFromInt(N_FAMILIES));
        for (0..N_FAMILIES) |fi| fam_off[fi] -= mf;
    }

    var w_phi_text: [D * N_BUCKETS]f64 = @splat(0.0);
    var m_pt: [ACTIVE_TEXT_AXES * N_BUCKETS]f64 = @splat(0.0);
    var v_pt: [ACTIVE_TEXT_AXES * N_BUCKETS]f64 = @splat(0.0);
    const theta = try allocator.alloc([ACTIVE_TEXT_AXES]f64, n_arms);
    defer allocator.free(theta);
    const m_th = try allocator.alloc([ACTIVE_TEXT_AXES]f64, n_arms);
    defer allocator.free(m_th);
    const v_th = try allocator.alloc([ACTIVE_TEXT_AXES]f64, n_arms);
    defer allocator.free(v_th);
    for (0..n_arms) |a| {
        m_th[a] = @splat(0.0);
        v_th[a] = @splat(0.0);
        for (0..ACTIVE_TEXT_AXES) |k| {
            const h = hash.fnv1a32(&.{ @intCast((a + 7) & 0xFF), @intCast((k + 31) & 0xFF), 0x5C });
            theta[a][k] = ((@as(f64, @floatFromInt(h & 0xFFFF)) / 65535.0) - 0.5) * 0.25;
        }
    }
    const phi_c = try allocator.alloc([ACTIVE_TEXT_AXES]f64, tasks.len);
    defer allocator.free(phi_c);
    const g_phi_task = try allocator.alloc([ACTIVE_TEXT_AXES]f64, tasks.len);
    defer allocator.free(g_phi_task);
    const g_th = try allocator.alloc([ACTIVE_TEXT_AXES]f64, n_arms);
    defer allocator.free(g_th);
    var g_pt: [ACTIVE_TEXT_AXES * N_BUCKETS]f64 = undefined;

    for (1..81) |ep| {
        const lr: f64 = 0.025 / (1.0 + 0.01 * @as(f64, @floatFromInt(ep)));
        @memset(&g_pt, 0.0);
        for (0..n_arms) |a| g_th[a] = @splat(0.0);
        for (0..tasks.len) |ti| g_phi_task[ti] = @splat(0.0);

        for (tasks, 0..) |*t, ti| {
            if (!train_mask[ti]) continue;
            for (0..ACTIVE_TEXT_AXES) |k| {
                var acc: f64 = 0.0;
                for (0..N_STRUCT) |j| acc += enc.w_phi_struct[k * N_STRUCT + j] * x_std[ti][j];
                const to = k * N_BUCKETS;
                for (t.sparse) |sp| acc += w_phi_text[to + sp.idx] * @as(f64, @floatCast(sp.val));
                phi_c[ti][k] = @min(4.0, @max(-4.0, acc));
            }
        }
        for (train_obs) |o| {
            var z = alphas[o.arm_idx] + scaf_off[o.scaffold_idx] + fam_off[tasks[o.task_idx].family_idx] - b_task[o.task_idx];
            for (0..ACTIVE_TEXT_AXES) |k| z += phi_c[o.task_idx][k] * theta[o.arm_idx][k];
            const r_arm = o.inv_runs * (math.sigmoid(z) - o.resolved);
            for (0..ACTIVE_TEXT_AXES) |k| {
                g_th[o.arm_idx][k] += r_arm * phi_c[o.task_idx][k];
                g_phi_task[o.task_idx][k] += r_arm * theta[o.arm_idx][k];
            }
        }
        for (tasks, 0..) |*t, ti| {
            if (!train_mask[ti]) continue;
            for (0..ACTIVE_TEXT_AXES) |k| {
                const gk = g_phi_task[ti][k];
                if (gk == 0.0) continue;
                const to = k * N_BUCKETS;
                for (t.sparse) |sp| g_pt[to + sp.idx] += gk * @as(f64, @floatCast(sp.val));
            }
        }
        adamUpdateSlice(w_phi_text[0 .. ACTIVE_TEXT_AXES * N_BUCKETS], &g_pt, &m_pt, &v_pt, lr, 30.0, ep, 0, ACTIVE_TEXT_AXES * N_BUCKETS);
        for (0..n_arms) |a| adamUpdateSlice(&theta[a], &g_th[a], &m_th[a], &v_th[a], lr * 1.5, 10.0, ep, 0, ACTIVE_TEXT_AXES);
    }

    // Quantize int8
    var max_b: f64 = 0.0;
    for (w_b_text) |v| max_b = @max(max_b, @abs(v));
    if (max_b > 1e-9) {
        enc.b_text_scale = max_b / 127.0;
        for (0..N_BUCKETS) |bi| enc.w_b_text_i8[bi] = @intFromFloat(@min(127.0, @max(-127.0, @round(w_b_text[bi] / enc.b_text_scale))));
    }
    for (0..D) |k| {
        const off = k * N_BUCKETS;
        var mv: f64 = 0.0;
        for (0..N_BUCKETS) |bi| mv = @max(mv, @abs(w_phi_text[off + bi]));
        if (mv > 1e-9) {
            enc.phi_text_scales[k] = mv / 127.0;
            for (0..N_BUCKETS) |bi| enc.w_phi_text_i8[off + bi] = @intFromFloat(@min(127.0, @max(-127.0, @round(w_phi_text[off + bi] / enc.phi_text_scales[k]))));
        }
    }

    // Fit 3-class silent-flaw axis weights on training fold explicit failure rows
    // with benchmark-family & scaffold fixed effects (matching export.zig).
    const sf_phis = try allocator.alloc([D_SILENT]f64, tasks.len);
    defer allocator.free(sf_phis);
    for (tasks, 0..) |*t, ti| {
        const p = enc.phiInt8(t);
        for (0..D_SILENT) |k| sf_phis[ti][k] = p[SILENT_AXIS_INDICES[k]];
    }
    const sf_arm = try allocator.alloc(f64, n_arms);
    defer allocator.free(sf_arm);
    @memset(sf_arm, 0.0);
    const m_sfa = try allocator.alloc(f64, n_arms);
    defer allocator.free(m_sfa);
    @memset(m_sfa, 0.0);
    const v_sfa = try allocator.alloc(f64, n_arms);
    defer allocator.free(v_sfa);
    @memset(v_sfa, 0.0);
    const g_sfa = try allocator.alloc(f64, n_arms);
    defer allocator.free(g_sfa);
    const sf_scaf = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(sf_scaf);
    @memset(sf_scaf, 0.0);
    const m_sfs = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(m_sfs);
    @memset(m_sfs, 0.0);
    const v_sfs = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(v_sfs);
    @memset(v_sfs, 0.0);
    const g_sfs = try allocator.alloc(f64, n_scaffolds);
    defer allocator.free(g_sfs);
    var m_sff: [N_FAMILIES]f64 = @splat(0.0);
    var v_sff: [N_FAMILIES]f64 = @splat(0.0);
    var g_sff: [N_FAMILIES]f64 = undefined;
    var m_sfw: [D_SILENT]f64 = @splat(0.0);
    var v_sfw: [D_SILENT]f64 = @splat(0.0);
    var g_sfw: [D_SILENT]f64 = undefined;
    var m_sfb: f64 = 0.0;
    var v_sfb: f64 = 0.0;

    for (1..101) |ep| {
        const lr: f64 = 0.04 / (1.0 + 0.008 * @as(f64, @floatFromInt(ep)));
        var g_sfb: f64 = 0.0;
        @memset(g_sfa, 0.0);
        @memset(g_sfs, 0.0);
        @memset(&g_sff, 0.0);
        @memset(&g_sfw, 0.0);
        for (train_obs) |o| {
            if (o.kind != .honest_fail and o.kind != .silent_flaw) continue;
            const fi = tasks[o.task_idx].family_idx;
            var z = sf_arm[o.arm_idx] + sf_scaf[o.scaffold_idx] + enc.sf_fam_off[fi] + enc.sf_bias;
            for (0..D_SILENT) |k| z += enc.sf_w_axis[k] * sf_phis[o.task_idx][k];
            const y: f64 = if (o.kind == .silent_flaw) 1.0 else 0.0;
            const r = o.inv_runs * (math.sigmoid(z) - y);
            g_sfb += r;
            g_sfa[o.arm_idx] += r;
            g_sfs[o.scaffold_idx] += r;
            g_sff[fi] += r;
            for (0..D_SILENT) |k| g_sfw[k] += r * sf_phis[o.task_idx][k];
        }
        const ef: f64 = @floatFromInt(ep);
        const c1 = 1.0 - std.math.pow(f64, 0.9, ef);
        const c2 = 1.0 - std.math.pow(f64, 0.999, ef);
        m_sfb = 0.9 * m_sfb + 0.1 * g_sfb;
        v_sfb = 0.999 * v_sfb + 0.001 * g_sfb * g_sfb;
        enc.sf_bias -= lr * (m_sfb / c1) / (@sqrt(v_sfb / c2) + 1e-8);
        adamUpdateSlice(&enc.sf_w_axis, &g_sfw, &m_sfw, &v_sfw, lr, 6.0, ep, 0, D_SILENT);
        adamUpdateSlice(sf_arm, g_sfa, m_sfa, v_sfa, lr * 1.2, 1.0, ep, 0, n_arms);
        adamUpdateSlice(sf_scaf, g_sfs, m_sfs, v_sfs, lr * 1.2, 1.0, ep, 0, n_scaffolds);
        adamUpdateSlice(&enc.sf_fam_off, &g_sff, &m_sff, &v_sff, lr * 1.2, 0.25, ep, 0, N_FAMILIES);
        var sa: f64 = 0.0;
        for (0..n_arms) |a| sa += sf_arm[a];
        const msa = sa / @max(1.0, @as(f64, @floatFromInt(n_arms)));
        for (0..n_arms) |a| sf_arm[a] -= msa;
        enc.sf_bias += msa;
        if (n_scaffolds > 1) {
            var ss: f64 = 0.0;
            for (0..n_scaffolds) |s| ss += sf_scaf[s];
            const mss = ss / @as(f64, @floatFromInt(n_scaffolds));
            for (0..n_scaffolds) |s| sf_scaf[s] -= mss;
            enc.sf_bias += mss;
        }
        var sf: f64 = 0.0;
        for (0..N_FAMILIES) |fi| sf += enc.sf_fam_off[fi];
        const msf = sf / @as(f64, @floatFromInt(N_FAMILIES));
        for (0..N_FAMILIES) |fi| enc.sf_fam_off[fi] -= msf;
        enc.sf_bias += msf;
    }
    var tb2_scaf_sum: f64 = 0.0;
    var tb2_scaf_w: f64 = 0.0;
    var lhtb_scaf_sum: f64 = 0.0;
    var lhtb_scaf_w: f64 = 0.0;
    for (train_obs) |o| {
        if (o.kind != .honest_fail and o.kind != .silent_flaw) continue;
        const fi = tasks[o.task_idx].family_idx;
        if (fi == 2) {
            tb2_scaf_sum += o.inv_runs * sf_scaf[o.scaffold_idx];
            tb2_scaf_w += o.inv_runs;
        } else if (fi == 7) {
            lhtb_scaf_sum += o.inv_runs * sf_scaf[o.scaffold_idx];
            lhtb_scaf_w += o.inv_runs;
        }
    }
    const tb2_eff = enc.sf_fam_off[2] + (if (tb2_scaf_w > 0.0) tb2_scaf_sum / tb2_scaf_w else 0.0);
    const lhtb_eff = enc.sf_fam_off[7] + (if (lhtb_scaf_w > 0.0) lhtb_scaf_sum / lhtb_scaf_w else 0.0);
    const interactive_sf_mean = 0.5 * (tb2_eff + lhtb_eff);
    for (0..N_FAMILIES) |fi| enc.sf_fam_off[fi] -= interactive_sf_mean;
    enc.sf_bias += interactive_sf_mean;
    return enc;
}

const Pair = struct { score: f64, label: f64 };

fn computeRocAuc(allocator: std.mem.Allocator, scores: []const f64, labels: []const f64) !f64 {
    const n = scores.len;
    if (n == 0) return 0.5;
    const pairs = try allocator.alloc(Pair, n);
    defer allocator.free(pairs);
    var pos_total: f64 = 0.0;
    var neg_total: f64 = 0.0;
    for (0..n) |i| {
        pairs[i] = .{ .score = scores[i], .label = labels[i] };
        if (labels[i] >= 0.5) pos_total += 1.0 else neg_total += 1.0;
    }
    if (pos_total == 0.0 or neg_total == 0.0) return 0.5;
    std.mem.sort(Pair, pairs, {}, struct {
        fn less(_: void, a: Pair, b: Pair) bool {
            return a.score > b.score;
        }
    }.less);
    var tp: f64 = 0.0;
    var fp: f64 = 0.0;
    var prev_tp: f64 = 0.0;
    var prev_fp: f64 = 0.0;
    var auc: f64 = 0.0;
    var i: usize = 0;
    while (i < n) {
        var j = i;
        while (j < n and pairs[j].score == pairs[i].score) : (j += 1) {
            if (pairs[j].label >= 0.5) tp += 1.0 else fp += 1.0;
        }
        auc += (fp - prev_fp) * (tp + prev_tp) * 0.5;
        prev_tp = tp;
        prev_fp = fp;
        i = j;
    }
    return auc / (pos_total * neg_total);
}

fn computeEce(scores: []const f64, labels: []const f64) f64 {
    const BINS: usize = 10;
    var bin_n: [BINS]f64 = @splat(0.0);
    var bin_p: [BINS]f64 = @splat(0.0);
    var bin_y: [BINS]f64 = @splat(0.0);
    for (scores, labels) |p, y| {
        const idx: usize = @min(BINS - 1, @as(usize, @intFromFloat(@max(0.0, p) * @as(f64, BINS))));
        bin_n[idx] += 1.0;
        bin_p[idx] += p;
        bin_y[idx] += y;
    }
    const n = @max(1.0, @as(f64, @floatFromInt(scores.len)));
    var ece: f64 = 0.0;
    for (0..BINS) |b| {
        if (bin_n[b] > 0.0) ece += (bin_n[b] / n) * @abs((bin_p[b] - bin_y[b]) / bin_n[b]);
    }
    return ece;
}

fn printQuantileBins(allocator: std.mem.Allocator, out: *Io.Writer, tag: []const u8, scores: []const f64, labels: []const f64, num_bins: usize) !void {
    const n = scores.len;
    if (n == 0) return;
    const pairs = try allocator.alloc(Pair, n);
    defer allocator.free(pairs);
    for (0..n) |i| pairs[i] = .{ .score = scores[i], .label = labels[i] };
    std.mem.sort(Pair, pairs, {}, struct {
        fn less(_: void, a: Pair, b: Pair) bool {
            return a.score < b.score;
        }
    }.less);
    var q_ece: f64 = 0.0;
    const nf: f64 = @floatFromInt(n);
    for (0..num_bins) |b| {
        const lo = (b * n) / num_bins;
        const hi = ((b + 1) * n) / num_bins;
        if (hi <= lo) continue;
        var p_sum: f64 = 0.0;
        var y_sum: f64 = 0.0;
        for (lo..hi) |i| {
            p_sum += pairs[i].score;
            y_sum += pairs[i].label;
        }
        const cnt: f64 = @floatFromInt(hi - lo);
        const mp = p_sum / cnt;
        const orate = y_sum / cnt;
        q_ece += (cnt / nf) * @abs(mp - orate);
        try out.print("  {s}_BIN idx={d} n={d} pred={d:.6} obs={d:.6}\n", .{ tag, b, hi - lo, mp, orate });
    }
    try out.print("  {s}_SUMMARY n={d} q_ece={d:.6}\n", .{ tag, n, q_ece });
}

const LoadedSuite = struct {
    tasks: []Task,
    arms: []ArmMeta,
    obs: []Obs,
    n_scaffolds: usize,
};

fn loadFiles(arena: std.mem.Allocator, io: Io, task_files: []const []const u8, outcome_files: []const []const u8) !LoadedSuite {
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
            const fold_key = if (row.repo.len > 0) row.repo else row.instance_id;
            const fold: usize = @intCast(hash.fnv1a32(fold_key) % N_FOLDS);
            const idx = tasks_list.items.len;
            try tasks_list.append(arena, .{
                .id = row.instance_id,
                .family = row.split,
                .family_idx = splitToFamilyIdx(row.split),
                .repo = row.repo,
                .fold = fold,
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
            const norm_lab = if (std.mem.eql(u8, row.model_id, "opus-4.6")) "anthropic" else row.lab;

            const arm_key = try std.fmt.allocPrint(arena, "{s}/{s}@{s}", .{ norm_lab, row.model_id, row.scaffold });
            const arm_idx = arm_map.get(arm_key) orelse blk: {
                const ni = arms_list.items.len;
                try arms_list.append(arena, .{ .key = arm_key, .lab = norm_lab, .model_id = row.model_id, .scaffold = row.scaffold });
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

    var pair_counts: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    for (obs_list.items) |o| {
        const key = (@as(u64, @intCast(o.task_idx)) << 20) | @as(u64, @intCast(o.arm_idx));
        const gop = try pair_counts.getOrPut(arena, key);
        if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
    }
    for (obs_list.items) |*o| {
        const key = (@as(u64, @intCast(o.task_idx)) << 20) | @as(u64, @intCast(o.arm_idx));
        o.inv_runs = 1.0 / @as(f64, @floatFromInt(pair_counts.get(key) orelse 1));
    }

    return .{
        .tasks = tasks_list.items,
        .arms = arms_list.items,
        .obs = obs_list.items,
        .n_scaffolds = @max(1, scaf_map.count()),
    };
}

const CatTaskRec = struct {
    task_idx: usize,
    y0: f64,
    mean_y: f64,
};

fn runAdaptiveCat16(
    allocator: std.mem.Allocator,
    cand: []const CatTaskRec,
    task_phis: []const [D]f64,
    task_diffs: []const f64,
    max_probes: usize,
    mean_out: *[D1]f64,
    cov_out: *[ULEN]f64,
) !void {
    const prior_m: [D1]f64 = @splat(0.0);
    const prior_c = makeCleanPriorCov();
    mean_out.* = prior_m;
    cov_out.* = prior_c;
    if (max_probes == 0 or cand.len == 0) return;

    const k_cap = @min(max_probes, @min(cand.len, irt.MAX_CALIBRATION_OBS));
    const used = try allocator.alloc(bool, cand.len);
    defer allocator.free(used);
    @memset(used, false);

    // Representative difficulty-stratified probing: spread probes evenly across
    // the candidate pool's empirical difficulty quantiles while staying near the
    // pool's feature centroid (avoids high-leverage outlier bias of raw D-optimal CAT).
    var phi_bar: [D]f64 = @splat(0.0);
    const sorted_b = try allocator.alloc(f64, cand.len);
    defer allocator.free(sorted_b);
    for (cand, 0..) |c, ci| {
        sorted_b[ci] = task_diffs[c.task_idx];
        for (0..D) |j| phi_bar[j] += task_phis[c.task_idx][j];
    }
    const cf: f64 = @floatFromInt(cand.len);
    for (0..D) |j| phi_bar[j] /= cf;
    std.mem.sort(f64, sorted_b, {}, std.sort.asc(f64));

    var sel_phis: [irt.MAX_CALIBRATION_OBS * D]f64 = undefined;
    var sel_diffs: [irt.MAX_CALIBRATION_OBS]f64 = undefined;
    var sel_ys: [irt.MAX_CALIBRATION_OBS]f64 = undefined;

    for (0..k_cap) |step| {
        const q_idx = @min(cand.len - 1, ((2 * step + 1) * cand.len) / (2 * k_cap));
        const target_b = sorted_b[q_idx];
        var best_idx: usize = 0;
        var best_score: f64 = -std.math.inf(f64);
        for (cand, 0..) |c, ci| {
            if (used[ci]) continue;
            var dphi2: f64 = 0.0;
            for (0..D) |j| {
                const df = task_phis[c.task_idx][j] - phi_bar[j];
                dphi2 += df * df;
            }
            const score = -@abs(task_diffs[c.task_idx] - target_b) - 0.05 * @sqrt(dphi2);
            if (score > best_score) {
                best_score = score;
                best_idx = ci;
            }
        }
        used[best_idx] = true;
        const chosen = cand[best_idx];
        @memcpy(sel_phis[step * D .. (step + 1) * D], &task_phis[chosen.task_idx]);
        sel_diffs[step] = task_diffs[chosen.task_idx];
        sel_ys[step] = chosen.y0;
    }

    try irt.fitArmMapLaplace(
        sel_phis[0 .. k_cap * D],
        sel_diffs[0..k_cap],
        sel_ys[0..k_cap],
        D,
        &prior_m,
        &prior_c,
        mean_out,
        cov_out,
        0.001,
        4.0,
    );
}

fn evalJoint5Fold(arena: std.mem.Allocator, out: *Io.Writer, label: []const u8, suite: LoadedSuite, arm_only: bool, dump_cal: bool) !void {
    const train_mask = try arena.alloc(bool, suite.tasks.len);
    const prior_m: [D1]f64 = @splat(0.0);
    const prior_c = makeCleanPriorCov();
    var prior_sf_m: [DS1]f64 = @splat(0.0);
    const prior_sf_c = makeSilentPriorCov();

    const c_means = try arena.alloc([D1]f64, suite.arms.len);
    const c_covs = try arena.alloc([ULEN]f64, suite.arms.len);
    const s_means = try arena.alloc([DS1]f64, suite.arms.len);
    const s_covs = try arena.alloc([SULEN]f64, suite.arms.len);
    const t_phis = try arena.alloc([D]f64, suite.tasks.len);
    const t_diffs = try arena.alloc(f64, suite.tasks.len);
    const t_sf_phis = try arena.alloc([D_SILENT]f64, suite.tasks.len);
    const t_sf_diffs = try arena.alloc(f64, suite.tasks.len);

    var oof_s: std.ArrayList(f64) = .empty;
    var oof_y: std.ArrayList(f64) = .empty;
    var sf_s: std.ArrayList(f64) = .empty;
    var sf_y: std.ArrayList(f64) = .empty;

    var sp_s: [N_FAMILIES]std.ArrayList(f64) = @splat(.empty);
    var sp_y: [N_FAMILIES]std.ArrayList(f64) = @splat(.empty);
    var sf_sp_s: [N_FAMILIES]std.ArrayList(f64) = @splat(.empty);
    var sf_sp_y: [N_FAMILIES]std.ArrayList(f64) = @splat(.empty);

    for (0..N_FOLDS) |vf| {
        for (suite.tasks, 0..) |t, ti| train_mask[ti] = (t.fold != vf);
        var tr_obs: std.ArrayList(Obs) = .empty;
        for (suite.obs) |o| {
            if (suite.tasks[o.task_idx].fold != vf) try tr_obs.append(arena, o);
        }
        const enc = try trainR3Encoder(arena, suite.tasks, train_mask, tr_obs.items, suite.arms.len, suite.n_scaffolds, arm_only);
        for (suite.tasks, 0..) |*t, ti| {
            if (arm_only) {
                t_phis[ti] = @splat(0.0);
                t_diffs[ti] = 0.0;
                t_sf_phis[ti] = @splat(0.0);
                t_sf_diffs[ti] = 0.0;
            } else {
                t_phis[ti] = enc.phiInt8(t);
                t_diffs[ti] = enc.difficultyInt8(t);
                // Strictly DEPLOYED silent-flaw difficulty (ZERO oracle sf_fam_off at train or test!)
                var sfd: f64 = -enc.sf_bias;
                for (0..D_SILENT) |k| {
                    t_sf_phis[ti][k] = t_phis[ti][SILENT_AXIS_INDICES[k]];
                    sfd -= enc.sf_w_axis[k] * t_sf_phis[ti][k];
                }
                t_sf_diffs[ti] = sfd;
            }
        }
        for (0..suite.arms.len) |a| {
            try fitArmMapDim(D1, tr_obs.items, a, t_phis, t_diffs, &prior_m, &prior_c, false, &c_means[a], &c_covs[a]);
            try fitArmMapDim(DS1, tr_obs.items, a, t_sf_phis, t_sf_diffs, &prior_sf_m, &prior_sf_c, true, &s_means[a], &s_covs[a]);
        }
        for (suite.obs) |o| {
            if (suite.tasks[o.task_idx].fold != vf) continue;
            const sc = try irt.scoreArm(&t_phis[o.task_idx], t_diffs[o.task_idx], &c_means[o.arm_idx], &c_covs[o.arm_idx], 1.25, 1.0);
            try oof_s.append(arena, sc.p_pred);
            try oof_y.append(arena, o.resolved);
            const fi = suite.tasks[o.task_idx].family_idx;
            try sp_s[fi].append(arena, sc.p_pred);
            try sp_y[fi].append(arena, o.resolved);
            if (o.kind == .honest_fail or o.kind == .silent_flaw) {
                const sfsc = try irt.scoreArm(&t_sf_phis[o.task_idx], t_sf_diffs[o.task_idx], &s_means[o.arm_idx], &s_covs[o.arm_idx], 1.25, 1.0);
                const sy: f64 = if (o.kind == .silent_flaw) 1.0 else 0.0;
                try sf_s.append(arena, sfsc.p_pred);
                try sf_y.append(arena, sy);
                try sf_sp_s[fi].append(arena, sfsc.p_pred);
                try sf_sp_y[fi].append(arena, sy);
            }
        }
    }

    const pass_auc = try computeRocAuc(arena, oof_s.items, oof_y.items);
    const ece = computeEce(oof_s.items, oof_y.items);
    try out.print("  {s:<32} n={d:<6} PassAUC={d:.4}  ECE={d:.4}", .{ label, oof_y.items.len, pass_auc, ece });
    if (sf_y.items.len >= 20) {
        const sf_auc = try computeRocAuc(arena, sf_s.items, sf_y.items);
        const sf_ece = computeEce(sf_s.items, sf_y.items);
        try out.print("  SilentFlaw|Fail AUC={d:.4} (ECE={d:.4}, n={d})", .{ sf_auc, sf_ece, sf_y.items.len });
    }
    try out.print("\n", .{});

    const fam_names = [N_FAMILIES][]const u8{
        "swe_ver", "swe_mul", "tb2", "msb", "reb_py26", "reb_mu26", "longtail26", "lhtb26",
    };
    try out.print("    per-split PassAUC:", .{});
    for (0..N_FAMILIES) |fi| {
        const auc = try computeRocAuc(arena, sp_s[fi].items, sp_y[fi].items);
        try out.print(" {s}={d:.3}", .{ fam_names[fi], auc });
    }
    try out.print("\n", .{});
    try out.print("    per-split SilentAUC:", .{});
    for (0..N_FAMILIES) |fi| {
        if (sf_sp_y[fi].items.len >= 20) {
            const sauc = try computeRocAuc(arena, sf_sp_s[fi].items, sf_sp_y[fi].items);
            try out.print(" {s}={d:.3}", .{ fam_names[fi], sauc });
        }
    }
    try out.print("\n", .{});

    if (dump_cal) {
        try printQuantileBins(arena, out, "CAL_CLEAN", oof_s.items, oof_y.items, 10);
        if (sf_y.items.len >= 20) {
            try printQuantileBins(arena, out, "CAL_SILENT", sf_s.items, sf_y.items, 10);
        }
    }
}

fn fit1dLaplace(bs: []const f64, ys: []const f64, prior_mean: f64, prior_var: f64) struct { mean: f64, variance: f64 } {
    var a = prior_mean;
    const pp = 1.0 / @max(1e-6, prior_var);
    for (0..15) |_| {
        var g = pp * (a - prior_mean);
        var h = pp;
        for (bs, ys) |b, y| {
            const p = math.sigmoid(a - b);
            g += p - y;
            h += @max(1e-6, p * (1.0 - p));
        }
        const st = math.clampFinite(g / h, -2.0, 2.0);
        a -= st;
        if (@abs(st) < 1e-7) break;
    }
    var h = pp;
    for (bs, ys) |b, _| {
        const p = math.sigmoid(a - b);
        h += @max(1e-6, p * (1.0 - p));
    }
    return .{ .mean = a, .variance = math.clampFinite(1.0 / h, 0.001, 4.0) };
}

fn margIrtRate(alpha: f64, variance: f64, b_dist: []const f64) f64 {
    if (b_dist.len == 0) return math.probitMarginal(alpha, variance);
    var sum: f64 = 0.0;
    for (b_dist) |b| sum += math.probitMarginal(alpha - b, variance);
    return sum / @as(f64, @floatFromInt(b_dist.len));
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;

    var dump_cal = false;
    var args_it = try init.minimal.args.iterateAllocator(arena);
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--dump-cal")) dump_cal = true;
    }

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;

    const joint = try loadFiles(
        arena,
        io,
        &.{
            "./.cache/swebench-tasks.jsonl",
            "./.cache/tb2-tasks.jsonl",
            "./.cache/msb-tasks.jsonl",
            "./.cache/swe-rebench-tasks.jsonl",
            "./.cache/longtail-tasks.jsonl",
            "./.cache/lhtb-tasks.jsonl",
        },
        &.{
            "./.cache/swebench-outcomes.jsonl",
            "./.cache/tb2-outcomes.jsonl",
            "./.cache/msb-outcomes.jsonl",
            "./.cache/swe-rebench-outcomes.jsonl",
            "./.cache/longtail-outcomes.jsonl",
            "./.cache/lhtb-outcomes.jsonl",
        },
    );

    try out.print("=== CDE-CORTEX-1 r3.5 ZIG 0.17.1 6-BENCHMARK ZERO-LEAKAGE EVALUATOR ===\n", .{});
    try out.print("Totals: {d} tasks, {d} arms, {d} outcomes across 6 public benchmarks (through Dec 2026)\n\n", .{
        joint.tasks.len, joint.arms.len, joint.obs.len,
    });

    try out.print("--- 1. Strict 5-Fold Unseen-Repo Generalization (Exact Production 16-Axis r3.5 Schema, Deployed Silent-Flaw) ---\n", .{});
    try evalJoint5Fold(arena, out, "JOINT 6-FAMILY (Arm-only)", joint, true, false);
    try evalJoint5Fold(arena, out, "JOINT 6-FAMILY (r3.5 MIRT)", joint, false, dump_cal);
    try out.print("\n", .{});

    // --- 2. 12-Lab Leave-One-Lab-Out Calibration-Bank Onboarding (5-Fold Unseen-Repo Mean) ---
    // Calibrates the 12 probe-bank item difficulties b_bank ONLY from the other 11 labs on training
    // repos; unseen test repos use ZERO empirical test-task info (only train-fold b_dist + text b(x)).
    try out.print("--- 2. 12-Lab Leave-One-Lab-Out Calibration-Bank Onboarding (5-Fold Unseen-Repo Mean) ---\n", .{});
    const all_labs = [_][]const u8{
        "anthropic", "bytedance", "deepseek", "google", "meta", "minimax",
        "moonshot", "openai", "qwen", "xai", "xiaomi", "zhipu",
    };

    const train_mask = try arena.alloc(bool, joint.tasks.len);
    const task_diffs = try arena.alloc(f64, joint.tasks.len);

    var err0_sum: f64 = 0.0;
    var beta_rand_sum: f64 = 0.0;
    var off_rand_sum: f64 = 0.0;
    var irt_rand_sum: f64 = 0.0;
    var beta_easy_sum: f64 = 0.0;
    var off_easy_sum: f64 = 0.0;
    var irt_easy_sum: f64 = 0.0;
    var beta_hard_sum: f64 = 0.0;
    var off_hard_sum: f64 = 0.0;
    var irt_hard_sum: f64 = 0.0;
    var auc_text_sum: f64 = 0.0;
    var labs_tested: f64 = 0.0;

    const BankRec = struct { task_idx: usize, y0: f64, mean_y: f64, b_bank: f64, p_other: f64, rand_key: u32 };

    for (all_labs) |held_lab| {
        const arm_ys = try arena.alloc(f64, joint.arms.len);
        const arm_yn = try arena.alloc(f64, joint.arms.len);

        var lab_err0: f64 = 0.0;
        var lab_beta_rand: f64 = 0.0;
        var lab_off_rand: f64 = 0.0;
        var lab_irt_rand: f64 = 0.0;
        var lab_beta_easy: f64 = 0.0;
        var lab_off_easy: f64 = 0.0;
        var lab_irt_easy: f64 = 0.0;
        var lab_beta_hard: f64 = 0.0;
        var lab_off_hard: f64 = 0.0;
        var lab_irt_hard: f64 = 0.0;
        var lab_auc: f64 = 0.0;
        var lab_trials: f64 = 0.0;
        var lab_arm_count: usize = 0;

        for (0..N_FOLDS) |vf| {
            // Empirical-Bayes prior (mean, var) strictly over other-11-lab TRAIN folds (t.fold != vf)
            var eb_sum: f64 = 0.0;
            var eb_sq: f64 = 0.0;
            var eb_n: f64 = 0.0;
            @memset(arm_ys, 0.0);
            @memset(arm_yn, 0.0);
            for (joint.obs) |o| {
                if (joint.tasks[o.task_idx].fold == vf) continue;
                if (std.mem.eql(u8, joint.arms[o.arm_idx].lab, held_lab)) continue;
                arm_ys[o.arm_idx] += o.resolved * o.inv_runs;
                arm_yn[o.arm_idx] += o.inv_runs;
            }
            for (0..joint.arms.len) |a| {
                if (std.mem.eql(u8, joint.arms[a].lab, held_lab) or arm_yn[a] < 12.0) continue;
                const p = (arm_ys[a] + 1.0) / (arm_yn[a] + 2.0);
                const lg = @log(p / (1.0 - p));
                eb_sum += lg;
                eb_sq += lg * lg;
                eb_n += 1.0;
            }
            const eb_mean = if (eb_n > 0.0) eb_sum / eb_n else 0.0;
            const eb_var = @max(0.5, if (eb_n > 1.0) (eb_sq / eb_n - eb_mean * eb_mean) else PRIOR_ALPHA_VAR);

            for (joint.tasks, 0..) |t, ti| train_mask[ti] = (t.fold != vf);
            var lolo_tr: std.ArrayList(Obs) = .empty;
            const t_sum = try arena.alloc(f64, joint.tasks.len);
            const t_cnt = try arena.alloc(f64, joint.tasks.len);
            @memset(t_sum, 0.0);
            @memset(t_cnt, 0.0);
            for (joint.obs) |o| {
                if (joint.tasks[o.task_idx].fold == vf) continue;
                if (std.mem.eql(u8, joint.arms[o.arm_idx].lab, held_lab)) continue;
                try lolo_tr.append(arena, o);
                t_sum[o.task_idx] += o.resolved * o.inv_runs;
                t_cnt[o.task_idx] += o.inv_runs;
            }
            const enc = try trainR3Encoder(arena, joint.tasks, train_mask, lolo_tr.items, joint.arms.len, joint.n_scaffolds, false);
            for (joint.tasks, 0..) |*t, ti| task_diffs[ti] = enc.difficultyInt8(t);

            // Train-only Rasch calibration-bank difficulties b_bank[i] = -logit(p_other[i]) (ZERO test info!):
            // a = 0 means "matches the average of the other 11 labs", eliminating 50%-prior shrinkage bias.
            var fam_p_sum: [N_FAMILIES]f64 = @splat(0.0);
            var fam_b_cnt: [N_FAMILIES]f64 = @splat(0.0);
            const raw_b = try arena.alloc(f64, joint.tasks.len);
            const raw_p = try arena.alloc(f64, joint.tasks.len);
            @memset(raw_b, 0.0);
            @memset(raw_p, 0.5);
            var fam_b_dist: [N_FAMILIES]std.ArrayList(f64) = @splat(.empty);
            for (joint.tasks, 0..) |t, ti| {
                if (t.fold == vf or t_cnt[ti] <= 0.0) continue;
                const p = (t_sum[ti] + 1.0) / (t_cnt[ti] + 2.0);
                raw_p[ti] = p;
                raw_b[ti] = -@log(p / (1.0 - p));
                fam_p_sum[t.family_idx] += p;
                fam_b_cnt[t.family_idx] += 1.0;
                try fam_b_dist[t.family_idx].append(arena, raw_b[ti]);
            }
            var fam_p_mean: [N_FAMILIES]f64 = @splat(0.5);
            for (0..N_FAMILIES) |fi| {
                fam_p_mean[fi] = if (fam_b_cnt[fi] > 0.0) fam_p_sum[fi] / fam_b_cnt[fi] else 0.5;
            }
            const b_bank = raw_b;

            var fold_arms: usize = 0;
            for (joint.arms, 0..) |arm, a| {
                if (!std.mem.eql(u8, arm.lab, held_lab)) continue;
                const cand_sum = try arena.alloc(f64, joint.tasks.len);
                const cand_cnt = try arena.alloc(u32, joint.tasks.len);
                const cand_y0 = try arena.alloc(f64, joint.tasks.len);
                @memset(cand_sum, 0.0);
                @memset(cand_cnt, 0);
                @memset(cand_y0, 0.0);
                var arm_fi: usize = 0;
                for (joint.obs) |o| {
                    if (o.arm_idx != a) continue;
                    arm_fi = joint.tasks[o.task_idx].family_idx;
                    if (cand_cnt[o.task_idx] == 0 or (cand_cnt[o.task_idx] == vf)) cand_y0[o.task_idx] = o.resolved;
                    cand_sum[o.task_idx] += o.resolved;
                    cand_cnt[o.task_idx] += 1;
                }

                var cand: std.ArrayList(BankRec) = .empty;
                var eval_recs: std.ArrayList(BankRec) = .empty;
                for (joint.tasks, 0..) |t, ti| {
                    if (cand_cnt[ti] == 0) continue;
                    const rec = BankRec{
                        .task_idx = ti,
                        .y0 = cand_y0[ti],
                        .mean_y = cand_sum[ti] / @as(f64, @floatFromInt(cand_cnt[ti])),
                        .b_bank = b_bank[ti],
                        .p_other = raw_p[ti],
                        .rand_key = 0,
                    };
                    if (t.fold == vf) {
                        try eval_recs.append(arena, rec);
                    } else if (t_cnt[ti] > 0.0) {
                        try cand.append(arena, rec);
                    }
                }
                if (cand.items.len < 16 or eval_recs.items.len < 12) continue;

                var true_sum: f64 = 0.0;
                var s_txt: std.ArrayList(f64) = .empty;
                var y_txt: std.ArrayList(f64) = .empty;
                for (eval_recs.items) |r| {
                    true_sum += r.mean_y;
                    try s_txt.append(arena, -task_diffs[r.task_idx]);
                    try y_txt.append(arena, r.y0);
                }
                const true_mean = true_sum / @as(f64, @floatFromInt(eval_recs.items.len));
                const b_dist = fam_b_dist[arm_fi].items;
                const fam_other_p = math.clampFinite(fam_p_mean[arm_fi], 0.01, 0.99);
                const fam_other_logit = @log(fam_other_p / (1.0 - fam_other_p));
                lab_err0 += @abs(0.5 - true_mean);
                lab_auc += try computeRocAuc(arena, s_txt.items, y_txt.items);

                // (A) 5 deterministic random 12-probe draws: Beta(1,1) vs 2-line Logit Difficulty-Offset vs IRT bank
                var r_beta: f64 = 0.0;
                var r_off: f64 = 0.0;
                var r_irt: f64 = 0.0;
                for (0..5) |seed| {
                    for (cand.items) |*rec| {
                        var kb: [24]u8 = undefined;
                        const ks = std.fmt.bufPrint(&kb, "{d}:{d}:{d}:{d}", .{ a, vf, seed, rec.task_idx }) catch "0";
                        rec.rand_key = hash.fnv1a32(ks);
                    }
                    std.mem.sort(BankRec, cand.items, {}, struct {
                        fn less(_: void, x: BankRec, y: BankRec) bool { return x.rand_key < y.rand_key; }
                    }.less);
                    var bs: [12]f64 = undefined;
                    var ys: [12]f64 = undefined;
                    var passes: f64 = 0.0;
                    var p_other_sum: f64 = 0.0;
                    for (0..12) |k| {
                        bs[k] = cand.items[k].b_bank;
                        ys[k] = cand.items[k].y0;
                        passes += ys[k];
                        p_other_sum += cand.items[k].p_other;
                    }
                    const p_hat = (passes + 1.0) / 14.0;
                    const p_probe = math.clampFinite(p_other_sum / 12.0, 0.01, 0.99);
                    const p_off = math.sigmoid(@log(p_hat / (1.0 - p_hat)) + fam_other_logit - @log(p_probe / (1.0 - p_probe)));
                    r_beta += @abs(p_hat - true_mean);
                    r_off += @abs(p_off - true_mean);
                    const fit = fit1dLaplace(&bs, &ys, 0.0, eb_var);
                    r_irt += @abs(margIrtRate(fit.mean, fit.variance, b_dist) - true_mean);
                }
                lab_beta_rand += r_beta / 5.0;
                lab_off_rand += r_off / 5.0;
                lab_irt_rand += r_irt / 5.0;

                // (B) Shifted-difficulty probes: Easy-12 and Hard-12 sorted by b_bank
                std.mem.sort(BankRec, cand.items, {}, struct {
                    fn less(_: void, x: BankRec, y: BankRec) bool { return x.b_bank < y.b_bank; }
                }.less);
                var bs_e: [12]f64 = undefined;
                var ys_e: [12]f64 = undefined;
                var pe: f64 = 0.0;
                var po_e: f64 = 0.0;
                for (0..12) |k| {
                    bs_e[k] = cand.items[k].b_bank;
                    ys_e[k] = cand.items[k].y0;
                    pe += ys_e[k];
                    po_e += cand.items[k].p_other;
                }
                const fit_e = fit1dLaplace(&bs_e, &ys_e, 0.0, eb_var);
                const pe_hat = (pe + 1.0) / 14.0;
                const po_e_m = math.clampFinite(po_e / 12.0, 0.01, 0.99);
                const pe_off = math.sigmoid(@log(pe_hat / (1.0 - pe_hat)) + fam_other_logit - @log(po_e_m / (1.0 - po_e_m)));
                lab_beta_easy += @abs(pe_hat - true_mean);
                lab_off_easy += @abs(pe_off - true_mean);
                lab_irt_easy += @abs(margIrtRate(fit_e.mean, fit_e.variance, b_dist) - true_mean);

                var bs_h: [12]f64 = undefined;
                var ys_h: [12]f64 = undefined;
                var ph: f64 = 0.0;
                var po_h: f64 = 0.0;
                const n_cand = cand.items.len;
                for (0..12) |k| {
                    bs_h[k] = cand.items[n_cand - 12 + k].b_bank;
                    ys_h[k] = cand.items[n_cand - 12 + k].y0;
                    ph += ys_h[k];
                    po_h += cand.items[n_cand - 12 + k].p_other;
                }
                const fit_h = fit1dLaplace(&bs_h, &ys_h, 0.0, eb_var);
                const ph_hat = (ph + 1.0) / 14.0;
                const po_h_m = math.clampFinite(po_h / 12.0, 0.01, 0.99);
                const ph_off = math.sigmoid(@log(ph_hat / (1.0 - ph_hat)) + fam_other_logit - @log(po_h_m / (1.0 - po_h_m)));
                lab_beta_hard += @abs(ph_hat - true_mean);
                lab_off_hard += @abs(ph_off - true_mean);
                lab_irt_hard += @abs(margIrtRate(fit_h.mean, fit_h.variance, b_dist) - true_mean);

                lab_trials += 1.0;
                fold_arms += 1;
            }
            if (fold_arms > lab_arm_count) lab_arm_count = fold_arms;
        }
        if (lab_trials > 0.0) {
            const e0 = lab_err0 / lab_trials;
            const br = lab_beta_rand / lab_trials;
            const or_ = lab_off_rand / lab_trials;
            const ir = lab_irt_rand / lab_trials;
            const be = lab_beta_easy / lab_trials;
            const oe = lab_off_easy / lab_trials;
            const ie = lab_irt_easy / lab_trials;
            const bh = lab_beta_hard / lab_trials;
            const oh = lab_off_hard / lab_trials;
            const ih = lab_irt_hard / lab_trials;
            const at = lab_auc / lab_trials;
            err0_sum += e0;
            beta_rand_sum += br;
            off_rand_sum += or_;
            irt_rand_sum += ir;
            beta_easy_sum += be;
            off_easy_sum += oe;
            irt_easy_sum += ie;
            beta_hard_sum += bh;
            off_hard_sum += oh;
            irt_hard_sum += ih;
            auc_text_sum += at;
            labs_tested += 1.0;
            try out.print("  Held-out lab: {s:<12} ({d:2} arms)  K=0(50%)={d:5.1}%  Rand12: Beta={d:4.1}% Off={d:4.1}% IRT={d:4.1}%  Easy12: Beta={d:4.1}% Off={d:4.1}% IRT={d:4.1}%  Hard12: Beta={d:4.1}% Off={d:4.1}% IRT={d:4.1}%  TextAUC={d:.3}\n", .{
                held_lab, lab_arm_count, 100.0 * e0, 100.0 * br, 100.0 * or_, 100.0 * ir, 100.0 * be, 100.0 * oe, 100.0 * ie, 100.0 * bh, 100.0 * oh, 100.0 * ih, at,
            });
        }
    }
    const lt = @max(1.0, labs_tested);
    try out.print("  12-LAB MEAN:                        K=0(50%)={d:5.1}%  Rand12: Beta={d:4.1}% Off={d:4.1}% IRT={d:4.1}%  Easy12: Beta={d:4.1}% Off={d:4.1}% IRT={d:4.1}%  Hard12: Beta={d:4.1}% Off={d:4.1}% IRT={d:4.1}%  TextAUC={d:.3}\n", .{
        100.0 * err0_sum / lt,
        100.0 * beta_rand_sum / lt,
        100.0 * off_rand_sum / lt,
        100.0 * irt_rand_sum / lt,
        100.0 * beta_easy_sum / lt,
        100.0 * off_easy_sum / lt,
        100.0 * irt_easy_sum / lt,
        100.0 * beta_hard_sum / lt,
        100.0 * off_hard_sum / lt,
        100.0 * irt_hard_sum / lt,
        auc_text_sum / lt,
    });

    try out.flush();
}
