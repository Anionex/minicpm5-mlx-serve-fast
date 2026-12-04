//! Native MiniCPM5 MoE for MLX-Serve. Uses the host KV cache for prefill and decode.
const std = @import("std");
const kit = @import("mlx_serve");
const c = @import("mlx_c");
const abi = kit.abi.plugin;
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.25.0";

pub const plugin = kit.sdk.Plugin{
    .name = "minicpm5_greedy",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .resume_prompt = &resumePrompt, .state_bytes = &stateBytes },
    .activate_slot = &activate,
    .release_slot = &releaseSlot,
    .weights = &.{},
    .spec = &.{ .trunk_weight = &trunkWeight, .native_drafter = &.{ .step = &greedyRound } },
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

const A = c.mlx_array;
const Projection = struct { weight: A = .{}, scales: A = .{}, biases: A = .{} };
const FFN = struct { gate: Projection = .{}, up: Projection = .{}, down: Projection = .{} };
const Layer = struct { ln1: A = .{}, ln2: A = .{}, qkv: Projection = .{}, q: Projection = .{}, k: Projection = .{}, v: Projection = .{}, o: Projection = .{}, mlp: FFN = .{}, experts: FFN = .{}, decode_views: FFN = .{}, router: A = .{}, correction: A = .{} };
const Kernel = @import("experts.zig").Kernel;
const RopeKernel = @import("rope.zig").Kernel;
const Layout = @import("compact-layout.zig").Layout;
const HeadKernel = @import("head.zig").Kernel;
const Scout = @import("scout.zig");
const Slot = struct { kv: []Kv, prompt: []const u32 = &.{} };
const Prefix = struct { kv: []Kv, tokens: []const u32 };
const min_cached_tokens = 512;
const max_cached_tokens = 32 * 1024;
const Kv = struct { k: A = .{}, v: A = .{} };
const Model = struct { slots: std.AutoHashMapUnmanaged(u32, Slot) = .empty, prefix: ?Prefix = null, scout: ?Scout.Weights = null, rope_kernel: ?RopeKernel = null, compact_head: ?Layout = null, pair: ?Kernel = null, down: ?Kernel = null, heads: [8]?HeadKernel = @splat(null), cfg: config.Config, caps: abi.Caps, stream: c.mlx_stream, embed: A = .{}, norm: A = .{}, head: A = .{}, scale: A = .{}, layers: []Layer, observed: u64 = 0 };

fn trunkWeight(ptr: *anyopaque, kind: abi.TrunkWeight, out: *kit.abi.quant.Weight) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(ptr));
    out.* = .{ .w = .{ .ctx = if (kind == .embed) m.embed.ctx else m.head.ctx } };
    return .ok;
}

fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const k = config.of(p);
    const h: u64 = k.hidden_size;
    const kv: u64 = @as(u64, k.num_key_value_heads) * k.head_dim;
    const q: u64 = @as(u64, k.num_attention_heads) * k.head_dim;
    const moe_layers: u64 = k.num_hidden_layers - k.first_k_dense_replace;
    const proj = @as(u64, k.num_hidden_layers) * h * (3 * q + 2 * kv) + 3 * h * (@as(u64, k.first_k_dense_replace) * k.intermediate_size + moe_layers * (@as(u64, k.n_routed_experts) + 1) * k.moe_intermediate_size);
    const proj_bytes = if (k.quantization) |z| proj * z.bits / 8 + proj * 8 / z.group_size else proj * 2;
    const layout_bytes = if (h == 2048 and k.vocab_size == 130560) h * k.vocab_size * 193 / 128 else 0;
    out.* = .{ .load_bytes = (if (h == 2048 and k.vocab_size == 130560) @as(u64, 167_639_040) else 0) + layout_bytes + proj_bytes + 4 * h * k.vocab_size + 2 * moe_layers * h * k.n_routed_experts + 2 * h * (2 * k.num_hidden_layers + 1) + 4 * moe_layers * k.n_routed_experts, .kv_per_token = 4 * kv * k.num_hidden_layers };
}

fn get(src: *const kit.abi.quant.Source, prefix: []const u8, suffix: []const u8, dest: *A) !void {
    var buf: [180]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
    const ref = src.tensor(name);
    if (ref.ctx == null or c.mlx_array_set(dest, .{ .ctx = ref.ctx }) != 0) return error.MissingWeight;
}
fn readProj(src: *const kit.abi.quant.Source, prefix: []const u8, suffix: []const u8, dst: *Projection, quant: bool) !void {
    var buf: [160]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
    try get(src, key, ".weight", &dst.weight);
    if (quant) {
        try get(src, key, ".scales", &dst.scales);
        try get(src, key, ".biases", &dst.biases);
    }
}
fn readFFN(src: *const kit.abi.quant.Source, prefix: []const u8, suffix: []const u8, dst: *FFN, quant: bool) !void {
    var buf: [140]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
    try readProj(src, key, ".gate_proj", &dst.gate, quant);
    try readProj(src, key, ".up_proj", &dst.up, quant);
    try readProj(src, key, ".down_proj", &dst.down, quant);
}
fn freeWeights(value: anytype) void {
    if (@TypeOf(value) == A) {
        if (value.ctx != null) _ = c.mlx_array_free(value);
    } else {
        inline for (@typeInfo(@TypeOf(value)).@"struct".field_names) |name| freeWeights(@field(value, name));
    }
}
// Gate and up share an input. Pack output rows along axis zero once at load.
fn packRows(stream: c.mlx_stream, parts: []const Projection) !Projection {
    var combined: Projection = .{};
    errdefer freeWeights(combined);
    inline for (.{ "weight", "scales", "biases" }) |field| {
        if (@field(parts[0], field).ctx != null) {
            var inputs: [3]A = undefined;
            for (parts, 0..) |part, i| inputs[i] = @field(part, field);
            const vec = c.mlx_vector_array_new_data(&inputs, parts.len);
            defer _ = c.mlx_vector_array_free(vec);
            var y = c.mlx_array_new();
            if (c.mlx_concatenate_axis(&y, vec, 0, stream) != 0) return error.PackingFailed;
            @field(combined, field) = y;
            if (c.mlx_array_eval(y) != 0) return error.PackingFailed;
        }
    }
    return combined;
}
fn sliceChannels(g: *Graph, x: A, t: c_int, start: c_int, end: c_int) !A {
    return g.op(c.mlx_slice, .{ x, &[_]c_int{ 0, 0, start }, 3, &[_]c_int{ 1, t, end }, 3, &[_]c_int{ 1, 1, 1 }, 3 });
}
// Keep individual row views for bulk prefill; decode and short verifies can issue one QKV projection.
fn narrowProjection(stream: c.mlx_stream, joined_qkv: Projection, first: c_int, count: c_int) !Projection {
    var sliced: Projection = .{};
    errdefer freeWeights(sliced);
    inline for (.{ "weight", "scales", "biases" }) |field| {
        const src = @field(joined_qkv, field);
        if (src.ctx != null) {
            var part = c.mlx_array_new();
            if (c.mlx_slice(&part, src, &[_]c_int{ first, 0 }, 2, &[_]c_int{ first + count, c.mlx_array_dim(src, 1) }, 2, &[_]c_int{ 1, 1 }, 2, stream) != 0) return error.PackingFailed;
            @field(sliced, field) = part;
        }
    }
    return sliced;
}
fn makeViews(m: *Model, source: FFN, result: *FFN) !void {
    inline for (.{ "gate", "up", "down" }) |name| {
        inline for (.{ "weight", "scales", "biases" }) |field| {
            const arr = @field(@field(source, name), field);
            const sh = [_]c_int{ 1, c.mlx_array_dim(arr, 1), c.mlx_array_dim(arr, 2) };
            var view = c.mlx_array_new();
            if (c.mlx_slice(&view, arr, &[_]c_int{ 0, 0, 0 }, 3, &sh, 3, &[_]c_int{ 1, 1, 1 }, 3, m.stream) != 0) return error.BindingView;
            @field(@field(result, name), field) = view;
        }
    }
}
fn supportsExpertKernel(l: Layer) bool {
    inline for (.{ l.experts, l.mlp }) |bank| {
        inline for (.{ bank.gate, bank.up, bank.down }) |p| {
            if (c.mlx_array_dtype(p.weight) != c.MLX_UINT32 or c.mlx_array_dtype(p.scales) != c.MLX_FLOAT32 or c.mlx_array_dtype(p.biases) != c.MLX_FLOAT32) return false;
        }
    }
    return true;
}
fn readWeights(m: *Model, src: *const kit.abi.quant.Source) !void {
    try get(src, "model", ".embed_tokens.weight", &m.embed);
    try get(src, "model", ".norm.weight", &m.norm);
    try get(src, "lm_head", ".weight", &m.head);
    const quant = m.cfg.quantization != null;
    for (m.layers, 0..) |*l, i| {
        var buf: [48]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&buf, "model.layers.{d}.", .{i});
        try get(src, prefix, "input_layernorm.weight", &l.ln1);
        try get(src, prefix, "post_attention_layernorm.weight", &l.ln2);
        inline for (.{ "q", "k", "v", "o" }) |key| try readProj(src, prefix, "self_attn." ++ key ++ "_proj", &@field(l, key), quant);
        if (i < m.cfg.first_k_dense_replace) {
            try readFFN(src, prefix, "mlp", &l.mlp, quant);
        } else {
            try get(src, prefix, "mlp.gate.weight", &l.router);
            try get(src, prefix, "mlp.gate.e_score_correction_bias", &l.correction);
            var router = c.mlx_array_new();
            if (c.mlx_astype(&router, l.router, c.MLX_FLOAT32, m.stream) != 0) return error.RouterCast;
            _ = c.mlx_array_free(l.router);
            l.router = router;
            try readFFN(src, prefix, "mlp.shared_experts", &l.mlp, quant);
            try readFFN(src, prefix, "mlp.switch_mlp", &l.experts, quant);
            if (m.pair != null and supportsExpertKernel(l.*)) try makeViews(m, l.experts, &l.decode_views);
        }
        if (m.cfg.quantization) |q| {
            if (q.bits == 4 and q.group_size == 128 and m.cfg.hidden_size == 2048) {
                l.qkv = try packRows(m.stream, &.{ l.q, l.k, l.v });
                var first: c_int = 0;
                inline for (.{ "q", "k", "v" }) |name| {
                    const count = c.mlx_array_dim(@field(l, name).weight, 0);
                    const part = try narrowProjection(m.stream, l.qkv, first, count);
                    freeWeights(@field(l, name));
                    @field(l, name) = part;
                    first += count;
                }
            }
        }
        const gate_up = try packRows(m.stream, &.{ l.mlp.gate, l.mlp.up });
        freeWeights(l.mlp.gate);
        freeWeights(l.mlp.up);
        l.mlp.gate = gate_up;
        l.mlp.up = .{};
    }
}
fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const src = ctx.weights orelse {
        out.* = Verdict.refuse(.failed, "MiniCPM5 needs MLX tensors");
        return null;
    };
    const k = config.of(ctx.parsed).*;
    const m = gpa.create(Model) catch {
        out.* = Verdict.refuse(.failed, "Model allocation failed");
        return null;
    };
    const layers = gpa.alloc(Layer, k.num_hidden_layers) catch {
        gpa.destroy(m);
        out.* = Verdict.refuse(.failed, "Layer allocation failed");
        return null;
    };
    @memset(layers, .{});
    m.* = .{ .cfg = k, .caps = ctx.parsed.caps, .stream = .{ .ctx = ctx.stream.ctx }, .layers = layers, .scale = c.mlx_array_new_float32(k.routed_scaling_factor) };
    if (k.hidden_size == 2048 and k.moe_intermediate_size == 512 and k.num_experts_per_tok == 16 and k.routed_scaling_factor == 3.66 and k.quantization != null and k.quantization.?.bits == 4 and k.quantization.?.group_size == 128) {
        m.down = Kernel.init(false) catch null;
        if (m.down != null) m.pair = Kernel.init(true) catch null;
    }
    if (k.rope_theta == 5000000 and k.hidden_size == 2048 and k.num_attention_heads == 32 and k.num_key_value_heads == 2 and k.head_dim == 128)
        m.rope_kernel = RopeKernel.init() catch null;
    readWeights(m, src) catch {
        unload(m);
        out.* = Verdict.refuse(.failed, "Missing or invalid MiniCPM5 MLX tensors");
        return null;
    };
    if (k.hidden_size == 2048 and k.vocab_size == 130560 and c.mlx_array_dtype(m.head) == c.MLX_BFLOAT16) {
        m.compact_head = Layout.init(m.head, m.stream) catch null;
        for (&m.heads, 1..) |*slot, t| slot.* = HeadKernel.init(@intCast(t), 2048, 130560, m.compact_head != null) catch null;
    }
    if (k.hidden_size == 2048 and k.vocab_size == 130560) m.scout = Scout.Weights.init(src, m.stream) catch {
        unload(m);
        out.* = Verdict.refuse(.failed, "Missing 4-bit scout");
        return null;
    };
    return m;
}
fn unload(ptr: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(ptr));
    var slot_it = m.slots.valueIterator();
    while (slot_it.next()) |slot| freeSlot(slot.*);
    m.slots.deinit(gpa);
    if (m.prefix) |prefix| freePrefix(prefix);
    if (m.scout) |w| w.deinit();
    if (m.pair) |p1| p1.deinit();
    if (m.down) |p2| p2.deinit();
    for (m.layers) |l| freeWeights(l);
    for (m.heads) |h| if (h) |kernel| kernel.deinit();
    freeWeights(m.embed);
    freeWeights(m.norm);
    if (m.rope_kernel) |rk| rk.deinit();
    if (m.compact_head) |l| l.deinit();
    freeWeights(m.head);
    freeWeights(m.scale);
    gpa.free(m.layers);
    gpa.destroy(m);
}

/// The arrays of one forward, freed together.
const Graph = struct {
    s: c.mlx_stream,
    live: std.ArrayList(c.mlx_array) = .empty,
    verify: bool = false,
    row_ids: A = .{},

    fn deinit(g: *Graph) void {
        for (g.live.items) |x| _ = c.mlx_array_free(x);
        g.live.deinit(gpa);
    }
    /// `f(&out, args..., stream)`, the result kept until `deinit`.
    pub fn op(g: *Graph, comptime f: anytype, args: anytype) !c.mlx_array {
        var r = c.mlx_array_new();
        if (@call(.auto, f, .{&r} ++ args ++ .{g.s}) != 0) {
            _ = c.mlx_array_free(r);
            return error.MlxOpFailed;
        }
        try g.live.append(gpa, r);
        return r;
    }
    fn linear(g: *Graph, x: c.mlx_array, w: c.mlx_array) !c.mlx_array {
        const axes = [_]c_int{ 1, 0 };
        const wt = try g.op(c.mlx_transpose_axes, .{ w, &axes, 2 });
        if (!g.verify) return g.op(c.mlx_matmul, .{ x, wt });
        const input = c.mlx_array_dim(w, 1);
        const output = c.mlx_array_dim(w, 0);
        const n: c_int = @intCast(c.mlx_array_size(x) / @as(usize, @intCast(input)));
        const z = try g.zerosForRows(n);
        const val = try g.op(c.mlx_gather_mm, .{ try g.reshape(x, &.{ n, 1, input }), try g.reshape(wt, &.{ 1, input, output }), A{}, z, false });
        return if (c.mlx_array_ndim(x) == 2) g.reshape(val, &.{ n, output }) else g.reshape(val, &.{ 1, n, output });
    }
    fn zerosForRows(g: *Graph, n: c_int) !A {
        if (g.row_ids.ctx == null or c.mlx_array_dim(g.row_ids, 0) != n) g.row_ids = try g.op(c.mlx_zeros, .{ &[_]c_int{n}, 1, c.MLX_UINT32 });
        return g.row_ids;
    }
    fn asBank(g: *Graph, x: A) !A {
        return g.reshape(x, &.{ 1, c.mlx_array_dim(x, 0), c.mlx_array_dim(x, 1) });
    }
    fn reshape(g: *Graph, x: c.mlx_array, shape: []const c_int) !c.mlx_array {
        return g.op(c.mlx_reshape, .{ x, shape.ptr, shape.len });
    }
    /// `sum = x + o` and `normed = rms_norm(sum, w, eps)`: the SDK's fused block (`kit.blocks`, bit-identical to the
    /// pair) where it is eligible, else the two mlx-c ops. A block takes `kit.mlx` handles, which are `{ctx}` like these.
    fn addNorm(g: *Graph, x: c.mlx_array, o: c.mlx_array, w: c.mlx_array, eps: f32) !struct { sum: c.mlx_array, normed: c.mlx_array } {
        const eps_arr = c.mlx_array_new_float32(eps);
        try g.live.append(gpa, eps_arr);
        const fused = try kit.blocks.norms.residual_norm.fusedAddRmsNorm(.{ .ctx = g.s.ctx }, .{ .ctx = x.ctx }, .{ .ctx = o.ctx }, .{ .ctx = w.ctx }, .{ .ctx = eps_arr.ctx });
        if (fused) |r| {
            const sum: c.mlx_array = .{ .ctx = r.sum.ctx };
            const normed: c.mlx_array = .{ .ctx = r.normed.ctx };
            try g.live.append(gpa, sum);
            try g.live.append(gpa, normed);
            return .{ .sum = sum, .normed = normed };
        }
        const sum = try g.op(c.mlx_add, .{ x, o });
        return .{ .sum = sum, .normed = try g.op(c.mlx_fast_rms_norm, .{ sum, w, eps }) };
    }
    fn swap12(g: *Graph, x: c.mlx_array) !c.mlx_array {
        const axes = [_]c_int{ 0, 2, 1, 3 };
        return g.op(c.mlx_transpose_axes, .{ x, &axes, axes.len });
    }
    /// A new reference for the host.
    fn out(x: c.mlx_array) abi.Array {
        var r = c.mlx_array_new();
        _ = c.mlx_array_set(&r, x);
        return .{ .ctx = r.ctx };
    }
};

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "minicpm5_moe: forward mode not declared");
    if (f.capture_layers.len > 0 and out.captured == null) return Verdict.refuse(.failed, "missing capture destination");
    for (f.capture_layers.slice()) |layer| if (layer >= m.cfg.num_hidden_layers) return Verdict.refuse(.failed, "invalid capture layer");
    const ops = f.cache_ops orelse return Verdict.refuse(.failed, "minicpm5_moe: a decoder needs the engine's cache");
    const slots = f.caches.len;
    if (slots == 0 or f.rows == 0 or f.positions.len != slots) return Verdict.refuse(.failed, "minicpm5_moe: tokens are not rows x slots");
    // The engine hands its ids either on the host (`tokens`) or as a device array `[slots, rows]` (`ids`).
    if (f.ids.ctx == null) {
        const ids = f.tokens.slice();
        if (ids.len != f.rows * slots) return Verdict.refuse(.failed, "minicpm5_moe: tokens are not rows x slots");
        for (ids) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "minicpm5_moe: token id past the vocabulary");
    }
    if (std.c.getenv("MINICPM5_TRACE_SHAPES") != null) {
        const bit: u6 = @truncate(@as(u32, @backingInt(f.mode)) * 12 + @min(f.rows, 11));
        if ((m.observed & (@as(u64, 1) << bit)) == 0) {
            std.debug.print("[MiniCPM5] mode={s} rows={d} pos={d} taps={d} row_exact={} logits={s}\n", .{ @tagName(f.mode), f.rows, f.positions.slice()[0], f.capture_layers.len, f.row_exact, @tagName(f.logits) });
            m.observed |= @as(u64, 1) << bit;
        }
    }
    run(m, f, ops, out) catch return Verdict.refuse(.failed, "minicpm5_moe: an MLX op failed");
    return .ok;
}

/// Each slot runs on its own cache and position; the rows stack slot after slot.
fn run(m: *Model, f: *const abi.Forward, ops: *const abi.CacheOps, out: *abi.ForwardOut) !void {
    var g: Graph = .{ .s = m.stream, .verify = f.rows > 1 and (f.mode == .verify or (f.row_exact and f.capture_layers.len > 0 and f.rows <= 8 and f.logits == .all_rows)) };
    defer g.deinit();
    const rows: c_int = @intCast(f.rows);
    var hiddens: std.ArrayList(c.mlx_array) = .empty;
    defer hiddens.deinit(gpa);
    const taps = f.capture_layers.slice();
    const captures = try gpa.alloc(A, taps.len * f.caches.len);
    defer gpa.free(captures);
    _ = ops;
    for (f.positions.slice(), 0..) |pos, i| {
        const slot: c_int = @intCast(i);
        const ids = if (f.ids.ctx != null)
            try g.reshape(try g.op(c.mlx_slice, .{ c.mlx_array{ .ctx = f.ids.ctx }, &[_]c_int{ slot, 0 }, 2, &[_]c_int{ slot + 1, rows }, 2, &[_]c_int{ 1, 1 }, 2 }), &.{rows})
        else blk: {
            const toks = f.tokens.slice()[i * f.rows ..][0..f.rows];
            const a = c.mlx_array_new_data(toks.ptr, &[_]c_int{rows}, 1, c.MLX_UINT32);
            try g.live.append(gpa, a);
            break :blk a;
        };
        const owned = try acquire(m, if (f.slots.len > i) f.slots.slice()[i] else 0);
        const x = try decoder(m, &g, owned, ids, @intCast(pos), taps, captures[i * taps.len ..][0..taps.len]);
        const h = if (f.logits == .last_row) try g.op(c.mlx_slice, .{ x, &[_]c_int{ rows - 1, 0 }, 2, &[_]c_int{ rows, @intCast(m.cfg.hidden_size) }, 2, &[_]c_int{ 1, 1 }, 2 }) else x;
        try hiddens.append(gpa, h);
    }
    if (taps.len != 0) {
        const tmp = try gpa.alloc(A, f.caches.len);
        defer gpa.free(tmp);
        for (0..taps.len) |j| {
            for (tmp, 0..) |*dst, i| dst.* = captures[i * taps.len + j];
            const cv = c.mlx_vector_array_new_data(tmp.ptr, tmp.len);
            defer _ = c.mlx_vector_array_free(cv);
            out.captured.?[j] = Graph.out(try g.op(c.mlx_concatenate_axis, .{ cv, 0 }));
        }
    }
    const vec = c.mlx_vector_array_new_data(hiddens.items.ptr, hiddens.items.len);
    defer _ = c.mlx_vector_array_free(vec);
    const h = try g.op(c.mlx_concatenate_axis, .{ vec, 0 });
    if (f.logits != .none) {
        const n: usize = @intCast(c.mlx_array_dim(h, 0));
        const kernel = if ((n == 1 or g.verify) and n > 0 and n <= 8 and c.mlx_array_dtype(h) == c.MLX_BFLOAT16) m.heads[n - 1] else null;
        const projected = if (kernel) |fast| blk: {
            const y = try fast.apply(h, m.head, m.compact_head, m.stream);
            try g.live.append(gpa, y);
            break :blk y;
        } else try g.linear(h, m.head);
        out.logits = Graph.out(try g.op(c.mlx_astype, .{ projected, c.MLX_FLOAT32 }));
    }
    if (f.want_hidden) out.hidden = Graph.out(h);
    for (f.positions.slice(), 0..) |pos, i| {
        if (f.slots.len <= i) continue;
        const slot = m.slots.getPtr(f.slots.slice()[i]) orelse continue;
        if (slot.prompt.len != 0 and pos + f.rows == slot.prompt.len) {
            // This point precedes any generated token. Later decode appends must not
            // change the saved prompt, even if generation fails or is cancelled.
            savePrefix(m, slot) catch {};
            gpa.free(slot.prompt);
            slot.prompt = &.{};
        }
    }
}

/// One slot's rows through the trunk: the final-normed hidden `[rows, hidden]`.
fn decoder(m: *Model, g: *Graph, slot_cache: *Slot, ids: c.mlx_array, pos: c_int, taps: []const u32, captures: []A) !c.mlx_array {
    const k = m.cfg;
    const t: c_int = @intCast(c.mlx_array_size(ids));
    var x = try g.reshape(try g.op(c.mlx_take_axis, .{ m.embed, ids, 0 }), &.{ 1, t, @intCast(k.hidden_size) });
    const nh: c_int = @intCast(k.num_attention_heads);
    const nkv: c_int = @intCast(k.num_key_value_heads);
    const hd: c_int = @intCast(k.head_dim);
    const base: c.mlx_optional_float = .{ .value = k.rope_theta, .has_value = true };
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(k.head_dim)));
    const no_array = c.mlx_array_new();
    var h = try g.op(c.mlx_fast_rms_norm, .{ x, m.layers[0].ln1, k.rms_norm_eps });
    const position = c.mlx_array_new_int(pos);
    try g.live.append(gpa, position);
    for (m.layers, 0..) |*l, li| {
        const joined_qkv = if ((t == 1 or g.verify) and l.qkv.weight.ctx != null) try projection(m, g, h, l.qkv) else A{};
        const qw = 2 * nh * hd;
        const kw = nkv * hd;
        const qgate = try g.reshape(if (joined_qkv.ctx != null) try sliceChannels(g, joined_qkv, t, 0, qw) else try projection(m, g, h, l.q), &.{ 1, t, nh, 2 * hd });
        var q: A = undefined;
        var kk: A = undefined;
        if (t == 1 and joined_qkv.ctx != null and c.mlx_array_dtype(joined_qkv) == c.MLX_BFLOAT16 and m.rope_kernel != null) {
            const qk = try m.rope_kernel.?.apply(joined_qkv, position, g.s);
            q = qk.q;
            kk = qk.k;
            try g.live.append(gpa, q);
            try g.live.append(gpa, kk);
        } else {
            q = try g.op(c.mlx_fast_rope, .{ try g.swap12(try headSlice(g, qgate, t, nh, hd, 0)), hd, false, base, 1.0, pos, no_array });
            kk = try g.op(c.mlx_fast_rope, .{ try g.swap12(try g.reshape(if (joined_qkv.ctx != null) try sliceChannels(g, joined_qkv, t, qw, qw + kw) else try projection(m, g, h, l.k), &.{ 1, t, nkv, hd })), hd, false, base, 1.0, pos, no_array });
        }
        const v = try g.swap12(try g.reshape(if (joined_qkv.ctx != null) try sliceChannels(g, joined_qkv, t, qw + kw, qw + 2 * kw) else try projection(m, g, h, l.v), &.{ 1, t, nkv, hd }));
        const entry = &slot_cache.kv[li];
        const keys = try appendKv(g, &entry.k, kk, pos);
        const values = try appendKv(g, &entry.v, v, pos);
        const attn = if (g.verify) try verifyAttention(g, q, keys, values, scale, t) else try g.op(c.mlx_fast_scaled_dot_product_attention, .{ q, keys, values, scale, if (t > 1) "causal" else "", no_array, no_array, false });
        const av = try g.swap12(attn);
        const gv = try headSlice(g, qgate, t, nh, hd, hd);
        const gated = if (try kit.blocks.attention.gates.stridedSigmoidGateMul(.{ .ctx = g.s.ctx }, .{ .ctx = av.ctx }, .{ .ctx = gv.ctx })) |v1| blk: {
            const y: A = .{ .ctx = v1.ctx };
            try g.live.append(gpa, y);
            break :blk y;
        } else try g.op(c.mlx_multiply, .{ av, try g.op(c.mlx_sigmoid, .{gv}) });
        const o = try projection(m, g, try g.reshape(gated, &.{ 1, t, nh * hd }), l.o);
        const added = try g.addNorm(x, o, l.ln2, k.rms_norm_eps);
        x = added.sum;
        const h2 = added.normed;
        const mlp = if (li < k.first_k_dense_replace) try ffn(m, g, h2, l.mlp) else try moe(m, g, h2, l, t);
        const next_weight = if (li + 1 < m.layers.len) m.layers[li + 1].ln1 else m.norm;
        const next = try g.addNorm(x, mlp, next_weight, k.rms_norm_eps);
        x = next.sum;
        h = next.normed;
        for (taps, 0..) |tap, i| if (tap == li) {
            captures[i] = x;
        };
    }
    return g.reshape(h, &.{ t, @intCast(k.hidden_size) });
}
fn tokenSpan(g: *Graph, x: A, first: c_int, end: c_int) !A {
    return g.op(c.mlx_slice, .{ x, &[_]c_int{ 0, 0, first, 0 }, 4, &[_]c_int{ 1, c.mlx_array_dim(x, 1), end, c.mlx_array_dim(x, 3) }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4 });
}
fn verifyAttention(g: *Graph, q: A, k: A, v: A, scale: f32, t: c_int) !A {
    const n = c.mlx_array_dim(k, 2);
    // A batch of one-query rows uses the same vector SDPA as serial decoding.
    // Keep long windows on the sliced path to bound temporary KV memory.
    if (n <= 512) {
        const columns = try g.op(c.mlx_arange, .{ 0, @as(f64, @floatFromInt(n)), 1, c.MLX_INT32 });
        const ends = try g.op(c.mlx_arange, .{ @as(f64, @floatFromInt(n - t)), @as(f64, @floatFromInt(n)), 1, c.MLX_INT32 });
        const mask = try g.op(c.mlx_less_equal, .{ columns, try g.reshape(ends, &.{ t, 1 }) });
        const shape = [_]c_int{ t, c.mlx_array_dim(k, 1), n, c.mlx_array_dim(k, 3) };
        const keys = try g.op(c.mlx_broadcast_to, .{ k, &shape, 4 });
        const vals = try g.op(c.mlx_broadcast_to, .{ v, &shape, 4 });
        const q1 = try g.op(c.mlx_swapaxes, .{ q, 0, 2 });
        const joined = try g.op(c.mlx_fast_scaled_dot_product_attention, .{ q1, keys, vals, scale, "array", try g.reshape(mask, &.{ t, 1, 1, n }), A{}, false });
        return g.op(c.mlx_swapaxes, .{ joined, 0, 2 });
    }
    const rows = try gpa.alloc(A, @intCast(t));
    defer gpa.free(rows);
    for (rows, 0..) |*r, j| {
        const i: c_int = @intCast(j);
        r.* = try g.op(c.mlx_fast_scaled_dot_product_attention, .{ try tokenSpan(g, q, i, i + 1), try tokenSpan(g, k, 0, n - t + i + 1), try tokenSpan(g, v, 0, n - t + i + 1), scale, "", A{}, A{}, false });
    }
    const vec = c.mlx_vector_array_new_data(rows.ptr, rows.len);
    defer _ = c.mlx_vector_array_free(vec);
    return g.op(c.mlx_concatenate_axis, .{ vec, 2 });
}
fn opt(x: anytype) c.mlx_optional_int {
    return .{ .value = @intCast(x), .has_value = true };
}
fn projection(m: *Model, g: *Graph, x: A, p: Projection) !A {
    if (p.scales.ctx == null) return g.linear(x, p.weight);
    const q = m.cfg.quantization.?;
    if (g.verify) {
        const n = c.mlx_array_dim(x, 1);
        const input = c.mlx_array_dim(x, 2);
        const val = try g.op(c.mlx_gather_qmm, .{ try g.reshape(x, &.{ n, 1, input }), try g.asBank(p.weight), try g.asBank(p.scales), try g.asBank(p.biases), A{}, try g.zerosForRows(n), true, opt(q.group_size), opt(q.bits), "affine", false });
        return g.op(c.mlx_astype, .{ try g.reshape(val, &.{ 1, n, c.mlx_array_dim(p.weight, 0) }), c.mlx_array_dtype(x) });
    }
    const y = try g.op(c.mlx_quantized_matmul, .{ x, p.weight, p.scales, p.biases, true, opt(q.group_size), opt(q.bits), "affine" });
    return g.op(c.mlx_astype, .{ y, c.mlx_array_dtype(x) });
}
fn selected(m: *Model, g: *Graph, x: A, p: Projection, idx: A, sorted: bool) !A {
    if (p.scales.ctx == null) {
        const w = try g.op(c.mlx_swapaxes, .{ p.weight, -1, -2 });
        return g.op(c.mlx_gather_mm, .{ x, w, A{}, idx, sorted });
    }
    const q = m.cfg.quantization.?;
    return g.op(c.mlx_gather_qmm, .{ x, p.weight, p.scales, p.biases, A{}, idx, true, opt(q.group_size), opt(q.bits), "affine", sorted });
}
fn swiglu(g: *Graph, gate: A, up: A) !A {
    if (try kit.blocks.mlp.fused_activations.fusedSwiGLU(.{ .ctx = g.s.ctx }, .{ .ctx = gate.ctx }, .{ .ctx = up.ctx })) |r| {
        const act: A = .{ .ctx = r.ctx };
        try g.live.append(gpa, act);
        return act;
    }
    const silu = try g.op(c.mlx_multiply, .{ gate, try g.op(c.mlx_sigmoid, .{gate}) });
    return g.op(c.mlx_multiply, .{ silu, up });
}
fn ffn(m: *Model, g: *Graph, x: A, weights: FFN) !A {
    const both = try projection(m, g, x, weights.gate);
    const t = c.mlx_array_dim(both, 1);
    const width = @divExact(c.mlx_array_dim(both, 2), 2);
    return projection(m, g, try swiglu(g, try sliceChannels(g, both, t, 0, width), try sliceChannels(g, both, t, width, 2 * width)), weights.down);
}
fn moe(m: *Model, g: *Graph, h: A, l: *const Layer, t: c_int) !A {
    const hidden: c_int = @intCast(m.cfg.hidden_size);
    const k: c_int = @intCast(m.cfg.num_experts_per_tok);
    const logits = try g.linear(try g.op(c.mlx_astype, .{ h, c.MLX_FLOAT32 }), l.router);
    const s: kit.mlx.mlx_stream = .{ .ctx = g.s.ctx };
    var idx: A = undefined;
    var scores: A = undefined;
    if (try kit.blocks.moe.router_kernel.moeRouterTopK(s, .{ .ctx = logits.ctx }, .{ .ctx = l.correction.ctx }, k, .sigmoid_bias, true, 1.0, .float32, 1, 1, null)) |routing| {
        idx = .{ .ctx = routing.inds.ctx };
        scores = .{ .ctx = routing.norm_scores.ctx };
        try g.live.append(gpa, idx);
        try g.live.append(gpa, scores);
    } else {
        const raw = try g.op(c.mlx_sigmoid, .{logits});
        const rank = try g.op(c.mlx_add, .{ raw, l.correction });
        const partition = try g.op(c.mlx_argpartition_axis, .{ try g.op(c.mlx_negative, .{rank}), k - 1, -1 });
        idx = try g.op(c.mlx_slice, .{ partition, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, t, k }, 3, &[_]c_int{ 1, 1, 1 }, 3 });
        const picked = try g.op(c.mlx_take_along_axis, .{ raw, idx, -1 });
        const eps = c.mlx_array_new_float32(1e-20);
        try g.live.append(gpa, eps);
        scores = try g.op(c.mlx_divide, .{ picked, try g.op(c.mlx_add, .{ try g.op(c.mlx_sum_axis, .{ picked, -1, true }), eps }) });
    }
    if (t == 1 and l.decode_views.gate.weight.ctx != null and c.mlx_array_dtype(h) == c.MLX_BFLOAT16) {
        const gate = l.decode_views.gate;
        const up = l.decode_views.up;
        const d = l.decode_views.down;
        const shared = l.mlp.gate;
        const sd = l.mlp.down;
        const tab = try kit.blocks.mlp.fused_activations.sigmoidTableFor(.{ .ctx = g.s.ctx }, .bfloat16);
        const act = try m.pair.?.apply(&.{ h, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases, idx, shared.weight, shared.scales, shared.biases, A{ .ctx = tab.ctx } }, g.s);
        try g.live.append(gpa, act);
        const routed = try m.down.?.apply(&.{ act, d.weight, d.scales, d.biases, idx, scores, sd.weight, sd.scales, sd.biases }, g.s);
        try g.live.append(gpa, routed);
        return routed;
    }
    // Sort large prefill batches by expert to give GatherQMM contiguous work.
    const sorted = !g.verify and t * k >= 64;
    var v: A = undefined;
    var expert_idx = idx;
    var inverse: A = .{};
    if (sorted) {
        const flat = try g.reshape(idx, &.{t * k});
        const order = try g.op(c.mlx_argsort, .{flat});
        inverse = try g.op(c.mlx_argsort, .{order});
        expert_idx = try g.op(c.mlx_take_axis, .{ flat, order, 0 });
        const top_k = c.mlx_array_new_int(k);
        try g.live.append(gpa, top_k);
        const rows = try g.op(c.mlx_floor_divide, .{ order, top_k });
        v = try g.op(c.mlx_take_axis, .{ try g.reshape(h, &.{ t, 1, hidden }), rows, 0 });
    } else {
        v = try g.reshape(h, &.{ 1, t, 1, 1, hidden });
    }
    const gate = try selected(m, g, v, l.experts.gate, expert_idx, sorted);
    const up = try selected(m, g, v, l.experts.up, expert_idx, sorted);
    var routed = try selected(m, g, try swiglu(g, gate, up), l.experts.down, expert_idx, sorted);
    if (sorted) routed = try g.op(c.mlx_take_axis, .{ routed, inverse, 0 });
    const products = try g.op(c.mlx_multiply, .{ try g.reshape(routed, &.{ 1, t, k, hidden }), try g.reshape(scores, &.{ 1, t, k, 1 }) });
    const sum = try g.op(c.mlx_sum_axis, .{ products, -2, false });
    const scaled = try g.op(c.mlx_astype, .{ try g.op(c.mlx_multiply, .{ sum, m.scale }), c.mlx_array_dtype(h) });
    return g.op(c.mlx_add, .{ scaled, try ffn(m, g, h, l.mlp) });
}
fn headSlice(g: *Graph, x: A, t: c_int, nh: c_int, hd: c_int, offset: c_int) !A {
    const start = [_]c_int{ 0, 0, 0, offset };
    const stop = [_]c_int{ 1, t, nh, offset + hd };
    const step = [_]c_int{ 1, 1, 1, 1 };
    return g.op(c.mlx_slice, .{ x, &start, 4, &stop, 4, &step, 4 });
}

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const fx = kit.sdk.fixture;
    const v, const h, const ff, const q, const kv = .{ 260, 16, 32, 16, 8 };
    var tensors: std.ArrayList(fx.Tensor) = .empty;
    const ones = try a.alloc(f32, h);
    @memset(ones, 1);
    try tensors.append(a, .{ .name = "model.embed_tokens.weight", .shape = &.{ v, h }, .data = try fx.randomF32(a, 1, v * h, 0.5) });
    try tensors.append(a, .{ .name = "model.norm.weight", .shape = &.{h}, .data = ones });
    try tensors.append(a, .{ .name = "lm_head.weight", .shape = &.{ v, h }, .data = try fx.randomF32(a, 8, v * h, 0.2) });
    for (0..2) |i| {
        const seed: u64 = 10 + 10 * i;
        inline for (.{
            .{ "input_layernorm", &[_]u64{h}, 0 },        .{ "self_attn.q_proj", &[_]u64{ 2 * q, h }, 1 },
            .{ "self_attn.k_proj", &[_]u64{ kv, h }, 2 }, .{ "self_attn.v_proj", &[_]u64{ kv, h }, 3 },
            .{ "self_attn.o_proj", &[_]u64{ h, q }, 4 },  .{ "post_attention_layernorm", &[_]u64{h}, 0 },
            .{ "mlp.gate_proj", &[_]u64{ ff, h }, 5 },    .{ "mlp.up_proj", &[_]u64{ ff, h }, 6 },
            .{ "mlp.down_proj", &[_]u64{ h, ff }, 7 },
        }) |w| {
            var n: usize = 1;
            for (w[1]) |d| n *= d;
            const path = if (i == 1 and std.mem.startsWith(u8, w[0], "mlp.")) try std.fmt.allocPrint(a, "mlp.shared_experts.{s}", .{w[0][4..]}) else w[0];
            try tensors.append(a, .{
                .name = try std.fmt.allocPrint(a, "model.layers.{d}.{s}.weight", .{ i, path }),
                .shape = w[1],
                .data = if (w[2] == 0) ones else try fx.randomF32(a, seed + w[2], n, 0.3),
            });
        }
    }
    inline for (.{
        .{ "mlp.switch_mlp.gate_proj.weight", &[_]u64{ 4, ff, h } },
        .{ "mlp.switch_mlp.up_proj.weight", &[_]u64{ 4, ff, h } },
        .{ "mlp.switch_mlp.down_proj.weight", &[_]u64{ 4, h, ff } },
        .{ "mlp.gate.weight", &[_]u64{ 4, h } },
        .{ "mlp.gate.e_score_correction_bias", &[_]u64{4} },
    }, 0..) |weight, i| {
        var count: usize = 1;
        for (weight[1]) |dim| count *= dim;
        try tensors.append(a, .{ .name = "model.layers.1." ++ weight[0], .shape = weight[1], .data = try fx.randomF32(a, 30 + i, count, 0.1) });
    }
    const specials = [_]kit.sdk.byte_tokenizer.Special{
        .{ .id = 256, .content = "<|end|>" },  .{ .id = 257, .content = "<|system|>" },
        .{ .id = 258, .content = "<|user|>" }, .{ .id = 259, .content = "<|assistant|>" },
    };
    return .{ .files = try a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes = "{\"model_type\": \"minicpm5_greedy\", \"vocab_size\": 260, \"hidden_size\": 16, \"intermediate_size\": 32, \"num_hidden_layers\": 2, \"num_attention_heads\": 2, \"num_key_value_heads\": 1, \"rms_norm_eps\": 1e-06, \"tie_word_embeddings\": false, \"eos_token_id\": [256], \"bos_token_id\": 0, \"head_dim\": 8, \"rope_theta\": 5000000, \"max_position_embeddings\": 4096, \"n_routed_experts\": 4, \"n_shared_experts\": 1, \"num_experts_per_tok\": 2, \"first_k_dense_replace\": 1, \"moe_intermediate_size\": 32, \"routed_scaling_factor\": 3.66, \"use_gated_attention\": true}" },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.7}" },
        .{ .name = "tokenizer.json", .bytes = try kit.sdk.byte_tokenizer.json(a, &specials) },
        .{ .name = "tokenizer_config.json", .bytes =
        \\{"eos_token":"<|end|>","chat_template":"{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"}
        },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, tensors.items) },
    }) };
}

fn freeKv(entries: []Kv) void {
    for (entries) |kv| {
        freeWeights(kv.k);
        freeWeights(kv.v);
    }
    gpa.free(entries);
}
fn freeSlot(s: Slot) void {
    freeKv(s.kv);
    gpa.free(s.prompt);
}
fn freePrefix(prefix: Prefix) void {
    freeKv(prefix.kv);
    gpa.free(prefix.tokens);
}
fn refArray(source: A) !A {
    var copy = c.mlx_array_new();
    errdefer freeWeights(copy);
    if (c.mlx_array_set(&copy, source) != 0) return error.CacheReference;
    return copy;
}
fn copyKv(destination: []Kv, source: []const Kv) !void {
    for (destination, source) |*dst, src| {
        dst.k = try refArray(src.k);
        dst.v = try refArray(src.v);
    }
}
fn savePrefix(m: *Model, slot: *Slot) !void {
    const tokens = try gpa.dupe(u32, slot.prompt);
    errdefer gpa.free(tokens);
    const kv = try gpa.alloc(Kv, slot.kv.len);
    @memset(kv, .{});
    errdefer freeKv(kv);
    try copyKv(kv, slot.kv);
    var buffers: [512]A = undefined;
    for (kv, 0..) |entry, i| {
        buffers[2 * i] = entry.k;
        buffers[2 * i + 1] = entry.v;
    }
    const arrays = c.mlx_vector_array_new_data(&buffers, 2 * kv.len);
    defer _ = c.mlx_vector_array_free(arrays);
    if (c.mlx_eval(arrays) != 0) return error.PrefixEvaluation;
    if (m.prefix) |old| freePrefix(old);
    m.prefix = .{ .kv = kv, .tokens = tokens };
}
fn releaseSlot(mp: *anyopaque, id: u32) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.slots.fetchRemove(id)) |item| freeSlot(item.value);
}
fn acquire(m: *Model, id: u32) !*Slot {
    const result = try m.slots.getOrPut(gpa, id);
    if (!result.found_existing) {
        errdefer _ = m.slots.remove(id);
        const kv = try gpa.alloc(Kv, m.layers.len);
        @memset(kv, .{});
        result.value_ptr.* = .{ .kv = kv };
    }
    return result.value_ptr;
}
fn activate(mp: *anyopaque, id: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    _ = acquire(m, id) catch return Verdict.refuse(.failed, "out of memory");
    return .ok;
}
fn matchingPrefix(cached: []const u32, prompt: []const u32) usize {
    // The engine needs the last token of the new prompt to produce logits.
    const limit = @min(cached.len, prompt.len -| 1);
    for (cached[0..limit], prompt[0..limit], 0..) |a, b, i| {
        if (a != b) return i;
    }
    return limit;
}
fn resumePrompt(mp: *anyopaque, id: u32, ids: abi.Span(u32), media: abi.Array) callconv(.c) u64 {
    releaseSlot(mp, id);
    if (media.ctx != null) return 0;
    if (std.c.getenv("MINICPM5_PREFIX_CACHE")) |flag| {
        if (std.mem.eql(u8, std.mem.span(flag), "0")) return 0;
    }
    const m: *Model = @ptrCast(@alignCast(mp));
    const prompt = ids.slice();
    if (prompt.len < min_cached_tokens) return 0;
    const slot = acquire(m, id) catch return 0;
    if (prompt.len <= max_cached_tokens) {
        slot.prompt = gpa.dupe(u32, prompt) catch &.{};
    }
    const prefix = m.prefix orelse return 0;
    const matched = matchingPrefix(prefix.tokens, prompt);
    if (matched < min_cached_tokens) {
        m.prefix = null;
        freePrefix(prefix);
        return 0;
    }
    copyKv(slot.kv, prefix.kv) catch {
        for (slot.kv) |*entry| {
            freeWeights(entry.*);
            entry.* = .{};
        }
        return 0;
    };
    return matched;
}
fn stateBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    var total = if (m.prefix) |prefix| kvBytes(prefix.kv) else 0;
    var it = m.slots.valueIterator();
    while (it.next()) |slot| total += kvBytes(slot.kv);
    return total;
}
fn kvBytes(entries: []const Kv) u64 {
    var total: u64 = 0;
    for (entries) |kv| {
        if (kv.k.ctx != null) total += c.mlx_array_nbytes(kv.k);
        if (kv.v.ctx != null) total += c.mlx_array_nbytes(kv.v);
    }
    return total;
}
fn appendKv(g: *Graph, saved: *A, new: A, pos: c_int) !A {
    const out = if (pos == 0) new else blk: {
        if (saved.ctx == null or c.mlx_array_dim(saved.*, 2) < pos) return error.InvalidCachePosition;
        const base = if (c.mlx_array_dim(saved.*, 2) == pos) saved.* else try tokenSpan(g, saved.*, 0, pos);
        const v = c.mlx_vector_array_new_data(&[_]A{ base, new }, 2);
        defer _ = c.mlx_vector_array_free(v);
        break :blk try g.op(c.mlx_concatenate_axis, .{ v, 2 });
    };
    if (c.mlx_array_set(saved, out) != 0) return error.CacheUpdate;
    return out;
}
fn greedyRound(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (f.tokens.len != 1 or f.slots.len != 1 or f.positions.len != 1) return Verdict.refuse(.failed, "invalid greedy slot");
    var g: Graph = .{ .s = m.stream };
    defer g.deinit();
    const ids = c.mlx_array_new_data(f.tokens.ptr, &[_]c_int{1}, 1, c.MLX_UINT32);
    defer _ = c.mlx_array_free(ids);
    const state = acquire(m, f.slots.slice()[0]) catch return Verdict.refuse(.failed, "missing slot");
    const pos = f.positions.slice()[0];
    const h = decoder(m, &g, state, ids, @intCast(pos), &.{}, &.{}) catch return Verdict.refuse(.failed, "greedy decoder failed");
    const w = m.scout orelse return Verdict.refuse(.unsupported, "greedy scout unavailable");
    const token = w.next(&g, h, m.head, .{ .ctx = f.suppress_mask.ctx }) catch return Verdict.refuse(.failed, "scout selection failed");
    var next: u32 = 0;
    if (c.mlx_array_item_uint32(&next, token) != 0) return Verdict.refuse(.failed, "scout result unavailable");
    if (std.c.getenv("MINICPM5_AUDIT_GREEDY") != null) {
        const full = g.linear(h, m.head) catch return Verdict.refuse(.failed, "reference head");
        const logits = if (f.suppress_mask.ctx != null) g.op(c.mlx_where, .{ A{ .ctx = f.suppress_mask.ctx }, w.neg, full }) catch return Verdict.refuse(.failed, "reference mask") else full;
        const result = g.op(c.mlx_argmax, .{ logits, false }) catch return Verdict.refuse(.failed, "reference argmax");
        var reference: u32 = 0;
        if (c.mlx_array_item_uint32(&reference, result) != 0 or reference != next) return Verdict.refuse(.failed, "greedy audit: token differs from full BF16 head");
        std.debug.print("[minicpm5-audit] pos={d} token={d} full_head_match\n", .{ pos, next });
    }
    out.round = .{ .n = 1, .rows = 1, .position = pos + 1, .next_token = next };
    out.round.tokens[0] = f.tokens.slice()[0];
    return .ok;
}
