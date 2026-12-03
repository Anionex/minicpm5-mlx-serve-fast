const c = @import("mlx_c");
const kit = @import("mlx_serve");
const A = c.mlx_array;
const N = 130560;
const Kernel = struct {
    k: c.mlx_fast_metal_kernel,
    cfg: c.mlx_fast_metal_kernel_config,
    fn init(comptime seed: bool) !Kernel {
        const names = if (seed) [_][*:0]const u8{ "w", "x", "index", "mask" } else [_][*:0]const u8{ "w", "x", "guess", "margin", "length", "lower", "mask" };
        const ins = c.mlx_vector_string_new_data(@ptrCast(@constCast(&names)), names.len);
        defer _ = c.mlx_vector_string_free(ins);
        const name = [_][*:0]const u8{if (seed) "lower" else "y"};
        const outs = c.mlx_vector_string_new_data(@ptrCast(@constCast(&name)), 1);
        defer _ = c.mlx_vector_string_free(outs);
        const k = c.mlx_fast_metal_kernel_new(if (seed) "minicpm_scout_seed" else "minicpm_scout_finish", ins, outs, if (seed) @embedFile("seedk.metal") else @embedFile("compact.metal"), @embedFile("headrow.metal"), true, false);
        errdefer c.mlx_fast_metal_kernel_free(k);
        const cfg = c.mlx_fast_metal_kernel_config_new();
        errdefer c.mlx_fast_metal_kernel_config_free(cfg);
        if (c.mlx_fast_metal_kernel_config_set_grid(cfg, if (seed) 32 else N, 1, 1) != 0 or c.mlx_fast_metal_kernel_config_set_thread_group(cfg, if (seed) 32 else 128, 1, 1) != 0 or c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{N}, if (seed) 0 else 1, c.MLX_FLOAT32) != 0) return error.Kernel;
        return .{ .k = k, .cfg = cfg };
    }
    fn deinit(self: Kernel) void {
        c.mlx_fast_metal_kernel_free(self.k);
        c.mlx_fast_metal_kernel_config_free(self.cfg);
    }
    fn apply(self: Kernel, g: anytype, input: []const A) !A {
        const ins = c.mlx_vector_array_new_data(input.ptr, input.len);
        defer _ = c.mlx_vector_array_free(ins);
        var out = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(out);
        if (c.mlx_fast_metal_kernel_apply(&out, self.k, ins, self.cfg, g.s) != 0) return error.Evaluate;
        var y = c.mlx_array_new();
        errdefer _ = c.mlx_array_free(y);
        if (c.mlx_vector_array_get(&y, out, 0) != 0) return error.Output;
        try g.live.append(@import("std").heap.c_allocator, y);
        return y;
    }
};
pub const Weights = struct {
    weights: A = .{},
    scales: A = .{},
    biases: A = .{},
    margin: A = .{},
    empty: A = .{},
    neg: A = .{},
    seed: ?Kernel = null,
    finish: ?Kernel = null,
    pub fn init(src: *const kit.abi.quant.Source, s: c.mlx_stream) !Weights {
        var w: Weights = .{};
        errdefer w.deinit();
        inline for (.{ "weights", "scales", "biases", "margin" }) |name| {
            const ref = src.tensor("scout." ++ name);
            if (ref.ctx == null or c.mlx_array_set(&@field(w, name), .{ .ctx = ref.ctx }) != 0) return error.Weights;
        }
        inline for (.{ "weights", "scales", "biases", "margin" }, .{ 256, 32, 32, 0 }, .{ c.MLX_UINT32, c.MLX_FLOAT32, c.MLX_FLOAT32, c.MLX_FLOAT32 }) |name, width, dt| {
            const tensor = @field(w, name);
            if (c.mlx_array_dtype(tensor) != dt or c.mlx_array_ndim(tensor) != (if (width == 0) @as(usize, 1) else 2) or c.mlx_array_dim(tensor, 0) != N) return error.Shape;
            if (width != 0 and c.mlx_array_dim(tensor, 1) != width) return error.Shape;
        }
        w.seed = try Kernel.init(true);
        w.finish = try Kernel.init(false);
        w.neg = c.mlx_array_new_float32(-@import("std").math.inf(f32));
        if (c.mlx_zeros(&w.empty, &[_]c_int{N}, 1, c.MLX_BOOL, s) != 0) return error.Mask;
        return w;
    }
    pub fn deinit(w: Weights) void {
        inline for (.{ "weights", "scales", "biases", "margin", "empty", "neg" }) |k| {
            const a = @field(w, k);
            if (a.ctx != null) _ = c.mlx_array_free(a);
        }
        if (w.seed) |v| v.deinit();
        if (w.finish) |v| v.deinit();
    }
    pub fn next(w: Weights, g: anytype, x: A, head: A, suppress: A) !A {
        const mask = if (suppress.ctx != null) suppress else w.empty;
        const h = try g.op(c.mlx_astype, .{ x, c.MLX_FLOAT32 });
        const guess = try g.op(c.mlx_quantized_matmul, .{ h, w.weights, w.scales, w.biases, true, c.mlx_optional_int{ .value = 64, .has_value = true }, c.mlx_optional_int{ .value = 4, .has_value = true }, "affine" });
        const len = try g.op(c.mlx_sqrt, .{try g.op(c.mlx_sum, .{ try g.op(c.mlx_multiply, .{ h, h }), false })});
        const index = try g.op(c.mlx_argmax, .{ try g.op(c.mlx_where, .{ mask, w.neg, guess }), false });
        const lower = try w.seed.?.apply(g, &.{ head, x, index, mask });
        const logits = try w.finish.?.apply(g, &.{ head, x, guess, w.margin, len, lower, mask });
        return g.op(c.mlx_argmax, .{ logits, false });
    }
};
