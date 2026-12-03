// Several verification rows share one weight read, retaining the one-token dot-product order.
const c = @import("mlx_c");
const A = c.mlx_array;
const Layout = @import("compact-layout.zig").Layout;
pub const Kernel = struct {
    handle: c.mlx_fast_metal_kernel,
    cfg: c.mlx_fast_metal_kernel_config,

    pub fn init(tokens: c_int, width: c_int, vocab: c_int, compact: bool) !Kernel {
        const names = [_][*:0]const u8{ "x", "w", "low", "exponent", "exception" };
        const ins = c.mlx_vector_string_new_data(@ptrCast(@constCast(&names)), if (compact) 5 else 2);
        defer _ = c.mlx_vector_string_free(ins);
        const outs = c.mlx_vector_string_new_data(@ptrCast(@constCast(&[_][*:0]const u8{"y"})), 1);
        defer _ = c.mlx_vector_string_free(outs);
        const handle = c.mlx_fast_metal_kernel_new(if (compact) "minicpm5_head_compact" else "minicpm5_head_rows", ins, outs, if (compact) @embedFile("head-compact.metal") else @embedFile("head.metal"), "", true, false);
        errdefer c.mlx_fast_metal_kernel_free(handle);
        const cfg = c.mlx_fast_metal_kernel_config_new();
        errdefer c.mlx_fast_metal_kernel_config_free(cfg);
        const rows: c_int = if (tokens == 1) 1 else 2;
        const shape = [_]c_int{ tokens, vocab };
        if (c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "T", tokens) != 0 or
            c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", rows) != 0 or
            c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", width) != 0 or
            c.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", vocab) != 0 or
            c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 2, c.MLX_BFLOAT16) != 0 or
            c.mlx_fast_metal_kernel_config_set_grid(cfg, 32, @divExact(vocab, rows), 1) != 0 or
            c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 8, 1) != 0) return error.KernelConfig;
        return .{ .handle = handle, .cfg = cfg };
    }
    pub fn apply(self: Kernel, x: A, w: A, layout: ?Layout, stream: c.mlx_stream) !A {
        const ins = if (layout) |l| c.mlx_vector_array_new_data(&[_]A{ x, w, l.low, l.exponent, l.exception }, 5) else c.mlx_vector_array_new_data(&[_]A{ x, w }, 2);
        defer _ = c.mlx_vector_array_free(ins);
        var out = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(out);
        if (c.mlx_fast_metal_kernel_apply(&out, self.handle, ins, self.cfg, stream) != 0) return error.KernelApply;
        var y = c.mlx_array_new();
        if (c.mlx_vector_array_get(&y, out, 0) != 0) return error.KernelResult;
        return y;
    }
    pub fn deinit(self: Kernel) void {
        c.mlx_fast_metal_kernel_free(self.handle);
        c.mlx_fast_metal_kernel_config_free(self.cfg);
    }
};
