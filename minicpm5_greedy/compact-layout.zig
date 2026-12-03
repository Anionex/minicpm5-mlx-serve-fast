const c = @import("mlx_c");
const A = c.mlx_array;

/// Store sign/mantissa bytes and four-bit exponents, with original BF16 reads for exceptional blocks.
pub const Layout = struct {
    low: A = .{},
    exponent: A = .{},
    exception: A = .{},

    pub fn init(w: A, stream: c.mlx_stream) !Layout {
        const input_names = [_][*:0]const u8{"w"};
        const output_names = [_][*:0]const u8{ "low", "exponent", "exception" };
        const ins = c.mlx_vector_string_new_data(@ptrCast(@constCast(&input_names)), 1);
        defer _ = c.mlx_vector_string_free(ins);
        const outs = c.mlx_vector_string_new_data(@ptrCast(@constCast(&output_names)), 3);
        defer _ = c.mlx_vector_string_free(outs);
        const h = c.mlx_fast_metal_kernel_new("minicpm5_pack_bf16", ins, outs, @embedFile("pack-head.metal"), "", true, false);
        defer c.mlx_fast_metal_kernel_free(h);
        const cfg = c.mlx_fast_metal_kernel_config_new();
        defer c.mlx_fast_metal_kernel_config_free(cfg);
        const n: c_int = @intCast(c.mlx_array_size(w));
        if (c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{@divExact(n, 4)}, 1, c.MLX_UINT32) != 0 or
            c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{@divExact(n, 4)}, 1, c.MLX_UINT16) != 0 or
            c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{@divExact(n, 128)}, 1, c.MLX_UINT8) != 0 or
            c.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(n, 4), 1, 1) != 0 or
            c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1) != 0) return error.LayoutConfig;
        const inputs = c.mlx_vector_array_new_data(&[_]A{w}, 1);
        defer _ = c.mlx_vector_array_free(inputs);
        var output = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(output);
        if (c.mlx_fast_metal_kernel_apply(&output, h, inputs, cfg, stream) != 0 or c.mlx_eval(output) != 0) return error.PackHead;
        var layout: Layout = .{};
        errdefer layout.deinit();
        inline for (.{ "low", "exponent", "exception" }, 0..) |name, i| {
            if (c.mlx_vector_array_get(&@field(layout, name), output, i) != 0) return error.PackHead;
        }
        return layout;
    }
    pub fn deinit(layout: Layout) void {
        inline for (.{ "low", "exponent", "exception" }) |name| {
            const a = @field(layout, name);
            if (a.ctx != null) _ = c.mlx_array_free(a);
        }
    }
};
