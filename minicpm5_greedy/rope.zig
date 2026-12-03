const c = @import("mlx_c");
const A = c.mlx_array;

pub const Kernel = struct {
    handle: c.mlx_fast_metal_kernel,
    cfg: c.mlx_fast_metal_kernel_config,
    pub fn init() !Kernel {
        const names = [_][*:0]const u8{ "x", "pos" };
        const result_names = [_][*:0]const u8{ "q", "k" };
        const ins = c.mlx_vector_string_new_data(@ptrCast(@constCast(&names)), 2);
        defer _ = c.mlx_vector_string_free(ins);
        const outs = c.mlx_vector_string_new_data(@ptrCast(@constCast(&result_names)), 2);
        defer _ = c.mlx_vector_string_free(outs);
        const handle = c.mlx_fast_metal_kernel_new("minicpm5_joint_qk_rope", ins, outs, @embedFile("qk-rope.metal"), "", true, false);
        errdefer c.mlx_fast_metal_kernel_free(handle);
        const cfg = c.mlx_fast_metal_kernel_config_new();
        errdefer c.mlx_fast_metal_kernel_config_free(cfg);
        if (c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 32, 1, 128 }, 4, c.MLX_BFLOAT16) != 0 or
            c.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 2, 1, 128 }, 4, c.MLX_BFLOAT16) != 0 or
            c.mlx_fast_metal_kernel_config_set_grid(cfg, 34 * 64, 1, 1) != 0 or
            c.mlx_fast_metal_kernel_config_set_thread_group(cfg, 64, 1, 1) != 0) return error.RopeConfig;
        return .{ .handle = handle, .cfg = cfg };
    }
    pub fn apply(kernel: Kernel, x: A, pos: A, s: c.mlx_stream) !struct { q: A, k: A } {
        const input = c.mlx_vector_array_new_data(&[_]A{ x, pos }, 2);
        defer _ = c.mlx_vector_array_free(input);
        var out = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(out);
        if (c.mlx_fast_metal_kernel_apply(&out, kernel.handle, input, kernel.cfg, s) != 0) return error.RopeApply;
        var q = c.mlx_array_new();
        errdefer _ = c.mlx_array_free(q);
        var k = c.mlx_array_new();
        errdefer _ = c.mlx_array_free(k);
        if (c.mlx_vector_array_get(&q, out, 0) != 0 or c.mlx_vector_array_get(&k, out, 1) != 0) return error.RopeResult;
        return .{ .q = q, .k = k };
    }
    pub fn deinit(kernel: Kernel) void {
        c.mlx_fast_metal_kernel_free(kernel.handle);
        c.mlx_fast_metal_kernel_config_free(kernel.cfg);
    }
};
